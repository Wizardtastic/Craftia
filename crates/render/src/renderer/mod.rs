//! The `Renderer` facade: owns the entire Vulkan session and exposes a tiny
//! API the engine drives (`new`, `upload_chunks`, `remove_chunk`, `draw_frame`,
//! `capture_frame`, `resize`, `Drop`).
//!
//! Internal structure (all Vulkan handles live on `Renderer`):
//! - instance + optional debug messenger
//! - surface (from a raw window handle via `ash-window`)
//! - physical device + queue families (graphics + present, possibly one)
//! - logical device + graphics/present queues
//! - memory allocator (`gpu-allocator`)
//! - swapchain + image views + depth image + framebuffers
//! - render pass + chunk graphics pipeline + pipeline layout + descriptor sets
//! - atlas texture + sampler
//! - per-frame (×2 in flight): command buffer, fences/semaphores, camera UBO
//! - per-chunk: vertex + index buffers in a `HashMap`

mod device;
mod hiz;
mod indirect;
mod init;
mod pipeline;
mod raytrace;
mod swapchain;

pub(crate) use pipeline::spirv_to_u32;
pub use indirect::CullStats;
use pipeline::{CameraUbo, FogUbo, RaytraceUbo, SkyUbo};
use swapchain::create_framebuffer_with;

use crate::MaterialTable;

use std::mem::ManuallyDrop;
use std::sync::Arc;

use anyhow::{anyhow, Context, Result};
use ash::vk;
use ash::{Entry, Instance as AshInstance};
use glam::{Mat4, Vec3};
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};

use std::path::Path;

use voxel_core::{
    math::ChunkPos,
    Camera,
};

use crate::alloc::Alloc;
use crate::atlas::{build_atlas_with_packs, build_atlas_with_textures};
use crate::buffer::{GpuBuffer, GpuImage};
use crate::texture::{begin_one_time, end_and_submit, transition_image_layout, AtlasTexture};
use crate::ui::UiDrawData;

use gpu_allocator::MemoryLocation;

const FRAMES_IN_FLIGHT: usize = 2;
/// Hermite smoothstep, used to fade the sun disc/visibility near the horizon.
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

const GPU_TIMESTAMP_COUNT: u32 = 7; // frame_start, sky_end, opaque_end, transparent_end, ui_end, main_pass_end, post_end
const GPU_TIMESTAMP_TRANSPARENT_END: usize = 3;
const GPU_TIMESTAMP_UI_END: usize = 4;
/// Linear in-scatter colour used for the underwater clear and fog UBOs. The
/// matching shader constant is `UNDERWATER_SHALLOW` in shaders/chunk.frag.
const UNDERWATER_CLEAR: [f32; 3] = [0.075, 0.27, 0.21];

/// GPU timing results for a single frame (in milliseconds).
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuTimings {
    pub frame_ms: f32,
    pub sky_ms: f32,
    pub opaque_ms: f32,
    pub transparent_ms: f32,
    pub ui_ms: f32,
    pub post_ms: f32,
}

/// Which render pass a chunk mesh belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MeshPass {
    Opaque,
    Transparent,
}

/// Vertex + index data for one chunk pass, as raw bytes ready to upload.
pub struct ChunkUpload {
    pub pos: ChunkPos,
    pub pass: MeshPass,
    /// LOD slot: 0 = full detail, 1 = 2x-downsampled. Transparent geometry
    /// currently only exists at LOD 0 and falls back there.
    pub lod: u32,
    /// Vertex bytes (16 bytes each, layout = [`crate::ChunkVertexGpu`]).
    pub vertices: Vec<u8>,
    /// Index bytes (4 bytes each, `u32`).
    pub indices: Vec<u8>,
    pub index_count: u32,
    /// Explicit world-space bounds for a far-LOD tile. `None` means the
    /// normal 16³ chunk bounds derived from `pos`.
    pub bounds: Option<([f32; 3], [f32; 3])>,
}

/// Renderer configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct RendererConfig {
    /// Enable Vulkan validation layers + debug messenger (debug builds).
    pub validation: bool,
    /// Clear colour (sky) in linear RGB 0..1.
    pub clear_color: [f32; 4],
    /// Use FIFO (vsync) present mode. If false, prefer MAILBOX.
    pub vsync: bool,
    /// Fog colour (linear RGB) and density (unused placeholder).
    pub fog_color: [f32; 3],
    /// Distance at which fog fully obscures chunks.
    pub fog_distance: f32,
    /// Directory containing PNG texture overrides (filenames `<tile_index>.png`).
    /// If `None` or the directory doesn't exist, the procedural atlas is used.
    pub textures_dir: Option<std::path::PathBuf>,
    /// Directory containing texture pack `.zip` files.
    /// Texture packs override base textures on a per-tile basis.
    pub texture_packs_dir: Option<std::path::PathBuf>,
    /// Directory containing the GLSL shader sources (`*.vert` / `*.frag`).
    /// When `None`, no shader hot-reload is performed and a fresh pipeline is
    /// compiled at startup via `build.rs` (the legacy baked-in path).
    pub shader_dir: Option<std::path::PathBuf>,
    /// Soft-particle fade radius in world units (e.g. 0.3 m). Particles
    /// within this distance of scene geometry fade their alpha to zero
    /// along the intersection, eliminating hard edges.
    pub particle_softness: f32,
    /// MSAA sample count (1, 2, 4, or 8). Set to 1 to disable MSAA.
    pub msaa_samples: u32,
    /// Enable hardware occlusion culling for chunk rendering.
    pub occlusion_culling: bool,
    /// Enable the Phase-2 GPU compute chunk mesher. The chunk renderer itself
    /// is always GPU-driven (indirect multi-draw + Hi-Z culling).
    /// When `true`, distant chunks are meshed on the GPU via a compute shader
    /// (naive face extraction, no greedy merge) instead of the CPU mesher.
    pub gpu_meshing: bool,
}

impl Default for RendererConfig {
    fn default() -> Self {
        Self {
            validation: false,
            clear_color: [0.52, 0.72, 0.95, 1.0],
            vsync: true,
            fog_color: [0.62, 0.80, 0.96],
            fog_distance: 320.0,
            textures_dir: None,
            texture_packs_dir: None,
            shader_dir: None,
            particle_softness: 0.3,
            msaa_samples: 1,
            occlusion_culling: true,
            gpu_meshing: false,
        }
    }
}

/// All per-frame scene inputs, bundled so `draw_frame` / `capture_frame`
/// stay under the `too_many_arguments` threshold.
pub struct FrameInput<'a> {
    pub camera: Camera,
    pub ui: Option<&'a UiDrawData>,
    pub game_time: f32,
    /// Clock of the analytic water field. Shared by CPU buoyancy and the
    /// shader so a floating object rides exactly the rendered wave.
    pub water_time: f32,
    pub underwater: bool,
    pub world_entities: &'a [crate::entity::EntityRenderData],
    pub held_items: &'a [crate::entity::EntityRenderData],
    pub show_panorama: bool,
    pub panorama_rotation: f32,
}

/// Particle camera parameters bundled for [`Renderer::record_particle_subpass`].
#[derive(Clone, Copy)]
struct ParticleCamera {
    view_proj: glam::Mat4,
    near: f32,
    far: f32,
}

/// Resolution of the local water-body grid uploaded for the caustics /
/// wet-edge shader path, in blocks per side.
pub const WATER_SURFACE_GRID_SIZE: usize = 128;
/// Vertically stacked bodies per grid cell. Must match
/// `voxel_world::water::WATER_SURFACE_LAYERS` and `shaders/chunk.frag`.
pub const WATER_SURFACE_GRID_LAYERS: usize = 2;
/// Sentinel for "no water in this layer"; matches `shaders/chunk.frag`.
pub const WATER_SURFACE_GRID_NONE: f32 = -1000.0;
const WATER_SURFACE_GRID_HEADER: u64 = 16;
/// Floats per body layer in the upload: surface, bed, kind, amplitude,
/// angle, rapids, pad, pad. Matches `WATER_SURFACE_FLOATS_PER_LAYER` in
/// `voxel_world::water` and the `vec4` pairs in `shaders/chunk.frag`.
pub const WATER_SURFACE_GRID_FLOATS_PER_LAYER: usize = 8;
const WATER_SURFACE_GRID_FLOATS: usize =
    WATER_SURFACE_GRID_SIZE
        * WATER_SURFACE_GRID_SIZE
        * WATER_SURFACE_GRID_LAYERS
        * WATER_SURFACE_GRID_FLOATS_PER_LAYER;
const WATER_SURFACE_GRID_BYTES: u64 =
    WATER_SURFACE_GRID_HEADER + (WATER_SURFACE_GRID_FLOATS * 4) as u64;

struct Frame {
    cmd: vk::CommandBuffer,
    in_flight_fence: vk::Fence,
    image_available: vk::Semaphore,
    camera_ubo: GpuBuffer,
    descriptor_set: vk::DescriptorSet,
    /// Tile remap UBO + descriptor set (set 1, binding 0 of the chunk
    /// pipeline layout). Currently holds an identity mapping (`map[i] = i`)
    /// — animated tile rotation hasn't shipped — but it must exist because
    /// `shaders/chunk.frag` declares `layout(set = 1, binding = 0) uniform
    /// TileRemap { uint map[256]; } tile_remap;` and the validation layer
    /// blocks pipeline creation without it.
    tile_remap_ubo: GpuBuffer,
    tile_remap_descriptor_set: vk::DescriptorSet,
}

/// Tiny 1×1×6 cubemap used as a placeholder when no
/// `assets/textures/panorama/*.png` files are present.
///
/// Layout mirrors `Panorama` but is single-pass: no staging, no upload,
/// just an image + view + sampler so the panorama descriptor set always
/// has a valid binding. Owned by [`Renderer`] (not constructed inline in
/// `Renderer::new`) so [`Renderer::drop`] can free the underlying
/// `gpu_allocator` allocation — pre-refactor these four resources lived in
/// `let` locals inside the `else` branch and silently leaked at shutdown
/// (the `panorama_placeholder` allocation accumulated each launch).
struct PanoramaPlaceholder {
    image: vk::Image,
    view: vk::ImageView,
    sampler: vk::Sampler,
    allocation: Option<gpu_allocator::vulkan::Allocation>,
}

impl PanoramaPlaceholder {
    /// Free Vulkan handles + the underlying allocation. Call from the
    /// renderer [`Drop`] once `device_wait_idle` has confirmed the GPU is
    /// past any frame that might have sampled the placeholder.
    fn destroy(&mut self, device: &ash::Device, alloc: &Alloc) {
        unsafe {
            device.destroy_sampler(self.sampler, None);
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.image, None);
        }
        self.image = vk::Image::null();
        self.view = vk::ImageView::null();
        self.sampler = vk::Sampler::null();
        if let Some(a) = self.allocation.take() {
            alloc.free(a);
        }
    }
}

pub struct Renderer {
    config: RendererConfig,
    _entry: Entry,
    instance: AshInstance,
    debug_messenger: Option<vk::DebugUtilsMessengerEXT>,
    physical_device: vk::PhysicalDevice,
    device: ash::Device,
    graphics_queue: vk::Queue,
    present_queue: vk::Queue,
    /// Optional second queue from the graphics family for the async cull.
    compute_queue: Option<vk::Queue>,
    compute_command_pool: vk::CommandPool,
    cull_cmds: Vec<vk::CommandBuffer>,
    /// Signalled by the async cull and waited by the graphics submit.
    cull_semaphores: Vec<vk::Semaphore>,
    /// Signalled by every graphics submit so the next cull waits until the
    /// previous frame's indirect draws have finished reading shared buffers.
    /// A single semaphore survives skipped frames (acquire NOT_READY), where
    /// no graphics submission occurs.
    cull_graphics_semaphore: vk::Semaphore,
    has_graphics_submission: bool,
    /// One cull in flight at a time; host-visible cull buffers are shared.
    cull_fence: vk::Fence,
    surface: vk::SurfaceKHR,
    surface_instance: ash::khr::surface::Instance,
    swapchain_device: ash::khr::swapchain::Device,
    alloc: ManuallyDrop<Arc<Alloc>>,

    swapchain: vk::SwapchainKHR,
    swapchain_images: Vec<vk::Image>,
    swapchain_image_views: Vec<vk::ImageView>,
    swapchain_format: vk::Format,
    /// Format of the offscreen scene target (RGBA16F when supported). The main
    /// pass writes linear HDR here; the post pass applies exposure + ACES and
    /// writes sRGB to the swapchain.
    scene_color_format: vk::Format,
    swapchain_extent: vk::Extent2D,
    /// The window's current physical size in pixels. Used as the swapchain
    /// extent fallback when the surface reports `current_extent` as
    /// `u32::MAX` (Wayland / some X11 drivers), so the rendered image always
    /// matches the actual window size instead of a hardcoded 1280x720.
    window_size: (u32, u32),
    depth: Option<GpuImage>,
    // ── MSAA resolve targets ──
    msaa_color: Option<GpuImage>,
    msaa_depth: Option<GpuImage>,
    msaa_samples: vk::SampleCountFlags,
    render_pass: vk::RenderPass,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    wireframe_pipeline: vk::Pipeline,
    transparent_pipeline: vk::Pipeline,
    wireframe_enabled: bool,
    descriptor_pool: vk::DescriptorPool,
    descriptor_set_layout: vk::DescriptorSetLayout,
    tile_remap_set_layout: vk::DescriptorSetLayout,

    command_pool: vk::CommandPool,
    // Cached shader SPIR-V blobs. Populated at startup from build.rs-compiled
    // defaults; the reload path calls `compile_shader` to refresh a single
    // file. Used so we can hot-reload pipelines without always shelling
    // out to glslangValidator for the unchanged partner shader.
    chunk_vert_spirv: Vec<u8>,
    chunk_frag_spirv: Vec<u8>,
    ui_vert_spirv: Vec<u8>,
    ui_frag_spirv: Vec<u8>,
    sky_vert_spirv: Vec<u8>,
    sky_frag_spirv: Vec<u8>,
    post_vert_spirv: Vec<u8>,
    post_frag_spirv: Vec<u8>,
    entity_vert_spirv: Vec<u8>,
    entity_frag_spirv: Vec<u8>,
    atlas: AtlasTexture,
    fog_ubo: GpuBuffer,
    /// Tile material lookup table UBO (chunk descriptor binding 5). Updated
    /// each frame by the engine via [`Renderer::set_tile_material_table`]
    /// from the world's registry + the engine's water-level / strength
    /// scalars. Total size = `MaterialTable::SIZE_BYTES` (4112 bytes).
    tile_material_ubo: GpuBuffer,
    /// Per-frame scratch we copy the engine's `MaterialTable` into before
    /// uploading it to the host-visible UBO. Avoids aliasing engine-owned
    /// memory across the GPU write.
    pending_material_table: MaterialTable,
    /// Flushed once per frame in `flush_pending_ubos()`. Lets the engine
    /// decide WHEN to push (it owns the registry) without taking a borrow
    /// on the renderer at hot-path time.
    material_table_dirty: bool,

    /// Local water-body grid (chunk binding 11), laid out as a 16-byte header
    /// (`origin.x`, `origin.z`, `size`, `valid`) followed by two body layers
    /// per row-major cell. Each layer is eight floats: surface, bed, kind,
    /// amplitude, angle, rapids, pad, pad. Positive surface = actual water,
    /// negative = dry shore within two blocks (wet edges only), sentinel = no
    /// water. The wave fields drive the refracted caustic trace.
    water_surface_ubo: GpuBuffer,
    pending_water_surface: Vec<f32>,
    pending_water_surface_origin: [f32; 2],
    water_surface_dirty: bool,
    /// CPU ms spent on the most recent water-grid mapped write + flush.
    last_water_surface_upload_ms: f32,

    // â”€â”€ UI pipeline â”€â”€
    ui_pipeline: vk::Pipeline,
    ui_pipeline_layout: vk::PipelineLayout,
    ui_descriptor_set_layout: vk::DescriptorSetLayout,
    ui_descriptor_pool: vk::DescriptorPool,
    ui_descriptor_set: vk::DescriptorSet,
    font_texture: AtlasTexture,
    ui_atlas_texture: AtlasTexture,
    minimap_texture: crate::dynamic_texture::DynamicAtlasTexture,
    ui_vbo: GpuBuffer,
    ui_ibo: GpuBuffer,

    // â”€â”€ Sky pipeline â”€â”€
    sky_pipeline: vk::Pipeline,
    sky_pipeline_layout: vk::PipelineLayout,
    sky_descriptor_set_layout: vk::DescriptorSetLayout,
    sky_descriptor_pool: vk::DescriptorPool,
    sky_descriptor_set: vk::DescriptorSet,
    sky_ubo: GpuBuffer,

    // Panorama pipeline (title screen cubemap)
    panorama_pipeline: vk::Pipeline,
    panorama_pipeline_layout: vk::PipelineLayout,
    panorama_descriptor_set_layout: vk::DescriptorSetLayout,
    panorama_descriptor_pool: vk::DescriptorPool,
    panorama_descriptor_set: vk::DescriptorSet,
    panorama: crate::panorama::Panorama,
    /// `Some` when the user has no `assets/textures/panorama/*.png`
    /// files: holds the placeholder cubemap so Drop can release the
    /// underlying image + view + sampler + allocation. `None` when a
    /// real panorama was loaded this launch (everything lives on
    /// `panorama` instead).
    panorama_placeholder: Option<PanoramaPlaceholder>,
    panorama_vert_spirv: Vec<u8>,
    panorama_frag_spirv: Vec<u8>,

    // Entity pipeline
    entity_pipeline: vk::Pipeline,
    entity_pipeline_layout: vk::PipelineLayout,
    entity_vbo: GpuBuffer,
    entity_ibo: GpuBuffer,

    // Held item pipeline (ALWAYS depth compare, no write).
    entity_held_pipeline: vk::Pipeline,

    // ── Particle pipeline (subpass 1 of the main render pass) ──
    // Reads back the depth-written by chunks + entity + held item passes via
    // subpass 1's depth attachment (READ_ONLY_OPTIMAL) so chunks/held items
    // occlude particles naturally. Phase 1 uses the depth test; Phase 2 will
    // swap it for an input-attachment read to compute the soft fade.
    // Shares the chunk `pipeline_layout` (descriptor set is compatible) and
    // re-uses `entity_vbo` for the quad per-vertex data.
    particle_pipeline: vk::Pipeline,
    particle_pipeline_layout: vk::PipelineLayout,
    particle_depth_set_layout: vk::DescriptorSetLayout,
    particle_depth_descriptor_pool: vk::DescriptorPool,
    particle_depth_descriptor_sets: Vec<vk::DescriptorSet>,
    particle_vert_spirv: Vec<u8>,
    particle_frag_spirv: Vec<u8>,
    particle_instance_vbo: GpuBuffer,
    particle_manager: crate::particle::ParticleManager,
    particle_softness: f32,

    // Overlay pipeline (wireframe line rendering).
    overlay_pipeline: vk::Pipeline,
    overlay_pipeline_layout: vk::PipelineLayout,
    overlay_vbo: GpuBuffer,
    overlay_vert_spirv: Vec<u8>,
    overlay_frag_spirv: Vec<u8>,
    overlay_data: crate::overlay::OverlayData,

    // Model registry: loaded glTF models indexed by model_id.
    models: Vec<crate::model::Model>,

    // ── Ray-traced lighting ──
    /// GPU voxel grid (block IDs) ray marched by `chunk.frag`.
    voxel_grid: raytrace::VoxelGrid,
    /// Per-frame ray-tracing uniform (chunk descriptor binding 4).
    raytrace_ubo: GpuBuffer,
    /// Current frame's lighting state, flushed into `raytrace_ubo`.
    raytrace_state: crate::RaytraceLighting,
    /// Per-block opacity/emission/roughness table (binding 9).
    block_light_ubo: GpuBuffer,
    pending_block_light: crate::BlockLightTable,
    block_light_dirty: bool,
    emissive_lights_ubo: GpuBuffer,
    pending_emissive_lights: pipeline::EmissiveLightsUbo,
    emissive_lights_dirty: bool,
    /// Chunks waiting to be copied into the voxel grid.
    pending_light_chunks: Vec<(glam::IVec3, Vec<u8>)>,
    /// Pending re-centre of the grid, cleared + repopulated next frame.
    light_grid_reset: Option<glam::IVec3>,
    /// Persistent host-visible staging for light-grid uploads. Reusing one
    /// buffer avoids allocating/destroying a ~128 KiB buffer every refill.
    light_staging: Option<GpuBuffer>,
    light_staging_capacity: vk::DeviceSize,

    // â”€â”€ Offscreen color (for post-processing) â”€â”€
    offscreen_images: Vec<GpuImage>,
    offscreen_framebuffers: Vec<vk::Framebuffer>,

    // â”€â”€ Post pass â”€â”€
    post_render_pass: vk::RenderPass,
    post_pipeline: vk::Pipeline,
    post_pipeline_layout: vk::PipelineLayout,
    post_descriptor_set_layout: vk::DescriptorSetLayout,
    post_descriptor_pool: vk::DescriptorPool,
    post_descriptor_sets: Vec<vk::DescriptorSet>,
    post_sampler: vk::Sampler,
    /// NEAREST sampler for the scene depth copy.
    depth_sampler: vk::Sampler,
    post_framebuffers: Vec<vk::Framebuffer>,
    post_params: [f32; 4],
    /// Near/far and screen size, used by the water/reflection shader paths.
    proj_params: [f32; 4],
    /// View-projection matrix of the frame being recorded.
    view_proj_cache: glam::Mat4,
    // --- Slice 2: scene-opaque-color copy + transparent render pass ---
    /// Slice 2's `scene_opaque_color` image: a single-sample colour image
    /// (TRANSFER_DST + SAMPLED) sized to the offscreen colour extent. After
    /// the main render pass ends we `vkCmdCopyImage` from the offscreen
    /// resolve target into THIS image and transition to
    /// `SHADER_READ_ONLY_OPTIMAL`. The transparent chunk pipeline then
    /// samples it via chunk descriptor binding 6 for `TRANSLUCENT_ABSORB`
    /// (glass tinted absorption) and refracted-depth lookup (water).
    ///
    /// MVP simplification: a single shared image across frames. Per-frame
    /// ring-buffer swap will be added once we validate the COPY is sound.
    scene_opaque_color: GpuImage,
    /// Linear clamp-to-edge sampler shared by every frame's descriptor set
    /// for binding 6 (`scene_opaque_color`). `LINEAR` so refraction can
    /// sample neighbouring pixels without hard texel-edges producing moire.
    scene_opaque_sampler: vk::Sampler,
    /// NEAREST clamp-to-edge sampler for binding 7 (`scene_opaque_depth`).
    /// Exact-texel depth reads for the SSR ray-march (see slice-3 fields).
    scene_depth_sampler: vk::Sampler,
    /// Second render pass for slice 2. Created with `LOAD_OP` so it picks up
    /// the colour/depth images left behind by the main pass, draws the
    /// transparent chunk meshes (which sample `scene_opaque_color` via
    /// binding 6), and writes the result back. Sequenced between the main
    /// pass and the post pass in `draw_frame`.
    transparent_render_pass: vk::RenderPass,
    /// One framebuffer per swapchain image. Targets the same `offscreen_images`
    /// attachment pair the main pass uses so transparent draws composite on
    /// top of the opaque scene.
    transparent_framebuffers: Vec<vk::Framebuffer>,
    // --- Slice 3: reflections (scene_opaque_depth + reflection UBO) ---
    /// Single-sample depth companion to `scene_opaque_color`: after the main
    /// render pass the resolved scene depth is copied into this image
    /// (`record_scene_opaque_copy`) and the transparent chunk shader samples
    /// it via binding 7 for the SSR ray-march + water-column absorption.
    /// With MSAA, the main render pass resolves its multisampled depth into
    /// `depth` (Vulkan 1.2 `VkSubpassDescriptionDepthStencilResolve`) first.
    scene_opaque_depth: GpuImage,
    /// Reflection/environment UBO (chunk descriptor binding 8): sky colours,
    /// sun direction, near/far, underwater + SSR-valid flags, and the master
    /// reflection strength. Updated once per frame in `flush_pending_ubos`.
    reflection_ubo: GpuBuffer,
    /// Master reflection strength in [0, 1], pushed by the engine each frame
    /// via [`Renderer::set_reflection_strength`]. 0 disables reflections.
    reflection_strength: f32,
    /// True when a valid single-sample scene depth exists for the SSR
    /// ray-march: always when MSAA is off; with MSAA only when the device
    /// supports depth-stencil resolve (Vulkan 1.2+). When false the shader
    /// skips the ray-march and falls back to the analytic sky reflection.
    ssr_depth_valid: bool,
    /// True when the MAIN render pass was created with the 4th single-sample
    /// depth-resolve attachment (MSAA on + depth-stencil-resolve supported).
    /// Framebuffer creation (constructor + `recreate_swapchain`) must attach
    /// the matching `depth.view` then.
    depth_resolve_active: bool,

    frames: Vec<Frame>,
    /// One render-finished semaphore per swapchain image. A per-frame
    /// semaphore would be signalled again while the presentation engine might
    /// still be waiting on its previous signal (VUID-vkQueueSubmit-
    /// pSignalSemaphores-00067); tying the semaphore to the image guarantees
    /// it is only reused after that image is acquired again.
    present_semaphores: Vec<vk::Semaphore>,
    /// GPU-driven chunk pipeline: every chunk draws from its mega-buffers via
    /// indirect multi-draw, with Hi-Z occlusion culling. Always `Some`; kept
    /// optional so `Drop` can take ownership and destroy its Vulkan handles.
    gpu_driven: indirect::GpuDriven,
    /// Hi-Z depth pyramid sampled by the cull shader.
    hiz: Option<hiz::HiZ>,

    // â”€â”€ GPU timers â”€â”€
    query_pool: vk::QueryPool,
    timestamp_period: f32,
    timings: GpuTimings,
    /// CPU time (ms) spent recording the opaque chunk indirect dispatch this
    /// frame.
    chunk_record_cpu_ms: f32,

    /// Set when the window was resized; swapchain is recreated next draw.
    needs_resize: bool,
    frame_counter: usize,
    /// Dynamic lighting params set by the engine each frame for the
    /// physically-based day/night cycle.
    sky_fog: [f32; 3],
    sky_ambient_color: [f32; 3],
    sun_color: [f32; 3],
    sun_visibility: f32,
    night_factor: f32,
    game_time: f32,
    sky_underwater: bool,
    sun_dir: [f32; 3],
    /// Metadata about loaded texture packs (for engine UI).
    loaded_pack_infos: Vec<PackInfo>,
}

/// Information about a loaded texture pack, for display in the engine UI.
#[derive(Clone, Debug)]
pub struct PackInfo {
    pub name: String,
    pub description: String,
    pub version: String,
    pub author: String,
    pub tile_count: usize,
    pub animation_count: usize,
    pub enabled: bool,
}

/// Load texture pack tile mappings from `texture_packs_dir` (if configured)
/// and merge them with the base `textures_dir` mapping. Returns `(merged_mapping, pack_infos)`
/// where `pack_infos` contains metadata about each loaded pack for the UI.
fn load_pack_mapping(
    textures_dir: &Path,
    texture_packs_dir: Option<&Path>,
) -> (
    Option<std::collections::HashMap<u32, String>>,
    Vec<PackInfo>,
) {
    let packs_dir = match texture_packs_dir {
        Some(d) if d.is_dir() => d,
        Some(d) => {
            log::warn!(
                "texture_packs_dir configured but not found: {}",
                d.display()
            );
            return (None, Vec::new());
        }
        None => return (None, Vec::new()),
    };
    match voxel_asset_pipeline::texture_pack::load_all_texture_packs(packs_dir, textures_dir) {
        Ok((merged, packs)) => {
            let pack_infos: Vec<PackInfo> = packs
                .iter()
                .map(|p| PackInfo {
                    name: p.metadata().name.clone(),
                    description: p.metadata().description.clone(),
                    version: p.metadata().version.clone(),
                    author: p.metadata().author.clone(),
                    tile_count: p.metadata().tile_count,
                    animation_count: p.animations().len(),
                    enabled: true,
                })
                .collect();
            if !packs.is_empty() {
                log::info!(
                    "loaded {} texture pack(s) with {} overridden tile(s)",
                    packs.len(),
                    merged.len()
                );
            }
            let mapping = if merged.is_empty() {
                None
            } else {
                Some(merged)
            };
            (mapping, pack_infos)
        }
        Err(e) => {
            log::warn!("failed to load texture packs: {e}");
            (None, Vec::new())
        }
    }
}

impl Renderer {
    /// Create a complete renderer for `window`.
    ///
    /// `window_size` is the window's physical size in pixels at creation
    /// time; it is the fallback swapchain extent on platforms whose surface
    /// caps report `current_extent` as `u32::MAX` (Wayland, some X11).
    pub fn new(
        window_handle: RawWindowHandle,
        display_handle: RawDisplayHandle,
        config: RendererConfig,
        window_size: (u32, u32),
    ) -> Result<Self> {
        let entry = unsafe { Entry::load() }.map_err(|e| anyhow!("Vulkan loader: {e}"))?;

        // --- instance ---
        let instance = device::create_instance(&entry, display_handle, config.validation)?;

        let debug_messenger = if config.validation {
            device::create_debug_messenger(&entry, &instance).ok()
        } else {
            None
        };

        // --- surface ---
        let surface = unsafe {
            ash_window::create_surface(&entry, &instance, display_handle, window_handle, None)
        }
        .map_err(|e| anyhow!("create_surface: {e:?}"))?;
        let surface_instance = ash::khr::surface::Instance::new(&entry, &instance);

        // --- physical device + queues ---
        let (physical_device, queues) =
            device::pick_physical_device(&instance, &surface_instance, surface)?;

        // --- logical device ---
        let (device, graphics_queue, present_queue, draw_indirect_count, compute_queue) =
            device::create_logical_device(
                &instance,
                physical_device,
                queues,
                &surface_instance,
                surface,
            )?;
        let swapchain_device = ash::khr::swapchain::Device::new(&instance, &device);

        let alloc = ManuallyDrop::new(Arc::new(Alloc::new(&instance, physical_device, &device)?));

        // --- command pool ---
        let pool_info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(queues.graphics);
        let command_pool = unsafe { device.create_command_pool(&pool_info, None) }
            .context("create_command_pool")?;

        // --- atlas texture ---
        // The textures directory must exist and contain a textures.toml
        // config. If it doesn't, all tiles show the blue+black error pattern.
        let (pack_mapping, initial_pack_infos) = load_pack_mapping(
            config
                .textures_dir
                .as_deref()
                .unwrap_or_else(|| Path::new("")),
            config.texture_packs_dir.as_deref(),
        );
        let atlas_pixels = match config.textures_dir.as_deref() {
            Some(dir) if dir.is_dir() => build_atlas_with_packs(
                dir,
                pack_mapping.as_ref(),
                config.texture_packs_dir.as_deref(),
            ),
            _ => {
                log::warn!(
                    "no textures_dir configured or directory not found — all tiles will show error pattern"
                );
                build_atlas_with_textures(Path::new(""))
            }
        };
        // Cache shader SPIR-V at startup. `build.rs` has already compiled
        // them; we just borrow the bytes into owned Vec<u8> so the reload
        // path can update a single file via glslangValidator.
        let spirv = init::load_shader_blobs();
        let chunk_vert_spirv = spirv.chunk_vert;
        let chunk_frag_spirv = spirv.chunk_frag;
        let ui_vert_spirv = spirv.ui_vert;
        let ui_frag_spirv = spirv.ui_frag;
        let sky_vert_spirv = spirv.sky_vert;
        let sky_frag_spirv = spirv.sky_frag;
        let post_vert_spirv = spirv.post_vert;
        let post_frag_spirv = spirv.post_frag;
        let entity_vert_spirv = spirv.entity_vert;
        let entity_frag_spirv = spirv.entity_frag;
        let particle_vert_spirv = spirv.particle_vert;
        let particle_frag_spirv = spirv.particle_frag;
        let overlay_vert_spirv = spirv.overlay_vert;
        let overlay_frag_spirv = spirv.overlay_frag;
        let atlas =
            AtlasTexture::new(&device, &alloc, command_pool, graphics_queue, &atlas_pixels)?;

        // --- descriptor set layout + pool + fog UBO ---
        let descriptor_set_layout = pipeline::create_descriptor_set_layout(&device)?;
        let tile_remap_set_layout = pipeline::create_tile_remap_descriptor_set_layout(&device)?;
        // `max_sets = FRAMES_IN_FLIGHT * 2`: each frame in flight now has
        // TWO descriptor sets — the chunk material set (binding 0..8) and
        // the new tile_remap set (set 1 binding 0). Both are allocated from
        // the same pool.
        let descriptor_pool = pipeline::create_descriptor_pool(&device, FRAMES_IN_FLIGHT * 2)?;
        let tile_remap_descriptor_sets = pipeline::allocate_descriptor_sets(
            &device,
            descriptor_pool,
            tile_remap_set_layout,
            FRAMES_IN_FLIGHT,
        )?;
        let mut fog_ubo = GpuBuffer::host_visible(
            &device,
            &alloc,
            std::mem::size_of::<FogUbo>() as vk::DeviceSize,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            "fog_ubo",
        )?;
        {
            let fog = FogUbo {
                color_and_density: [
                    config.fog_color[0],
                    config.fog_color[1],
                    config.fog_color[2],
                    1.0,
                ],
                sun_color: [1.0, 0.97, 0.92, 1.0],
                sky_ambient: [0.34, 0.44, 0.62, 0.0],
                sun_dir_pad: [0.0, 1.0, 0.0, 0.0],
            };
            let slice = fog_ubo.mapped_slice_mut()?;
            let bytes: &[u8] = bytemuck::bytes_of(&fog);
            slice[..bytes.len()].copy_from_slice(bytes);
        }
        // Flush the init write so the first frame sees valid fog data.
        if let Err(e) = fog_ubo.flush_whole(&device) {
            log::warn!("fog_ubo init flush failed: {e}");
        } // Tile material lookup table: the descriptor binding 5 the chunk
          // shader uses for leaves SSS, wet-edge tint, sun caustics, and (later)
          // glass tinted absorption. Host-visible; the engine pushes a fresh
          // table each frame via `set_tile_material_table`.
        let tile_material_ubo = GpuBuffer::host_visible(
            &device,
            &alloc,
            MaterialTable::SIZE_BYTES as vk::DeviceSize,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            "tile_material_ubo",
        )?;
        // Deliberately NOT seeding the UBO here. The first frame's flush
        // will write whatever the engine pushed (defaulting to
        // MaterialTable::empty() if nothing was pushed yet). This avoids
        // the "init seeds zeros + first flush overwrites" double-upload
        // on frame 0.

        // Local water-surface grid (binding 11). Seeded with the sentinel and
        // valid=0 so the shader falls back to the global water-level scalar
        // until the engine pushes its first grid.
        let mut water_surface_ubo = GpuBuffer::host_visible(
            &device,
            &alloc,
            WATER_SURFACE_GRID_BYTES,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            "water_surface_ubo",
        )?;
        {
            let mut bytes = vec![0u8; WATER_SURFACE_GRID_BYTES as usize];
            for i in 0..WATER_SURFACE_GRID_FLOATS {
                let offset = WATER_SURFACE_GRID_HEADER as usize + i * 4;
                bytes[offset..offset + 4]
                    .copy_from_slice(bytemuck::bytes_of(&WATER_SURFACE_GRID_NONE));
            }
            water_surface_ubo.upload(&device, &bytes)?;
        }

        // --- render pass ---
        // We need the swapchain before framebuffers, and the render pass before
        // the pipeline. Build swapchain first.
        let (swapchain, swapchain_images, swapchain_format, swapchain_extent) =
            swapchain::create_swapchain(
                &device,
                &swapchain_device,
                &surface_instance,
                physical_device,
                surface,
                config.vsync,
                vk::Extent2D {
                    width: window_size.0,
                    height: window_size.1,
                },
            )?;
        let swapchain_image_views =
            swapchain::create_image_views(&device, &swapchain_images, swapchain_format)?;

        // HDR scene target for the lighting pipeline.
        let scene_color_format =
            init::scene_color_format(&instance, physical_device, swapchain_format);

        let depth_format = device::find_depth_format(&instance, physical_device);

        // Resolve the requested MSAA sample count against what the device supports.
        let msaa_samples =
            init::resolve_msaa_samples(&instance, physical_device, config.msaa_samples);
        if msaa_samples != vk::SampleCountFlags::TYPE_1 {
            log::info!("MSAA {:?} enabled", msaa_samples);
        }

        // ── Depth-stencil-resolve support (for the SSR scene-depth copy) ──
        let depth_resolve_mode = init::probe_depth_resolve(&instance, physical_device);
        // The SSR scene-depth copy is valid without MSAA (the single-sample
        // depth attachment is copied directly) and with MSAA only when depth
        // resolve works. Recorded once here; surfaced to the shader via the
        // reflection UBO's `proj_misc.w` flag.
        let ssr_depth_valid =
            msaa_samples == vk::SampleCountFlags::TYPE_1 || depth_resolve_mode.is_some();

        let render_pass = pipeline::create_render_pass(
            &device,
            scene_color_format,
            depth_format,
            msaa_samples,
            depth_resolve_mode,
        )?;
        // The slice-2 transparent render pass is created BEFORE the chunk
        // pipelines so `transparent_pipeline` can be created directly against
        // it (instead of relying on render-pass compatibility with the main
        // pass, which silently broke once the main pass grew a 4th
        // attachment).
        let transparent_render_pass = pipeline::create_transparent_render_pass(
            &device,
            scene_color_format,
            depth_format,
            vk::SampleCountFlags::TYPE_1,
        )?;
        let pipeline_layout = pipeline::create_pipeline_layout(
            &device,
            descriptor_set_layout,
            tile_remap_set_layout,
        )?;
        let pipeline = pipeline::create_graphics_pipeline(
            &device,
            render_pass,
            pipeline_layout,
            pipeline::GraphicsPipelineConfig {
                polygon_mode: vk::PolygonMode::FILL,
                cull_mode: vk::CullModeFlags::BACK,
                vs_spirv: &chunk_vert_spirv,
                fs_spirv: &chunk_frag_spirv,
                msaa_samples,
                depth_write: true,
                vertex_layout: pipeline::VertexLayout::PackedChunk,
            },
        )?;
        let wireframe_pipeline = pipeline::create_graphics_pipeline(
            &device,
            render_pass,
            pipeline_layout,
            pipeline::GraphicsPipelineConfig {
                polygon_mode: vk::PolygonMode::LINE,
                cull_mode: vk::CullModeFlags::BACK,
                vs_spirv: &chunk_vert_spirv,
                fs_spirv: &chunk_frag_spirv,
                msaa_samples,
                depth_write: true,
                vertex_layout: pipeline::VertexLayout::PackedChunk,
            },
        )?;
        // The transparent pipeline is created against the TRANSPARENT render
        // pass (not the main pass): it is only ever bound inside
        // `transparent_render_pass` (slice 2), and after the main pass grew a
        // 4th (depth-resolve) attachment the two passes are no longer
        // trivially compatible.
        // Depth write is DISABLED for transparent geometry so water/glass
        // don't occlude each other or corrupt the depth buffer for SSAO.
        // MSAA is forced to 1x for the transparent pass: the water shader's
        // SSR ray-march is extremely expensive at 4x (24 texture fetches per
        // step × 4 samples), and transparent geometry doesn't benefit much
        // from MSAA anyway.  This eliminates the GPU timeout (device lost)
        // that occurs when large water surfaces are in view.
        let transparent_pipeline = pipeline::create_graphics_pipeline(
            &device,
            transparent_render_pass,
            pipeline_layout,
            pipeline::GraphicsPipelineConfig {
                polygon_mode: vk::PolygonMode::FILL,
                cull_mode: vk::CullModeFlags::NONE,
                vs_spirv: &chunk_vert_spirv,
                fs_spirv: &chunk_frag_spirv,
                msaa_samples: vk::SampleCountFlags::TYPE_1,
                depth_write: false,
                vertex_layout: pipeline::VertexLayout::PackedChunk,
            },
        )?;

        // ── Particle descriptor set layout + pipeline layout (Phase 2) ──
        // Created BEFORE the depth GpuImage so the depth-input descriptor
        // sets (allocated just below) can reference the set layout, and so
        // `create_particle_pipeline` later in this function can reference the
        // pipeline layout.
        let particle_depth_set_layout = pipeline::create_particle_descriptor_set_layout(&device)?;
        let particle_pipeline_layout = pipeline::create_particle_pipeline_layout(
            &device,
            descriptor_set_layout,
            particle_depth_set_layout,
        )?;
        let depth = GpuImage::depth(&device, &alloc, swapchain_extent, depth_format)?;

        // ── MSAA resolve images (multisampled color + depth) ──
        let (msaa_color_img, msaa_depth_img) = if msaa_samples != vk::SampleCountFlags::TYPE_1 {
            let color = GpuImage::color_attachment_msaa(
                &device,
                &alloc,
                swapchain_extent,
                scene_color_format,
                msaa_samples,
                "msaa_color",
            )?;
            let depth_msaa = GpuImage::depth_msaa(
                &device,
                &alloc,
                swapchain_extent,
                depth_format,
                msaa_samples,
            )?;
            (Some(color), Some(depth_msaa))
        } else {
            (None, None)
        };

        // Particle depth-input descriptor pool: FRAMES_IN_FLIGHT sets, each
        // with one INPUT_ATTACHMENT at binding 0 pointing at `depth.view`.
        let particle_depth_pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::INPUT_ATTACHMENT,
            descriptor_count: FRAMES_IN_FLIGHT as u32,
        }];
        let particle_depth_pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(FRAMES_IN_FLIGHT as u32)
            .pool_sizes(&particle_depth_pool_sizes);
        let particle_depth_descriptor_pool =
            unsafe { device.create_descriptor_pool(&particle_depth_pool_info, None) }
                .map_err(|e| anyhow!("create_particle_depth_descriptor_pool: {e:?}"))?;
        let particle_depth_set_layouts_ref = [particle_depth_set_layout];
        let particle_depth_alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(particle_depth_descriptor_pool)
            .set_layouts(&particle_depth_set_layouts_ref);
        let particle_depth_descriptor_sets =
            unsafe { device.allocate_descriptor_sets(&particle_depth_alloc_info) }
                .map_err(|e| anyhow!("allocate_particle_depth_descriptor_sets: {e:?}"))?;
        // Use MSAA depth view for particle input when MSAA is active.
        let particle_depth_view = if msaa_samples != vk::SampleCountFlags::TYPE_1 {
            msaa_depth_img.as_ref().unwrap().view
        } else {
            depth.view
        };
        for &set in &particle_depth_descriptor_sets {
            pipeline::update_particle_descriptor_set(&device, set, particle_depth_view);
        }

        // â”€â”€ Offscreen color images (post-processing source) â”€â”€
        // The main render pass writes to these instead of the swapchain images.
        let mut offscreen_images = Vec::with_capacity(swapchain_images.len());
        for i in 0..swapchain_images.len() {
            let img = GpuImage::color_attachment(
                &device,
                &alloc,
                swapchain_extent,
                scene_color_format,
                "offscreen",
            )?;
            let cmd_init = begin_one_time(&device, command_pool)?;
            transition_image_layout(
                &device,
                cmd_init,
                img.image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageAspectFlags::COLOR,
                1,
                1,
            );
            end_and_submit(&device, command_pool, graphics_queue, cmd_init)?;
            offscreen_images.push(img);
            let _ = i;
        }
        let offscreen_framebuffers = if msaa_samples != vk::SampleCountFlags::TYPE_1 {
            // With MSAA: 3 attachments – msaa_color (MSAA), msaa_depth (MSAA),
            // offscreen (resolve) — plus a 4th single-sample depth-resolve
            // attachment when depth-stencil-resolve is active.
            let msaa_c = msaa_color_img.as_ref().unwrap();
            let msaa_d = msaa_depth_img.as_ref().unwrap();
            let depth_resolve_active = depth_resolve_mode.is_some();
            offscreen_images
                .iter()
                .map(|img| {
                    if depth_resolve_active {
                        create_framebuffer_with(
                            &device,
                            render_pass,
                            &[msaa_c.view, msaa_d.view, img.view, depth.view],
                            swapchain_extent,
                        )
                    } else {
                        create_framebuffer_with(
                            &device,
                            render_pass,
                            &[msaa_c.view, msaa_d.view, img.view],
                            swapchain_extent,
                        )
                    }
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            // Without MSAA: 2 attachments – offscreen color + depth
            offscreen_images
                .iter()
                .map(|img| {
                    create_framebuffer_with(
                        &device,
                        render_pass,
                        &[img.view, depth.view],
                        swapchain_extent,
                    )
                })
                .collect::<Result<Vec<_>>>()?
        };

        // ── Ray-traced lighting resources ──
        let voxel_grid = raytrace::VoxelGrid::new(
            &device,
            &alloc,
            command_pool,
            graphics_queue,
        )?;
        let raytrace_ubo = GpuBuffer::host_visible(
            &device,
            &alloc,
            std::mem::size_of::<RaytraceUbo>() as vk::DeviceSize,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            "raytrace_ubo",
        )?;
        let block_light_ubo = GpuBuffer::host_visible(
            &device,
            &alloc,
            crate::BlockLightTable::SIZE_BYTES as vk::DeviceSize,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            "block_light_ubo",
        )?;
        let emissive_lights_ubo = GpuBuffer::host_visible(
            &device,
            &alloc,
            std::mem::size_of::<pipeline::EmissiveLightsUbo>() as vk::DeviceSize,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            "emissive_lights_ubo",
        )?;

        // --- per-frame resources ---
        // Allocate FRAMES_IN_FLIGHT chunk material descriptor sets (one per
        // frame-in-flight, each set covers bindings 0..8 of the chunk
        // material pipeline layout). The companion tile_remap sets live
        // separately in `tile_remap_descriptor_sets`.
        let descriptor_sets = pipeline::allocate_descriptor_sets(
            &device,
            descriptor_pool,
            descriptor_set_layout,
            FRAMES_IN_FLIGHT,
        )?;
        // ----- Slice 2: scene_opaque_color image + linear sampler + transparent render pass -----
        // Allocates a single full-resolution color image (TRANSFER_DST +
        // SAMPLED, NO_COLOR_ATTACHMENT) that the transparent chunk pipeline
        // samples as binding 6. We create it BEFORE the descriptor set
        // updates below so the (view, sampler) pair is available at bind time.
        // MVP simplification: a single shared image across frames; per-frame
        // ring-buffer swap is a follow-up.
        let scene_opaque_color = GpuImage::scene_opaque(
            &device,
            &alloc,
            swapchain_extent,
            scene_color_format,
            "scene_opaque_color",
        )?;
        let scene_opaque_sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )
        }
        .map_err(|e| anyhow!("create_scene_opaque_sampler: {e:?}"))?;
        // Transition the new image from UNDEFINED to SHADER_READ_ONLY_OPTIMAL
        // so the very first descriptor binding of binding 6 is valid (no
        // undefined layout). The COPY each frame will reset the layout
        // back to TRANSFER_DST, do its work, and barrier it to
        // SHADER_READ_ONLY_OPTIMAL before the transparent pass starts.
        {
            let cmd_init = begin_one_time(&device, command_pool)?;
            transition_image_layout(
                &device,
                cmd_init,
                scene_opaque_color.image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageAspectFlags::COLOR,
                1,
                1,
            );
            end_and_submit(&device, command_pool, graphics_queue, cmd_init)?;
        }
        // ----- Slice 3: scene_opaque_depth image + reflection UBO -----
        // The depth companion to scene_opaque_color (binding 7). Same initial
        // transition dance: start in SHADER_READ_ONLY_OPTIMAL so the first
        // descriptor binding is valid; the per-frame copy re-barriers through
        // TRANSFER_DST.
        let scene_opaque_depth = GpuImage::scene_opaque_depth(
            &device,
            &alloc,
            swapchain_extent,
            depth_format,
            "scene_opaque_depth",
        )?;
        {
            let cmd_init = begin_one_time(&device, command_pool)?;
            transition_image_layout(
                &device,
                cmd_init,
                scene_opaque_depth.image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageAspectFlags::DEPTH,
                1,
                1,
            );
            end_and_submit(&device, command_pool, graphics_queue, cmd_init)?;
        }
        // NEAREST clamp sampler for the scene-depth copy (binding 7). NEAREST
        // because ray-marching wants the exact texel depth (linear filtering
        // would smear depth across silhouette edges → false SSR hits), and
        // D32 depth formats are not guaranteed to be linear-filterable.
        let scene_depth_sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::NEAREST)
                    .min_filter(vk::Filter::NEAREST)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )
        }
        .map_err(|e| anyhow!("create_scene_depth_sampler: {e:?}"))?;
        // Reflection/environment UBO (binding 8). Single shared buffer
        // updated once per frame after the frame-fence wait, same pattern as
        // the tile material UBO.
        let reflection_ubo = GpuBuffer::host_visible(
            &device,
            &alloc,
            std::mem::size_of::<pipeline::ReflectionUbo>() as vk::DeviceSize,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            "reflection_ubo",
        )?;

        // Second render pass: LOAD_OP color + depth, samples scene_opaque via
        // binding 6. One framebuffer per offscreen image (uniform extent).
        // NOTE: `transparent_render_pass` itself was created earlier, right
        // after the main render pass, so `transparent_pipeline` could be
        // built against it.
        // The transparent pass is always single-sample (MSAA=1) to avoid
        // the GPU timeout from running the expensive water SSR shader at
        // 4x resolution. Framebuffers always use the non-MSAA path.
        let transparent_framebuffers = offscreen_images
            .iter()
            .map(|img| {
                create_framebuffer_with(
                    &device,
                    transparent_render_pass,
                    &[img.view, depth.view],
                    swapchain_extent,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let mut present_semaphores = Vec::with_capacity(swapchain_images.len());
        for _ in 0..swapchain_images.len() {
            present_semaphores.push(unsafe {
                device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
            }?);
        }
        let mut frames = Vec::with_capacity(FRAMES_IN_FLIGHT);
        for (idx_within_fif, &descriptor_set) in
            descriptor_sets.iter().take(FRAMES_IN_FLIGHT).enumerate()
        {
            let cmd = {
                let alloc_info = vk::CommandBufferAllocateInfo::default()
                    .command_pool(command_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1);
                unsafe { device.allocate_command_buffers(&alloc_info) }?[0]
            };
            let in_flight_fence = unsafe {
                device.create_fence(
                    &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                    None,
                )
            }?;
            let image_available =
                unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }?;
            let camera_ubo = GpuBuffer::host_visible(
                &device,
                &alloc,
                std::mem::size_of::<CameraUbo>() as vk::DeviceSize,
                vk::BufferUsageFlags::UNIFORM_BUFFER,
                "camera_ubo",
            )?;
            // Bind this frame's camera UBO + shared atlas + shared fog + voxel
            // grid + ray-trace UBO + material and block-light tables + slot-6/7
            // scene copies + slot-8 reflection UBO.
            pipeline::update_descriptor_set(
                &device,
                descriptor_set,
                pipeline::DescriptorResources {
                    camera_buffer: camera_ubo.buffer,
                    fog_buffer: fog_ubo.buffer,
                    atlas_view: atlas.view,
                    atlas_sampler: atlas.sampler,
                    voxel_view: voxel_grid.view(),
                    voxel_sampler: voxel_grid.sampler(),
                    raytrace_buffer: raytrace_ubo.buffer,
                    material_table_buffer: tile_material_ubo.buffer,
                    material_table_size: MaterialTable::SIZE_BYTES as vk::DeviceSize,
                    scene_opaque_view: scene_opaque_color.view,
                    scene_opaque_sampler,
                    scene_depth_view: scene_opaque_depth.view,
                    scene_depth_sampler,
                    reflection_buffer: reflection_ubo.buffer,
                    block_light_buffer: block_light_ubo.buffer,
                    block_light_size: crate::BlockLightTable::SIZE_BYTES as vk::DeviceSize,
                    emissive_lights_buffer: emissive_lights_ubo.buffer,
                    emissive_lights_size: std::mem::size_of::<pipeline::EmissiveLightsUbo>()
                        as vk::DeviceSize,
                    water_surface_buffer: water_surface_ubo.buffer,
                    water_surface_size: WATER_SURFACE_GRID_BYTES,
                },
            );
            // Tile-remap UBO: 256 u32 entries (= 1024 B). Currently an
            // identity map so the chunk shader's `tile_remap.map[frag_tile]`
            // returns the canonical tile index; future animated-tile logic
            // updates this in place.
            let mut tile_remap_ubo = GpuBuffer::host_visible(
                &device,
                &alloc,
                std::mem::size_of::<pipeline::TileRemapUbo>() as vk::DeviceSize,
                vk::BufferUsageFlags::UNIFORM_BUFFER,
                "tile_remap_ubo",
            )?;
            {
                let mut map = [0u32; 256];
                for (i, slot) in map.iter_mut().enumerate() {
                    *slot = i as u32;
                }
                let remap = pipeline::TileRemapUbo { map };
                tile_remap_ubo.upload(&device, bytemuck::bytes_of(&remap))?;
            }
            pipeline::update_tile_remap_descriptor_set(
                &device,
                tile_remap_descriptor_sets[idx_within_fif],
                tile_remap_ubo.buffer,
            );
            frames.push(Frame {
                cmd,
                in_flight_fence,
                image_available,
                camera_ubo,
                descriptor_set,
                tile_remap_ubo,
                tile_remap_descriptor_set: tile_remap_descriptor_sets[idx_within_fif],
            });
        }

        // â”€â”€ UI pipeline â”€â”€
        let font = crate::ui::FontAtlas::new();
        let font_texture =
            AtlasTexture::new(&device, &alloc, command_pool, graphics_queue, &font.atlas)?;
        // Procedural UI atlas (buttons, slots, panels, HUD icons) — generated
        // on the CPU once at startup, uploaded like any other atlas texture.
        let ui_atlas_texture = AtlasTexture::new(
            &device,
            &alloc,
            command_pool,
            graphics_queue,
            &crate::ui_atlas::ui_atlas(),
        )?;
        let ui_descriptor_set_layout = pipeline::create_ui_descriptor_set_layout(&device)?;
        // Separate pool for the UI descriptor set (4 image samplers: block + font + minimap + ui).
        let ui_pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: 4,
        }];
        let ui_pool_info = vk::DescriptorPoolCreateInfo::default()
            .pool_sizes(&ui_pool_sizes)
            .max_sets(1)
            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET);
        let ui_descriptor_pool = unsafe { device.create_descriptor_pool(&ui_pool_info, None) }
            .map_err(|e| anyhow!("create_ui_descriptor_pool: {e:?}"))?;
        let ui_descriptor_set = pipeline::allocate_ui_descriptor_set(
            &device,
            ui_descriptor_pool,
            ui_descriptor_set_layout,
        )?;

        // Create a placeholder minimap texture (256×256, will be uploaded later).
        let minimap_texture = crate::dynamic_texture::DynamicAtlasTexture::new(
            &device,
            &alloc,
            command_pool,
            graphics_queue,
            256,
            256,
        )?;

        pipeline::update_ui_descriptor_set(
            &device,
            ui_descriptor_set,
            pipeline::UiTextures {
                block: (atlas.view, atlas.sampler),
                font: (font_texture.view, font_texture.sampler),
                minimap: (minimap_texture.view, minimap_texture.sampler),
                ui: (ui_atlas_texture.view, ui_atlas_texture.sampler),
            },
        );
        let ui_pipeline_layout =
            pipeline::create_ui_pipeline_layout(&device, ui_descriptor_set_layout)?;
        let ui_pipeline = pipeline::create_ui_pipeline(
            &device,
            transparent_render_pass,
            ui_pipeline_layout,
            &ui_vert_spirv,
            &ui_frag_spirv,
            vk::SampleCountFlags::TYPE_1,
        )?;

        // Persistent host-visible buffers for UI vertices/indices (re-uploaded
        // each frame). 256 KB each is way more than a simple HUD needs.
        let ui_vbo = GpuBuffer::host_visible(
            &device,
            &alloc,
            256 * 1024,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            "ui_vbo",
        )?;
        let ui_ibo = GpuBuffer::host_visible(
            &device,
            &alloc,
            256 * 1024,
            vk::BufferUsageFlags::INDEX_BUFFER,
            "ui_ibo",
        )?;

        // â”€â”€ Sky pipeline â”€â”€
        let sky_descriptor_set_layout = pipeline::create_sky_descriptor_set_layout(&device)?;
        let sky_pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::UNIFORM_BUFFER,
            descriptor_count: 1,
        }];
        let sky_pool_info = vk::DescriptorPoolCreateInfo::default()
            .pool_sizes(&sky_pool_sizes)
            .max_sets(1)
            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET);
        let sky_descriptor_pool = unsafe { device.create_descriptor_pool(&sky_pool_info, None) }
            .map_err(|e| anyhow!("create_sky_descriptor_pool: {e:?}"))?;
        let sky_layouts = [sky_descriptor_set_layout];
        let sky_alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(sky_descriptor_pool)
            .set_layouts(&sky_layouts);
        let sky_sets = unsafe { device.allocate_descriptor_sets(&sky_alloc_info) }
            .map_err(|e| anyhow!("allocate_sky_descriptor_set: {e:?}"))?;
        let sky_descriptor_set = sky_sets[0];
        let sky_ubo = GpuBuffer::host_visible(
            &device,
            &alloc,
            std::mem::size_of::<SkyUbo>() as vk::DeviceSize,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            "sky_ubo",
        )?;
        // Bind sky UBO to the descriptor set.
        let sky_buf_info = vk::DescriptorBufferInfo::default()
            .buffer(sky_ubo.buffer)
            .offset(0)
            .range(std::mem::size_of::<SkyUbo>() as u64);
        let sky_buf_infos = [sky_buf_info];
        let sky_writes = [vk::WriteDescriptorSet::default()
            .dst_set(sky_descriptor_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .buffer_info(&sky_buf_infos)];
        unsafe { device.update_descriptor_sets(&sky_writes, &[]) };
        let sky_pipeline_layout =
            pipeline::create_sky_pipeline_layout(&device, sky_descriptor_set_layout)?;
        let sky_pipeline = pipeline::create_sky_pipeline(
            &device,
            render_pass,
            sky_pipeline_layout,
            &sky_vert_spirv,
            &sky_frag_spirv,
            msaa_samples,
        )?;

        // Panorama pipeline (title screen cubemap)
        let panorama_vert_spirv: Vec<u8> =
            include_bytes!(concat!(env!("OUT_DIR"), "/panorama.vert.spv")).to_vec();
        let panorama_frag_spirv: Vec<u8> =
            include_bytes!(concat!(env!("OUT_DIR"), "/panorama.frag.spv")).to_vec();
        let panorama_descriptor_set_layout =
            pipeline::create_panorama_descriptor_set_layout(&device)?;
        let panorama_pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: 1,
        }];
        let panorama_pool_info = vk::DescriptorPoolCreateInfo::default()
            .pool_sizes(&panorama_pool_sizes)
            .max_sets(1)
            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET);
        let panorama_descriptor_pool =
            unsafe { device.create_descriptor_pool(&panorama_pool_info, None) }
                .map_err(|e| anyhow!("create_panorama_descriptor_pool: {e:?}"))?;
        let panorama_layouts = [panorama_descriptor_set_layout];
        let panorama_alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(panorama_descriptor_pool)
            .set_layouts(&panorama_layouts);
        let panorama_sets = unsafe { device.allocate_descriptor_sets(&panorama_alloc_info) }
            .map_err(|e| anyhow!("allocate_panorama_descriptor_set: {e:?}"))?;
        let panorama_descriptor_set = panorama_sets[0];

        // Try to load panorama cubemap from assets/textures/panorama/.
        let panorama_dir = std::path::Path::new("assets/textures/panorama");
        let panorama = crate::panorama::Panorama::load(
            &device,
            &alloc,
            command_pool,
            graphics_queue,
            panorama_dir,
        );

        // Create a 1x1 placeholder cubemap if panorama didn't load (so the
        // descriptor set always has a valid image view bound). The
        // placeholder is owned by the renderer (not a `let` local) so
        // [`Renderer::drop`] can release the four underlying Vulkan
        // resources + `gpu_allocator` allocation; pre-refactor these
        // silently leaked at shutdown.
        let panorama_view_for_binding;
        let panorama_sampler_for_binding;
        let panorama_placeholder: Option<PanoramaPlaceholder>;
        if panorama.loaded {
            panorama_view_for_binding = panorama.view;
            panorama_sampler_for_binding = panorama.sampler;
            panorama_placeholder = None;
        } else {
            // Create a tiny 1x1x6 cubemap as placeholder.
            let placeholder_create = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .extent(vk::Extent3D {
                    width: 1,
                    height: 1,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(6)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .flags(vk::ImageCreateFlags::CUBE_COMPATIBLE);
            let placeholder_img = unsafe { device.create_image(&placeholder_create, None) }
                .map_err(|e| anyhow!("panorama placeholder image: {e:?}"))?;
            let req = unsafe { device.get_image_memory_requirements(placeholder_img) };
            let placeholder_alloc =
                alloc.allocate(&gpu_allocator::vulkan::AllocationCreateDesc {
                    name: "panorama_placeholder",
                    requirements: req,
                    location: MemoryLocation::GpuOnly,
                    linear: false,
                    allocation_scheme: gpu_allocator::vulkan::AllocationScheme::GpuAllocatorManaged,
                })?;
            unsafe {
                device
                    .bind_image_memory(
                        placeholder_img,
                        placeholder_alloc.memory(),
                        placeholder_alloc.offset(),
                    )
                    .map_err(|e| anyhow!("panorama placeholder bind: {e:?}"))?;
            }
            // Transition to SHADER_READ.
            let cmd_ph = begin_one_time(&device, command_pool)?;
            transition_image_layout(
                &device,
                cmd_ph,
                placeholder_img,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageAspectFlags::COLOR,
                1,
                6,
            );
            end_and_submit(&device, command_pool, graphics_queue, cmd_ph)?;

            let view_info = vk::ImageViewCreateInfo::default()
                .image(placeholder_img)
                .view_type(vk::ImageViewType::CUBE)
                .format(vk::Format::R8G8B8A8_UNORM)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 6,
                });
            let placeholder_view = unsafe { device.create_image_view(&view_info, None) }
                .map_err(|e| anyhow!("panorama placeholder view: {e:?}"))?;
            let sampler_info = vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::LINEAR)
                .min_filter(vk::Filter::LINEAR)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
            let placeholder_sampler = unsafe { device.create_sampler(&sampler_info, None) }
                .map_err(|e| anyhow!("panorama placeholder sampler: {e:?}"))?;
            panorama_view_for_binding = placeholder_view;
            panorama_sampler_for_binding = placeholder_sampler;
            panorama_placeholder = Some(PanoramaPlaceholder {
                image: placeholder_img,
                view: placeholder_view,
                sampler: placeholder_sampler,
                allocation: Some(placeholder_alloc),
            });
        }

        // Write the panorama descriptor set.
        let panorama_img_info = vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image_view(panorama_view_for_binding)
            .sampler(panorama_sampler_for_binding);
        let panorama_img_infos = [panorama_img_info];
        let panorama_writes = [vk::WriteDescriptorSet::default()
            .dst_set(panorama_descriptor_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&panorama_img_infos)];
        unsafe { device.update_descriptor_sets(&panorama_writes, &[]) };

        let panorama_pipeline_layout =
            pipeline::create_panorama_pipeline_layout(&device, panorama_descriptor_set_layout)?;
        let panorama_pipeline = pipeline::create_panorama_pipeline(
            &device,
            render_pass,
            panorama_pipeline_layout,
            &panorama_vert_spirv,
            &panorama_frag_spirv,
            msaa_samples,
        )?;

        // Entity pipeline (shares chunk descriptor set layout).
        let entity_pipeline_layout =
            crate::entity::create_entity_pipeline_layout(&device, descriptor_set_layout)?;
        let entity_pipeline = crate::entity::create_entity_pipeline(
            &device,
            render_pass,
            entity_pipeline_layout,
            &entity_vert_spirv,
            &entity_frag_spirv,
            msaa_samples,
        )?;
        let entity_vbo = GpuBuffer::host_visible(
            &device,
            &alloc,
            64 * 1024,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            "entity_vbo",
        )?;
        let entity_ibo = GpuBuffer::host_visible(
            &device,
            &alloc,
            64 * 1024,
            vk::BufferUsageFlags::INDEX_BUFFER,
            "entity_ibo",
        )?;
        let entity_held_pipeline = crate::entity::create_held_item_pipeline(
            &device,
            render_pass,
            entity_pipeline_layout,
            &entity_vert_spirv,
            &entity_frag_spirv,
            msaa_samples,
        )?;

        // ── Particle pipeline (subpass 1) ──
        // Uses the dedicated particle pipeline layout created earlier in this
        // function (`particle_pipeline_layout`) whose set 0 is the chunk
        // layout and set 1 is the particle depth-input layout.
        let particle_pipeline = pipeline::create_particle_pipeline(
            &device,
            render_pass,
            particle_pipeline_layout,
            &particle_vert_spirv,
            &particle_frag_spirv,
            msaa_samples,
        )?;
        // MAX_PARTICLES (4096) * 32 B = 128 KB. Matches the particle_module
        // cap so we never overflow. Host-visible (no staging needed; we
        // rebuild contents each frame and the GPU reads on the same frame).
        let particle_instance_size: vk::DeviceSize = (crate::particle::MAX_PARTICLES
            * std::mem::size_of::<crate::particle::ParticleInstance>())
            as vk::DeviceSize;
        let particle_instance_vbo = GpuBuffer::host_visible(
            &device,
            &alloc,
            particle_instance_size,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            "particle_instance_vbo",
        )?;
        let overlay_pipeline_layout = crate::overlay::create_overlay_pipeline_layout(&device)?;
        let overlay_pipeline = crate::overlay::create_overlay_pipeline(
            &device,
            render_pass,
            overlay_pipeline_layout,
            &overlay_vert_spirv,
            &overlay_frag_spirv,
            msaa_samples,
        )?;
        let overlay_vbo = GpuBuffer::host_visible(
            &device,
            &alloc,
            8192 * 16,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            "overlay_vbo",
        )?;

        // â”€â”€ Post pass init â”€â”€
        let post_render_pass = pipeline::create_post_render_pass(&device, swapchain_format)?;
        let post_descriptor_set_layout = pipeline::create_post_descriptor_set_layout(&device)?;
        let post_pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: swapchain_images.len() as u32 * 2, // scene_color + depth (SSAO)
        }];
        let post_pool_info = vk::DescriptorPoolCreateInfo::default()
            .pool_sizes(&post_pool_sizes)
            .max_sets(swapchain_images.len() as u32)
            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET);
        let post_descriptor_pool = unsafe { device.create_descriptor_pool(&post_pool_info, None) }
            .map_err(|e| anyhow!("create_post_descriptor_pool: {e:?}"))?;
        let post_layouts = vec![post_descriptor_set_layout; swapchain_images.len()];
        let post_alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(post_descriptor_pool)
            .set_layouts(&post_layouts);
        let post_sets = unsafe { device.allocate_descriptor_sets(&post_alloc_info) }
            .map_err(|e| anyhow!("allocate_post_descriptor_sets: {e:?}"))?;
        let post_sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )
        }
        .map_err(|e| anyhow!("create_post_sampler: {e:?}"))?;
        let depth_sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::NEAREST)
                    .min_filter(vk::Filter::NEAREST)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )
        }
        .map_err(|e| anyhow!("create_depth_sampler: {e:?}"))?;
        let post_descriptor_sets: Vec<vk::DescriptorSet> = post_sets;
        {
            let img_infos: Vec<vk::DescriptorImageInfo> = post_descriptor_sets
                .iter()
                .enumerate()
                .map(|(i, _)| {
                    vk::DescriptorImageInfo::default()
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .image_view(offscreen_images[i].view)
                        .sampler(post_sampler)
                })
                .collect();
            let depth_img_infos: Vec<vk::DescriptorImageInfo> = post_descriptor_sets
                .iter()
                .map(|_| {
                    vk::DescriptorImageInfo::default()
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .image_view(depth.view)
                        .sampler(depth_sampler)
                })
                .collect();
            let mut writes: Vec<vk::WriteDescriptorSet> = post_descriptor_sets
                .iter()
                .enumerate()
                .map(|(i, &set)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&img_infos[i..i + 1])
                })
                .collect();
            // Add depth buffer binding (binding 1) for SSAO.
            for (i, &set) in post_descriptor_sets.iter().enumerate() {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&depth_img_infos[i..i + 1]),
                );
            }
            unsafe { device.update_descriptor_sets(&writes, &[]) };
        }
        let post_pipeline_layout =
            pipeline::create_post_pipeline_layout(&device, post_descriptor_set_layout)?;
        let post_pipeline = pipeline::create_post_pipeline(
            &device,
            post_render_pass,
            post_pipeline_layout,
            &post_vert_spirv,
            &post_frag_spirv,
        )?;
        let post_framebuffers: Vec<vk::Framebuffer> = swapchain_image_views
            .iter()
            .map(|&view| {
                create_framebuffer_with(&device, post_render_pass, &[view], swapchain_extent)
            })
            .collect::<Result<Vec<_>>>()?;

        // â”€â”€ GPU timestamp query pool â”€â”€
        let limits = unsafe { instance.get_physical_device_properties(physical_device) }.limits;
        let timestamp_period = limits.timestamp_period;
        let query_pool_info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(GPU_TIMESTAMP_COUNT * FRAMES_IN_FLIGHT as u32);
        let query_pool = unsafe { device.create_query_pool(&query_pool_info, None) }
            .map_err(|e| anyhow!("create_query_pool: {e:?}"))?;
        // Initial reset for the timestamp pool — required before the first
        // vkGetQueryPoolResults call (VUID-vkGetQueryPoolResults-None-09401).
        unsafe {
            device.reset_query_pool(query_pool, 0, GPU_TIMESTAMP_COUNT * FRAMES_IN_FLIGHT as u32)
        };

        // Capture config fields referenced *after* the `config,` shorthand
        // in the struct literal below moves `config` into Self.
        let cfg_particle_softness = config.particle_softness;
        // Phase-3 Hi-Z depth pyramid for GPU occlusion culling.
        let hiz = Some(hiz::HiZ::new(
            &device,
            &alloc,
            command_pool,
            graphics_queue,
            swapchain_extent,
            scene_opaque_depth.view,
            scene_depth_sampler,
        )?);
        // Phase-1 GPU-driven pipeline: build before the struct literal so
        // `device`/`alloc` (moved into Self below) are still borrowable.
        let hiz_ref = hiz.as_ref().expect("Hi-Z built above");
        let mut hiz_params = hiz_ref.params();
        if !config.occlusion_culling {
            // The cull shader treats `hiz.z < 1` as "no pyramid".
            hiz_params[2] = 0.0;
        }
        let gpu_driven = indirect::GpuDriven::new(
            indirect::GpuTransferCtx {
                device: &device,
                alloc: &alloc,
                command_pool,
                graphics_queue,
            },
            indirect::GpuDrivenConfig {
                render_pass,
                transparent_render_pass,
                chunk_set_layout: descriptor_set_layout,
                msaa_samples,
                gpu_meshing: config.gpu_meshing,
                hiz_view: hiz_ref.sampled_view(),
                hiz_sampler: hiz_ref.sampler(),
                hiz_params,
                draw_indirect_count,
            },
        )?;
        // Async cull command buffers. A second queue from the graphics family
        // avoids cross-family ownership transfers; when the device exposes
        // only one queue, culling stays inline in the main command buffer.
        let compute_command_pool = if compute_queue.is_some() {
            let info = vk::CommandPoolCreateInfo::default()
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
                .queue_family_index(queues.graphics);
            unsafe { device.create_command_pool(&info, None) }
                .map_err(|e| anyhow!("create compute command pool: {e:?}"))?
        } else {
            vk::CommandPool::null()
        };
        let cull_cmds = if compute_command_pool != vk::CommandPool::null() {
            let info = vk::CommandBufferAllocateInfo::default()
                .command_pool(compute_command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(FRAMES_IN_FLIGHT as u32);
            unsafe { device.allocate_command_buffers(&info)? }
        } else {
            Vec::new()
        };
        let mut cull_semaphores = Vec::new();
        let cull_graphics_semaphore = if compute_queue.is_some() {
            for _ in 0..FRAMES_IN_FLIGHT {
                cull_semaphores.push(unsafe {
                    device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                }?);
            }
            unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)? }
        } else {
            vk::Semaphore::null()
        };
        let cull_fence = if compute_queue.is_some() {
            unsafe {
                device.create_fence(
                    &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                    None,
                )?
            }
        } else {
            vk::Fence::null()
        };

        Ok(Self {
            config,
            _entry: entry,
            instance,
            debug_messenger,
            physical_device,
            device,
            graphics_queue,
            present_queue,
            compute_queue,
            compute_command_pool,
            cull_cmds,
            cull_semaphores,
            cull_graphics_semaphore,
            has_graphics_submission: false,
            cull_fence,
            surface,
            surface_instance,
            swapchain_device,
            alloc,
            swapchain,
            swapchain_images,
            swapchain_image_views,
            swapchain_format,
            scene_color_format,
            swapchain_extent,
            window_size,
            depth: Some(depth),
            msaa_color: msaa_color_img,
            msaa_depth: msaa_depth_img,
            msaa_samples,
            offscreen_framebuffers,
            render_pass,
            pipeline_layout,
            pipeline,
            wireframe_pipeline,
            transparent_pipeline,
            wireframe_enabled: false,
            descriptor_pool,
            descriptor_set_layout,
            tile_remap_set_layout,
            command_pool,
            atlas,
            chunk_vert_spirv,
            chunk_frag_spirv,
            tile_material_ubo,
            pending_material_table: MaterialTable::empty(),
            material_table_dirty: true,
            water_surface_ubo,
            pending_water_surface: vec![WATER_SURFACE_GRID_NONE; WATER_SURFACE_GRID_FLOATS],
            pending_water_surface_origin: [0.0, 0.0],
            water_surface_dirty: false,
            last_water_surface_upload_ms: 0.0,
            ui_vert_spirv,
            ui_frag_spirv,
            sky_vert_spirv,
            sky_frag_spirv,
            post_vert_spirv,
            post_frag_spirv,
            entity_vert_spirv,
            entity_frag_spirv,
            fog_ubo,
            ui_pipeline,
            ui_pipeline_layout,
            ui_descriptor_set_layout,
            ui_descriptor_pool,
            ui_descriptor_set,
            font_texture,
            ui_atlas_texture,
            minimap_texture,
            ui_vbo,
            ui_ibo,
            sky_pipeline,
            sky_pipeline_layout,
            sky_descriptor_set_layout,
            sky_descriptor_pool,
            sky_descriptor_set,
            sky_ubo,
            panorama_pipeline,
            panorama_pipeline_layout,
            panorama_descriptor_set_layout,
            panorama_descriptor_pool,
            panorama_descriptor_set,
            panorama,
            panorama_placeholder,
            panorama_vert_spirv,
            panorama_frag_spirv,
            entity_pipeline,
            entity_pipeline_layout,
            entity_vbo,
            entity_ibo,
            entity_held_pipeline,
            particle_pipeline,
            particle_pipeline_layout,
            particle_depth_set_layout,
            particle_depth_descriptor_pool,
            particle_depth_descriptor_sets,
            particle_vert_spirv,
            particle_frag_spirv,
            particle_instance_vbo,
            particle_manager: crate::particle::ParticleManager::new(
                crate::particle::DEFAULT_MAX_PARTICLES,
            ),
            particle_softness: cfg_particle_softness,
            overlay_pipeline,
            overlay_pipeline_layout,
            overlay_vbo,
            overlay_vert_spirv,
            overlay_frag_spirv,
            overlay_data: crate::overlay::OverlayData::default(),
            models: Vec::new(),
            voxel_grid,
            raytrace_ubo,
            raytrace_state: crate::RaytraceLighting::default(),
            block_light_ubo,
            pending_block_light: crate::BlockLightTable::default(),
            block_light_dirty: true,
            emissive_lights_ubo,
            pending_emissive_lights: pipeline::EmissiveLightsUbo::default(),
            emissive_lights_dirty: true,
            pending_light_chunks: Vec::new(),
            light_grid_reset: None,
            light_staging: None,
            light_staging_capacity: 0,
            offscreen_images,
            post_render_pass,
            post_pipeline,
            post_pipeline_layout,
            post_descriptor_set_layout,
            post_descriptor_pool,
            post_descriptor_sets,
            post_sampler,
            depth_sampler,
            post_framebuffers,
            post_params: [1.0, 0.0, 0.0, 0.0],
            proj_params: [0.1, 500.0, 0.0, 0.0],
            view_proj_cache: glam::Mat4::IDENTITY,
            // Slice 2 fields
            scene_opaque_color,
            scene_opaque_sampler,
            scene_depth_sampler,
            transparent_render_pass,
            transparent_framebuffers,
            // Slice 3 (reflections) fields
            scene_opaque_depth,
            reflection_ubo,
            reflection_strength: 0.85,
            ssr_depth_valid,
            depth_resolve_active: msaa_samples != vk::SampleCountFlags::TYPE_1
                && depth_resolve_mode.is_some(),
            frames,
            present_semaphores,
            gpu_driven,
            hiz,
            query_pool,
            timestamp_period,
            timings: GpuTimings::default(),
            chunk_record_cpu_ms: 0.0,
            needs_resize: false,
            frame_counter: 0,
            sky_fog: [0.62, 0.80, 0.96],
            sky_ambient_color: [0.34, 0.44, 0.62],
            sun_color: [1.0, 0.97, 0.92],
            sun_visibility: 1.0,
            night_factor: 0.0,
            game_time: 0.0,
            sky_underwater: false,
            sun_dir: [0.0, 1.0, 0.0],
            loaded_pack_infos: initial_pack_infos,
        })
    }

    pub fn config(&self) -> &RendererConfig {
        &self.config
    }

    /// Returns metadata about currently loaded texture packs.
    pub fn pack_infos(&self) -> &[PackInfo] {
        &self.loaded_pack_infos
    }

    /// Record a window resize and mark the swapchain for recreation on the
    /// next draw. `size` is the window's new physical size in pixels — it
    /// becomes the swapchain extent fallback on platforms whose surface caps
    /// report `current_extent` as `u32::MAX` (Wayland / some X11 drivers).
    pub fn resize(&mut self, size: (u32, u32)) {
        self.window_size = size;
        self.needs_resize = true;
    }

    /// Current swapchain extent (window drawable size in pixels).
    pub fn extent(&self) -> vk::Extent2D {
        self.swapchain_extent
    }

    /// Latest GPU timing results (1-2 frame lag).
    pub fn latest_timings(&self) -> GpuTimings {
        self.timings
    }

    /// CPU time (ms) spent recording the opaque chunk pass last frame.
    pub fn last_water_surface_upload_ms(&self) -> f32 {
        self.last_water_surface_upload_ms
    }

    pub fn chunk_record_cpu_ms(&self) -> f32 {
        self.chunk_record_cpu_ms
    }

    /// Rebuild the texture atlas from `config.textures_dir` and swap it into
    /// the chunk + UI descriptor sets in place. Safe to call repeatedly;
    /// failures leave the existing atlas untouched.
    pub fn reload_atlas(&mut self) -> Result<()> {
        unsafe {
            self.device.device_wait_idle()?;
        }
        let dir: &Path = self
            .config
            .textures_dir
            .as_deref()
            .filter(|d| d.is_dir())
            .unwrap_or_else(|| Path::new(""));
        let (pack_mapping, pack_infos) =
            load_pack_mapping(dir, self.config.texture_packs_dir.as_deref());
        self.loaded_pack_infos = pack_infos;
        let atlas_pixels = build_atlas_with_packs(
            dir,
            pack_mapping.as_ref(),
            self.config.texture_packs_dir.as_deref(),
        );
        let new_atlas = AtlasTexture::new(
            &self.device,
            &self.alloc,
            self.command_pool,
            self.graphics_queue,
            &atlas_pixels,
        )
        .context("reload_atlas: AtlasTexture::new")?;
        // Re-bind chunk descriptor sets (binding 1 = atlas sampler, binding 5 = material table).
        for frame in self.frames.iter() {
            pipeline::update_descriptor_set(
                &self.device,
                frame.descriptor_set,
                pipeline::DescriptorResources {
                    camera_buffer: frame.camera_ubo.buffer,
                    fog_buffer: self.fog_ubo.buffer,
                    atlas_view: new_atlas.view,
                    atlas_sampler: new_atlas.sampler,
                    voxel_view: self.voxel_grid.view(),
                    voxel_sampler: self.voxel_grid.sampler(),
                    raytrace_buffer: self.raytrace_ubo.buffer,
                    material_table_buffer: self.tile_material_ubo.buffer,
                    material_table_size: MaterialTable::SIZE_BYTES as vk::DeviceSize,
                    scene_opaque_view: self.scene_opaque_color.view,
                    scene_opaque_sampler: self.scene_opaque_sampler,
                    scene_depth_view: self.scene_opaque_depth.view,
                    scene_depth_sampler: self.scene_depth_sampler,
                    reflection_buffer: self.reflection_ubo.buffer,
                    block_light_buffer: self.block_light_ubo.buffer,
                    block_light_size: crate::BlockLightTable::SIZE_BYTES as vk::DeviceSize,
                    emissive_lights_buffer: self.emissive_lights_ubo.buffer,
                    emissive_lights_size: std::mem::size_of::<pipeline::EmissiveLightsUbo>()
                        as vk::DeviceSize,
                    water_surface_buffer: self.water_surface_ubo.buffer,
                    water_surface_size: WATER_SURFACE_GRID_BYTES,
                },
            );
        }
        // UI descriptor set (binding 0 = block atlas, binding 1 = font atlas,
        // binding 2 = minimap, binding 3 = ui atlas).
        pipeline::update_ui_descriptor_set(
            &self.device,
            self.ui_descriptor_set,
            pipeline::UiTextures {
                block: (new_atlas.view, new_atlas.sampler),
                font: (self.font_texture.view, self.font_texture.sampler),
                minimap: (self.minimap_texture.view, self.minimap_texture.sampler),
                ui: (self.ui_atlas_texture.view, self.ui_atlas_texture.sampler),
            },
        );
        self.atlas.destroy_in_place(&self.device, &self.alloc);
        self.atlas = new_atlas;
        log::info!("atlas hot-reloaded");
        Ok(())
    }

    /// Hot-swap a subset of `RendererConfig` at runtime. Fields that would
    /// require a full re-init (vsync, validation, swapchain dimensions) are
    /// logged but not changed - those need a restart.
    pub fn reload_config(&mut self, new_config: &RendererConfig) -> Result<()> {
        unsafe {
            self.device.device_wait_idle()?;
        }
        let textures_changed = new_config.textures_dir != self.config.textures_dir;
        let packs_changed = new_config.texture_packs_dir != self.config.texture_packs_dir;
        let fog_changed = new_config.fog_color != self.config.fog_color
            || (new_config.fog_distance - self.config.fog_distance).abs() > f32::EPSILON;

        self.config.fog_color = new_config.fog_color;
        self.config.fog_distance = new_config.fog_distance;
        self.config.textures_dir = new_config.textures_dir.clone();
        self.config.texture_packs_dir = new_config.texture_packs_dir.clone();
        self.config.shader_dir = new_config.shader_dir.clone();
        self.config.clear_color = new_config.clear_color;
        self.config.validation = new_config.validation;
        self.config.vsync = new_config.vsync;

        if textures_changed || packs_changed {
            self.reload_atlas()?;
        } else if fog_changed {
            log::info!(
                "renderer fog config hot-reloaded: {:?} distance={}",
                self.config.fog_color,
                self.config.fog_distance
            );
        }
        if fog_changed || textures_changed {
            log::info!("renderer config hot-reloaded");
        }
        Ok(())
    }

    /// Update the fog draw distance without doing a full config reload.
    pub fn set_fog_distance(&mut self, distance: f32) {
        self.config.fog_distance = distance.max(1.0);
    }

    /// Update the world-space full-detail -> coarse LOD cutoff.
    pub fn set_lod0_distance(&mut self, distance: f32) {
        self.gpu_driven.set_lod0_distance(distance);
    }

    /// Recompile a single shader source file via `glslangValidator` and
    /// destroy + recreate the affected Vulkan pipeline(s) in place. Maps
    /// `name` to its pipeline family:
    ///   * `chunk.{vert,frag}` -> all 3 chunk pipelines (FILL, LINE, transparent)
    ///   * `ui.{vert,frag}` -> ui pipeline
    ///   * `sky.{vert,frag}` -> sky pipeline
    ///   * `post.{vert,frag}` -> post pipeline
    ///
    /// Callers must invoke this on the renderer's own thread (i.e. from the
    /// engine's frame loop, NOT from the file-watcher thread).
    pub fn reload_shader(&mut self, name: &str) -> Result<()> {
        let dir = self
            .config
            .shader_dir
            .as_ref()
            .ok_or_else(|| anyhow!("reload_shader: no shader_dir configured"))?;
        let src = dir.join(name);
        let bytes = crate::hot_reload::compile_shader(&src)
            .with_context(|| format!("reload_shader({name})"))?;
        unsafe {
            self.device.device_wait_idle()?;
        }
        match name {
            "chunk.vert" => {
                self.chunk_vert_spirv = bytes;
                self.recreate_chunk_pipelines()
            }
            "chunk.frag" => {
                self.chunk_frag_spirv = bytes;
                self.recreate_chunk_pipelines()
            }
            "ui.vert" => {
                self.ui_vert_spirv = bytes;
                self.recreate_ui_pipeline()
            }
            "ui.frag" => {
                self.ui_frag_spirv = bytes;
                self.recreate_ui_pipeline()
            }
            "sky.vert" => {
                self.sky_vert_spirv = bytes;
                self.recreate_sky_pipeline()
            }
            "sky.frag" => {
                self.sky_frag_spirv = bytes;
                self.recreate_sky_pipeline()
            }
            "entity.vert" => {
                self.entity_vert_spirv = bytes;
                self.recreate_entity_pipeline()
            }
            "entity.frag" => {
                self.entity_frag_spirv = bytes;
                self.recreate_entity_pipeline()
            }
            "panorama.vert" => {
                self.panorama_vert_spirv = bytes;
                self.recreate_panorama_pipeline()
            }
            "panorama.frag" => {
                self.panorama_frag_spirv = bytes;
                self.recreate_panorama_pipeline()
            }
            "particle.vert" => {
                self.particle_vert_spirv = bytes;
                self.recreate_particle_pipeline()
            }
            "particle.frag" => {
                self.particle_frag_spirv = bytes;
                self.recreate_particle_pipeline()
            }
            "overlay.vert" => {
                self.overlay_vert_spirv = bytes;
                self.recreate_overlay_pipeline()
            }
            "overlay.frag" => {
                self.overlay_frag_spirv = bytes;
                self.recreate_overlay_pipeline()
            }
            "post.vert" => {
                self.post_vert_spirv = bytes;
                self.recreate_post_pipeline()
            }
            "post.frag" => {
                self.post_frag_spirv = bytes;
                self.recreate_post_pipeline()
            }
            _ => Err(anyhow!("reload_shader: unknown shader family for {name}")),
        }
        .map(|_| {
            log::info!("reload_shader({name}) ok: pipeline(s) recreated; expect 1 frame stutter");
        })
    }

    fn recreate_chunk_pipelines(&mut self) -> Result<()> {
        unsafe {
            self.device.destroy_pipeline(self.pipeline, None);
            self.device.destroy_pipeline(self.wireframe_pipeline, None);
            self.device
                .destroy_pipeline(self.transparent_pipeline, None);
        }
        self.pipeline = vk::Pipeline::null();
        self.wireframe_pipeline = vk::Pipeline::null();
        self.transparent_pipeline = vk::Pipeline::null();
        self.pipeline = pipeline::create_graphics_pipeline(
            &self.device,
            self.render_pass,
            self.pipeline_layout,
            pipeline::GraphicsPipelineConfig {
                polygon_mode: vk::PolygonMode::FILL,
                cull_mode: vk::CullModeFlags::BACK,
                vs_spirv: &self.chunk_vert_spirv,
                fs_spirv: &self.chunk_frag_spirv,
                msaa_samples: self.msaa_samples,
                depth_write: true,
                vertex_layout: pipeline::VertexLayout::PackedChunk,
            },
        )?;
        self.wireframe_pipeline = pipeline::create_graphics_pipeline(
            &self.device,
            self.render_pass,
            self.pipeline_layout,
            pipeline::GraphicsPipelineConfig {
                polygon_mode: vk::PolygonMode::LINE,
                cull_mode: vk::CullModeFlags::BACK,
                vs_spirv: &self.chunk_vert_spirv,
                fs_spirv: &self.chunk_frag_spirv,
                msaa_samples: self.msaa_samples,
                depth_write: true,
                vertex_layout: pipeline::VertexLayout::PackedChunk,
            },
        )?;
        self.transparent_pipeline = pipeline::create_graphics_pipeline(
            &self.device,
            self.transparent_render_pass,
            self.pipeline_layout,
            pipeline::GraphicsPipelineConfig {
                polygon_mode: vk::PolygonMode::FILL,
                cull_mode: vk::CullModeFlags::NONE,
                vs_spirv: &self.chunk_vert_spirv,
                fs_spirv: &self.chunk_frag_spirv,
                msaa_samples: vk::SampleCountFlags::TYPE_1,
                depth_write: false,
                vertex_layout: pipeline::VertexLayout::PackedChunk,
            },
        )?;
        Ok(())
    }

    fn recreate_ui_pipeline(&mut self) -> Result<()> {
        unsafe {
            self.device.destroy_pipeline(self.ui_pipeline, None);
        }
        self.ui_pipeline = vk::Pipeline::null();
        self.ui_pipeline = pipeline::create_ui_pipeline(
            &self.device,
            self.transparent_render_pass,
            self.ui_pipeline_layout,
            &self.ui_vert_spirv,
            &self.ui_frag_spirv,
            vk::SampleCountFlags::TYPE_1,
        )?;
        Ok(())
    }

    /// Rebuild the entity pipeline from the stored SPIR-V (hot reload).
    fn recreate_entity_pipeline(&mut self) -> Result<()> {
        unsafe {
            self.device.destroy_pipeline(self.entity_pipeline, None);
        }
        self.entity_pipeline = vk::Pipeline::null();
        self.entity_pipeline = crate::entity::create_entity_pipeline(
            &self.device,
            self.render_pass,
            self.entity_pipeline_layout,
            &self.entity_vert_spirv,
            &self.entity_frag_spirv,
            self.msaa_samples,
        )?;
        Ok(())
    }

    /// Rebuild the panorama pipeline from the stored SPIR-V (hot reload).
    fn recreate_panorama_pipeline(&mut self) -> Result<()> {
        unsafe {
            self.device.destroy_pipeline(self.panorama_pipeline, None);
        }
        self.panorama_pipeline = vk::Pipeline::null();
        self.panorama_pipeline = pipeline::create_panorama_pipeline(
            &self.device,
            self.render_pass,
            self.panorama_pipeline_layout,
            &self.panorama_vert_spirv,
            &self.panorama_frag_spirv,
            self.msaa_samples,
        )?;
        Ok(())
    }

    /// Rebuild the particle pipeline from the stored SPIR-V (hot reload).
    fn recreate_particle_pipeline(&mut self) -> Result<()> {
        unsafe {
            self.device.destroy_pipeline(self.particle_pipeline, None);
        }
        self.particle_pipeline = vk::Pipeline::null();
        self.particle_pipeline = pipeline::create_particle_pipeline(
            &self.device,
            self.render_pass,
            self.particle_pipeline_layout,
            &self.particle_vert_spirv,
            &self.particle_frag_spirv,
            self.msaa_samples,
        )?;
        Ok(())
    }

    /// Rebuild the overlay (wireframe lines) pipeline from the stored SPIR-V.
    fn recreate_overlay_pipeline(&mut self) -> Result<()> {
        unsafe {
            self.device.destroy_pipeline(self.overlay_pipeline, None);
        }
        self.overlay_pipeline = vk::Pipeline::null();
        self.overlay_pipeline = crate::overlay::create_overlay_pipeline(
            &self.device,
            self.render_pass,
            self.overlay_pipeline_layout,
            &self.overlay_vert_spirv,
            &self.overlay_frag_spirv,
            self.msaa_samples,
        )?;
        Ok(())
    }

    fn recreate_sky_pipeline(&mut self) -> Result<()> {
        unsafe {
            self.device.destroy_pipeline(self.sky_pipeline, None);
        }
        self.sky_pipeline = vk::Pipeline::null();
        self.sky_pipeline = pipeline::create_sky_pipeline(
            &self.device,
            self.render_pass,
            self.sky_pipeline_layout,
            &self.sky_vert_spirv,
            &self.sky_frag_spirv,
            self.msaa_samples,
        )?;
        Ok(())
    }

    fn recreate_post_pipeline(&mut self) -> Result<()> {
        unsafe {
            self.device.destroy_pipeline(self.post_pipeline, None);
        }
        self.post_pipeline = vk::Pipeline::null();
        self.post_pipeline = pipeline::create_post_pipeline(
            &self.device,
            self.post_render_pass,
            self.post_pipeline_layout,
            &self.post_vert_spirv,
            &self.post_frag_spirv,
        )?;
        Ok(())
    }

    /// Set the ray-traced lighting state for this frame. Called by the
    /// engine's astronomical day/night model.
    ///
    /// Every term is physical and dynamic: sun/moon direction and radiance,
    /// angular size (which sets shadow penumbra width), moon phase, sky
    /// radiance and fog. Nothing is baked into chunk meshes.
    pub fn set_raytrace_lighting(&mut self, l: crate::RaytraceLighting) {
        self.raytrace_state = l;
        // The sky disc visibility follows the sun elevation; the direct
        // radiance already falls to zero at night, this only fades the disc
        // and the analytic sky term.
        let sun_vis = smoothstep(-0.08, 0.06, l.sun_dir[1]);
        self.sun_dir = l.sun_dir;
        self.sun_color = l.sun_color;
        self.sun_visibility = sun_vis;
        // Hemisphere irradiance is roughly pi times the average sky radiance;
        // 1.6 approximates that for the horizon-to-zenith gradient.
        self.sky_ambient_color = [
            l.sky_horizon[0] * 1.6,
            l.sky_horizon[1] * 1.6,
            l.sky_horizon[2] * 1.6,
        ];
        self.sky_fog = l.fog_color;
        self.night_factor = l.night.clamp(0.0, 1.0);
        self.game_time = l.time;
        self.sky_underwater = l.underwater;
        self.reflection_strength = l.reflection_strength.clamp(0.0, 1.0);
        if l.underwater {
            // Match the shader's shallow-water in-scatter so the first frame
            // before chunks cover the screen already reads as water.
            self.config.clear_color = [
                UNDERWATER_CLEAR[0],
                UNDERWATER_CLEAR[1],
                UNDERWATER_CLEAR[2],
                1.0,
            ];
        } else {
            self.config.clear_color = [l.fog_color[0], l.fog_color[1], l.fog_color[2], 1.0];
        }
    }

    /// Push the per-block ray-tracing table (descriptor binding 9): opacity
    /// kind, emission level/colour and roughness indexed by block ID.
    pub fn set_block_light_table(&mut self, table: crate::BlockLightTable) {
        if !self.block_light_dirty
            && bytemuck::bytes_of(&self.pending_block_light) == bytemuck::bytes_of(&table)
        {
            return;
        }
        self.pending_block_light = table;
        self.block_light_dirty = true;
    }

    /// Replace the dynamic emissive-light list (torches, lava, glowstone)
    /// consumed by the chunk shader's direct point-light loop.
    pub fn set_emissive_lights(&mut self, lights: &[crate::EmissiveLight]) {
        let count = lights.len().min(crate::MAX_EMISSIVE_LIGHTS);
        for (i, light) in lights.iter().take(count).enumerate() {
            self.pending_emissive_lights.positions_ranges[i] = [
                light.position[0],
                light.position[1],
                light.position[2],
                light.range,
            ];
            self.pending_emissive_lights.colors_intensities[i] = [
                light.color[0],
                light.color[1],
                light.color[2],
                light.intensity,
            ];
        }
        for i in count..crate::MAX_EMISSIVE_LIGHTS {
            self.pending_emissive_lights.positions_ranges[i] = [0.0; 4];
            self.pending_emissive_lights.colors_intensities[i] = [0.0; 4];
        }
        self.pending_emissive_lights.meta = [count as f32, 0.0, 0.0, 0.0];
        self.emissive_lights_dirty = true;
    }

    /// Queue one 16³ chunk of block IDs for the ray-tracing voxel grid. The
    /// copy is uploaded on the next `flush_light_grid` (which `draw_frame`
    /// calls automatically). `voxels` must hold at least 4096 entries.
    pub fn queue_light_chunk(&mut self, world_origin: glam::IVec3, voxels: &[u8]) {
        if voxels.len() < raytrace::CHUNK_BYTES {
            return;
        }
        self.pending_light_chunks
            .push((world_origin, voxels[..raytrace::CHUNK_BYTES].to_vec()));
    }

    /// Queue a chunk for removal: fill its grid region with air.
    pub fn clear_light_chunk(&mut self, world_origin: glam::IVec3) {
        self.pending_light_chunks
            .push((world_origin, vec![0u8; raytrace::CHUNK_BYTES]));
    }

    /// Re-centre the voxel grid. The grid is cleared and must be repopulated
    /// by the caller with `queue_light_chunk` for every loaded chunk.
    pub fn reset_light_grid(&mut self, origin: glam::IVec3) {
        self.light_grid_reset = Some(origin);
        self.pending_light_chunks.clear();
    }

    /// World-space origin of the ray-tracing voxel grid.
    pub fn light_grid_origin(&self) -> glam::IVec3 {
        self.light_grid_reset.unwrap_or_else(|| self.voxel_grid.origin())
    }

    /// Grid extent in blocks (x, y, z).
    pub fn light_grid_extent(&self) -> [u32; 3] {
        raytrace::EXTENT
    }

    /// Upload queued chunk voxel data into the grid. Batched into one
    /// transfer-only submission; cheap when nothing is pending.
    pub fn flush_light_grid(&mut self) -> Result<()> {
        let reset = self.light_grid_reset.take();
        if reset.is_none() && self.pending_light_chunks.is_empty() {
            return Ok(());
        }
        if let Some(origin) = reset {
            self.voxel_grid.set_origin(origin);
        }
        let pending = std::mem::take(&mut self.pending_light_chunks);
        let batch = pending.len().min(128);
        if batch > 0 {
            let needed = (batch * raytrace::CHUNK_BYTES) as vk::DeviceSize;
            if self.light_staging_capacity < needed {
                let new_cap = needed.next_power_of_two().max(64 * 1024);
                if let Some(mut old) = self.light_staging.take() {
                    old.destroy_in_place(&self.device, &self.alloc);
                }
                self.light_staging = Some(GpuBuffer::host_visible(
                    &self.device,
                    &self.alloc,
                    new_cap,
                    vk::BufferUsageFlags::TRANSFER_SRC,
                    "light_grid_staging",
                )?);
                self.light_staging_capacity = new_cap;
            }
            let staging = self
                .light_staging
                .as_mut()
                .expect("light staging allocated above");
            {
                let slice = staging.mapped_slice_mut()?;
                for (i, (_, data)) in pending[..batch].iter().enumerate() {
                    let off = i * raytrace::CHUNK_BYTES;
                    slice[off..off + raytrace::CHUNK_BYTES].copy_from_slice(data);
                }
            }
            staging.flush_whole(&self.device)?;
        }

        let cmd = begin_one_time(&self.device, self.command_pool)?;
        raytrace::VoxelGrid::begin_writes(&self.device, cmd);
        if reset.is_some() {
            self.voxel_grid.record_clear(&self.device, cmd);
        }
        if let Some(staging) = self.light_staging.as_ref() {
            for (i, (origin, _)) in pending[..batch].iter().enumerate() {
                self.voxel_grid.record_upload(
                    &self.device,
                    cmd,
                    staging.buffer,
                    (i * raytrace::CHUNK_BYTES) as u64,
                    *origin,
                );
            }
        }
        raytrace::VoxelGrid::end_writes(&self.device, cmd);
        end_and_submit(&self.device, self.command_pool, self.graphics_queue, cmd)?;

        if batch < pending.len() {
            self.pending_light_chunks.extend(pending[batch..].iter().cloned());
        }
        Ok(())
    }

    /// Set post-processing parameters (exposure, vignette strength, time, underwater).
    pub fn set_post_params(&mut self, exposure: f32, vignette: f32, time: f32, underwater: bool) {
        self.post_params = [exposure, vignette, time, if underwater { 1.0 } else { 0.0 }];
    }

    /// Push the tile material lookup table (descriptor binding 5) for the
    /// next frame. The engine typically builds this once per frame from the
    /// block registry + the water-level/strength scalars from the active
    /// [`EngineConfig`]. Cheap ownership copy (≈4 KB) so no aliasing
    /// concerns. The actual GPU upload happens in `flush_pending_ubos` so
    /// callers can drop their reference to the table immediately.
    pub fn set_tile_material_table(&mut self, table: MaterialTable) {
        // In the steady state the engine rebuilds an identical table every
        // frame. Compare before marking dirty so we skip the mapped-memory
        // write + flush (and the `vmaFlushAllocation` behind it) entirely.
        if !self.material_table_dirty
            && bytemuck::bytes_of(&self.pending_material_table) == bytemuck::bytes_of(&table)
        {
            return;
        }
        self.pending_material_table = table;
        self.material_table_dirty = true;
    }

    /// Push a local water-body grid (chunk binding 11) for the next frame.
    /// `bodies` is row-major with [`WATER_SURFACE_GRID_SIZE`]² cells, each
    /// holding [`WATER_SURFACE_GRID_LAYERS`] eight-float body records
    /// (surface, bed, kind, amplitude, angle, rapids, pad, pad). Positive
    /// surfaces are real water; negative surfaces are dry shore cells used
    /// only for wet edges; [`WATER_SURFACE_GRID_NONE`] means no body.
    /// The actual upload happens in `flush_pending_ubos`.
    pub fn set_water_surface_grid(&mut self, origin: [f32; 2], bodies: &[f32]) {
        if bodies.len() != WATER_SURFACE_GRID_FLOATS {
            log::warn!(
                "set_water_surface_grid: expected {} floats, got {}",
                WATER_SURFACE_GRID_FLOATS,
                bodies.len()
            );
            return;
        }
        if !self.water_surface_dirty
            && self.pending_water_surface_origin == origin
            && self.pending_water_surface.as_slice() == bodies
        {
            return;
        }
        self.pending_water_surface.clear();
        self.pending_water_surface.extend_from_slice(bodies);
        self.pending_water_surface_origin = origin;
        self.water_surface_dirty = true;
    }

    /// Set projection parameters for SSAO depth linearization.
    pub fn set_proj_params(&mut self, near: f32, far: f32, screen_w: f32, screen_h: f32) {
        self.proj_params = [near, far, screen_w, screen_h];
    }

    /// Set the master reflection strength in [0, 1] (chunk shader binding 8,
    /// `sun_dir_str.w`). 0 disables every reflection path (water, glass,
    /// opaque REFLECTIVE tiles). Written into the reflection UBO by the next
    /// `flush_pending_ubos`.
    pub fn set_reflection_strength(&mut self, strength: f32) {
        self.reflection_strength = strength.clamp(0.0, 1.0);
    }

    /// Flush pending sky/fog/sun UBO data to the GPU.
    /// Must be called after the frame fence wait to avoid data races.
    fn flush_pending_ubos(&mut self) {
        // Tile material table: copy the engine-pushed scratch to the UBO if
        // anything was pushed this frame. We only write when dirty so the
        // per-frame perf cost is zero in the steady state.
        if self.material_table_dirty {
            if let Ok(slice) = self.tile_material_ubo.mapped_slice_mut() {
                let bytes: &[u8] = bytemuck::bytes_of(&self.pending_material_table);
                slice[..bytes.len()].copy_from_slice(bytes);
                if let Err(e) = self.tile_material_ubo.flush_whole(&self.device) {
                    log::warn!("tile_material_ubo flush failed: {e}");
                }
            }
            self.material_table_dirty = false;
        }

        // Local water-surface height grid (chunk binding 11). The engine only
        // pushes a new grid when the camera moves far enough or world water
        // changes, so this is a no-op in the steady state.
        self.last_water_surface_upload_ms = 0.0;
        if self.water_surface_dirty {
            let upload_start = std::time::Instant::now();
            if let Ok(slice) = self.water_surface_ubo.mapped_slice_mut() {
                let header = [
                    self.pending_water_surface_origin[0],
                    self.pending_water_surface_origin[1],
                    WATER_SURFACE_GRID_SIZE as f32,
                    1.0,
                ];
                slice[..16].copy_from_slice(bytemuck::bytes_of(&header));
                let bodies = bytemuck::cast_slice(&self.pending_water_surface);
                let offset = WATER_SURFACE_GRID_HEADER as usize;
                slice[offset..offset + bodies.len()].copy_from_slice(bodies);
                if let Err(e) = self.water_surface_ubo.flush_whole(&self.device) {
                    log::warn!("water_surface_ubo flush failed: {e}");
                }
            }
            self.last_water_surface_upload_ms = upload_start.elapsed().as_secs_f32() * 1000.0;
            self.water_surface_dirty = false;
        }

        // Fog UBO. Underwater keeps a teal fog/ambient so submerged shots
        // read as shallow water rather than murky daylight.
        let (fog_color, ambient_color) = if self.sky_underwater {
            (UNDERWATER_CLEAR, UNDERWATER_CLEAR)
        } else {
            (self.sky_fog, self.sky_ambient_color)
        };
        let fog_data = FogUbo {
            color_and_density: [fog_color[0], fog_color[1], fog_color[2], 1.0],
            sun_color: [
                self.sun_color[0],
                self.sun_color[1],
                self.sun_color[2],
                self.sun_visibility,
            ],
            sky_ambient: [
                ambient_color[0],
                ambient_color[1],
                ambient_color[2],
                self.night_factor,
            ],
            sun_dir_pad: [self.sun_dir[0], self.sun_dir[1], self.sun_dir[2], 1.0],
        };
        if let Ok(slice) = self.fog_ubo.mapped_slice_mut() {
            let bytes: &[u8] = bytemuck::bytes_of(&fog_data);
            slice[..bytes.len()].copy_from_slice(bytes);
            if let Err(e) = self.fog_ubo.flush_whole(&self.device) {
                log::warn!("fog_ubo flush failed: {e}");
            }
        }

        // Sky UBO: astronomical sun + moon, sky radiance and fog.
        let rt = self.raytrace_state;
        // Underwater the air sky would leak stars and a blue palette through
        // shoreline gaps. Draw a muted teal gradient instead, with the star
        // field and sun disc suppressed; the water surface's Snell window
        // still supplies the real sky for rays that leave through the top.
        let (zh, ho) = if self.sky_underwater {
            ([0.07f32, 0.20, 0.18], [0.115, 0.31, 0.265])
        } else {
            (rt.sky_zenith, rt.sky_horizon)
        };
        let sky_night = if self.sky_underwater { 0.0 } else { self.night_factor };
        let sky_sun_vis = if self.sky_underwater { 0.0 } else { self.sun_visibility };
        let data = SkyUbo {
            sun_dir_vis: [rt.sun_dir[0], rt.sun_dir[1], rt.sun_dir[2], sky_sun_vis],
            sun_color: [
                rt.sun_color[0],
                rt.sun_color[1],
                rt.sun_color[2],
                rt.sun_angular_radius,
            ],
            moon_dir_phase: [rt.moon_dir[0], rt.moon_dir[1], rt.moon_dir[2], rt.moon_phase],
            moon_color: [
                rt.moon_color[0],
                rt.moon_color[1],
                rt.moon_color[2],
                rt.moon_angular_radius,
            ],
            sky_ambient: [zh[0], zh[1], zh[2], sky_night],
            fog_time: [ho[0], ho[1], ho[2], self.game_time],
            underwater_pad: [
                if self.sky_underwater { 1.0 } else { 0.0 },
                0.0,
                0.0,
                0.0,
            ],
        };
        if let Ok(slice) = self.sky_ubo.mapped_slice_mut() {
            let bytes: &[u8] = bytemuck::bytes_of(&data);
            slice[..bytes.len()].copy_from_slice(bytes);
            if let Err(e) = self.sky_ubo.flush_whole(&self.device) {
                log::warn!("sky_ubo flush failed: {e}");
            }
        }

        // Reflection/environment UBO (chunk binding 8). Mirrors the sky UBO
        // colours so the chunk shader can evaluate the same analytic sky for
        // reflected rays; near/far come from `proj_params` (set via
        // `set_proj_params` each frame by the engine).
        let refl_data = pipeline::ReflectionUbo {
            sky_horizon: [
                self.sky_fog[0],
                self.sky_fog[1],
                self.sky_fog[2],
                1.0,
            ],
            sky_zenith: [
                self.sky_ambient_color[0] * 1.15,
                self.sky_ambient_color[1] * 1.15,
                self.sky_ambient_color[2] * 1.15,
                1.0,
            ],
            sun_dir_str: [
                self.sun_dir[0],
                self.sun_dir[1],
                self.sun_dir[2],
                self.reflection_strength,
            ],
            proj_misc: [
                self.proj_params[0],
                self.proj_params[1],
                if self.sky_underwater { 1.0 } else { 0.0 },
                if self.ssr_depth_valid { 1.0 } else { 0.0 },
            ],
            view_proj: self.view_proj_cache.to_cols_array_2d(),
        };
        if let Ok(slice) = self.reflection_ubo.mapped_slice_mut() {
            let bytes: &[u8] = bytemuck::bytes_of(&refl_data);
            slice[..bytes.len()].copy_from_slice(bytes);
            if let Err(e) = self.reflection_ubo.flush_whole(&self.device) {
                log::warn!("reflection_ubo flush failed: {e}");
            }
        }

        // Ray-tracing UBO (chunk binding 4): the full per-frame lighting
        // state, plus the voxel-grid placement the shader ray marches.
        let rt = self.raytrace_state;
        let origin = self.voxel_grid.origin();
        let extent = raytrace::EXTENT;
        let rt_data = RaytraceUbo {
            sun_dir_vis: [rt.sun_dir[0], rt.sun_dir[1], rt.sun_dir[2], self.sun_visibility],
            sun_color_radius: [
                rt.sun_color[0],
                rt.sun_color[1],
                rt.sun_color[2],
                rt.sun_angular_radius,
            ],
            moon_dir_phase: [rt.moon_dir[0], rt.moon_dir[1], rt.moon_dir[2], rt.moon_phase],
            moon_color_radius: [
                rt.moon_color[0],
                rt.moon_color[1],
                rt.moon_color[2],
                rt.moon_angular_radius,
            ],
            sky_zenith: [rt.sky_zenith[0], rt.sky_zenith[1], rt.sky_zenith[2], rt.night],
            sky_horizon: [rt.sky_horizon[0], rt.sky_horizon[1], rt.sky_horizon[2], rt.time],
            fog_density: [
                rt.fog_color[0],
                rt.fog_color[1],
                rt.fog_color[2],
                rt.fog_density,
            ],
            grid_origin: [origin.x as f32, origin.y as f32, origin.z as f32, 0.0],
            grid_extent: [
                extent[0] as f32,
                extent[1] as f32,
                extent[2] as f32,
                rt.quality.clamp(0.0, 1.0),
            ],
            params: [
                rt.reflection_strength.clamp(0.0, 1.0),
                rt.shadow_softness.max(0.0),
                0.35 + 0.65 * rt.quality.clamp(0.0, 1.0),
                rt.time,
            ],
        };
        if let Ok(slice) = self.raytrace_ubo.mapped_slice_mut() {
            let bytes: &[u8] = bytemuck::bytes_of(&rt_data);
            slice[..bytes.len()].copy_from_slice(bytes);
            if let Err(e) = self.raytrace_ubo.flush_whole(&self.device) {
                log::warn!("raytrace_ubo flush failed: {e}");
            }
        }

        // Per-block ray-tracing table.
        if self.block_light_dirty {
            if let Ok(slice) = self.block_light_ubo.mapped_slice_mut() {
                let bytes: &[u8] = bytemuck::bytes_of(&self.pending_block_light);
                slice[..bytes.len()].copy_from_slice(bytes);
                if let Err(e) = self.block_light_ubo.flush_whole(&self.device) {
                    log::warn!("block_light_ubo flush failed: {e}");
                }
            }
            self.block_light_dirty = false;
        }

        if self.emissive_lights_dirty {
            if let Ok(slice) = self.emissive_lights_ubo.mapped_slice_mut() {
                let bytes: &[u8] = bytemuck::bytes_of(&self.pending_emissive_lights);
                let len = bytes.len().min(slice.len());
                slice[..len].copy_from_slice(&bytes[..len]);
                if let Err(e) = self.emissive_lights_ubo.flush_whole(&self.device) {
                    log::warn!("emissive_lights_ubo flush failed: {e}");
                }
            }
            self.emissive_lights_dirty = false;
        }

    }

    /// Upload (or replace) a batch of chunk meshes. Done via a single one-time
    /// staging command buffer for efficiency.
    /// Upload new RGBA pixel data to the minimap GPU texture.
    /// `data.len()` must equal `width * height * 4` (currently 256×256 = 262144 bytes).
    pub fn upload_minimap_texture(&mut self, data: &[u8]) {
        if let Err(e) =
            self.minimap_texture
                .upload(data, &self.device, self.command_pool, self.graphics_queue)
        {
            log::warn!("upload_minimap_texture: {e}");
        }
    }

    /// Counters from the most recent completed GPU cull dispatch.
    pub fn cull_stats(&self) -> CullStats {
        self.gpu_driven.cull_stats()
    }

    pub fn upload_chunks(&mut self, uploads: Vec<ChunkUpload>) {
        if uploads.is_empty() {
            return;
        }
        self.gpu_driven.upload(
            &self.device,
            &self.alloc,
            self.command_pool,
            self.graphics_queue,
            uploads,
        );
    }

    /// Drain any stream uploads left over from the previous frame under a
    /// fixed transfer budget. Prevents a chunk burst from turning into one
    /// multi-millisecond copy submission on the render thread.
    pub fn pump_chunk_uploads(&mut self) {
        self.gpu_driven.pump_uploads(
            &self.device,
            &self.alloc,
            self.command_pool,
            self.graphics_queue,
            8 * 1024 * 1024,
        );
    }

    /// Remove a chunk's GPU buffers (called when the streamer unloads it).
    pub fn remove_chunk(&mut self, pos: ChunkPos) {
        self.gpu_driven.remove(pos);
    }

    /// Number of chunks currently on the GPU.
    pub fn chunk_count(&self) -> usize {
        self.gpu_driven.chunk_count()
    }

    /// Forget every uploaded chunk. Called when switching to a freshly
    /// generated world so no meshes from the previous seed survive.
    pub fn clear_chunks(&mut self) {
        self.gpu_driven.clear(&self.device, self.command_pool);
    }

    /// Update the block properties table for the Phase-2 GPU compute mesher.
    /// Call after the block registry is loaded or changes. No-op if GPU
    /// meshing is disabled.
    pub fn set_block_properties(&mut self, props: &[crate::BlockPropertiesGpu]) {
        {
            let gpu = &mut self.gpu_driven;
            gpu.set_block_properties(&self.device, &self.alloc, props);
        }
    }

    /// Queue a chunk for GPU compute meshing (Phase 2) at a given LOD
    /// (0 = full 16³, 1 = 2x downsample). Non-blocking: the compute + copy-out
    /// run later via [`Self::drain_gpu_meshes`]. No-op if GPU meshing is off.
    pub fn enqueue_chunk_gpu_mesh(
        &mut self,
        pos: voxel_core::ChunkPos,
        pass: MeshPass,
        voxels: Box<[u16]>,
        lod: u32,
    ) {
        {
            let gpu = &mut self.gpu_driven;
            gpu.enqueue_gpu_mesh(pos, pass, voxels, lod);
        }
    }

    /// Drive the deferred GPU-mesh pipeline one step (call once per frame).
    /// Never blocks on the GPU: polls the in-flight fence and advances queued
    /// meshes through compute -> copy-out -> slot as they complete.
    pub fn drain_gpu_meshes(&mut self) {
        {
            let gpu = &mut self.gpu_driven;
            gpu.drain_gpu_meshes(indirect::GpuTransferCtx {
                device: &self.device,
                alloc: &self.alloc,
                command_pool: self.command_pool,
                graphics_queue: self.graphics_queue,
            });
        }
    }

    /// Load a glTF model from disk and register it in the model registry.
    /// Returns the model_id (index) for use with `ModelRef` components.
    pub fn load_model(&mut self, path: &std::path::Path) -> Result<u32> {
        let model = crate::model::load_model(
            &self.device,
            &self.alloc,
            self.command_pool,
            self.graphics_queue,
            path,
        )?;
        let id = self.models.len() as u32;
        self.models.push(model);
        log::info!("loaded model '{}' (id={})", path.display(), id);
        Ok(id)
    }

    /// Set overlay data for the current frame (brush wireframe, etc).
    pub fn set_overlay(&mut self, data: crate::overlay::OverlayData) {
        self.overlay_data = data;
    }

    /// Record the overlay pass: draw wireframe lines.
    fn record_overlay_pass(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        view_proj: glam::Mat4,
    ) {
        if self.overlay_data.lines.is_empty() {
            return;
        }
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.overlay_pipeline);
            let vbo = [self.overlay_vbo.buffer];
            device.cmd_bind_vertex_buffers(cmd, 0, &vbo, &[0]);
            let push = crate::overlay::OverlayPushConstants {
                view_proj: view_proj.to_cols_array_2d(),
            };
            device.cmd_push_constants(
                cmd,
                self.overlay_pipeline_layout,
                vk::ShaderStageFlags::VERTEX,
                0,
                bytemuck::bytes_of(&push),
            );
            let vertex_count = (self.overlay_data.lines.len() * 2) as u32;
            device.cmd_draw(cmd, vertex_count, 1, 0, 0);
        }
    }
    /// Get a reference to a loaded model by id.
    pub fn get_model(&self, id: u32) -> Option<&crate::model::Model> {
        self.models.get(id as usize)
    }

    /// Returns (total_allocated_bytes, total_reserved_bytes) from the
    /// GPU memory allocator.
    pub fn allocator_stats(&self) -> (u64, u64) {
        self.alloc.stats()
    }

    /// Total index count across every mega-buffer slot (opaque, transparent
    /// and cutout shadow). Returns (vertex_count, index_count).
    pub fn chunk_buffer_stats(&self) -> (u32, u32) {
        self.gpu_driven.buffer_stats()
    }

    /// Toggle mesh-mode (line-polygon) rendering.
    pub fn toggle_wireframe(&mut self) {
        self.wireframe_enabled = !self.wireframe_enabled;
        // Chunk draws are issued through the GPU-driven indirect path, which
        // binds its own pipeline after the main pass sets `active_pipeline`.
        // Push the flag there too or F4 has no visible effect.
        self.gpu_driven
            .set_wireframe(self.wireframe_enabled);
    }

    /// Whether wireframe rendering is active.
    pub fn is_wireframe(&self) -> bool {
        self.wireframe_enabled
    }

    /// Get the active chunk pipeline (fill or wireframe).
    fn active_pipeline(&self) -> vk::Pipeline {
        if self.wireframe_enabled {
            self.wireframe_pipeline
        } else {
            self.pipeline
        }
    }

    /// Render one frame and present it. `camera` drives view-projection + culling.
    /// `ui` provides optional overlay vertices (crosshair, hotbar, pause menu).
    pub fn draw_frame(&mut self, input: FrameInput<'_>) -> Result<()> {
        let FrameInput {
            camera,
            ui,
            game_time,
            water_time,
            underwater,
            world_entities,
            held_items,
            show_panorama,
            panorama_rotation,
        } = input;
        self.pump_chunk_uploads();
        // Resize-check, upload UI, precompute camera matrices. Everything we need
        // before submitting any GPU work.
        let (view_proj, vp_cols, ui_index_count) = self.prepare_frame(&camera, ui)?;

        let frame_idx = self.frame_counter % FRAMES_IN_FLIGHT;
        // Copy out the per-frame handles (all `Copy`) so we don't hold an
        // immutable borrow of `self.frames` across the mutable UBO update below.
        let (
            cmd,
            in_flight_fence,
            image_available,
            descriptor_set,
            tile_remap_descriptor_set,
        ) = {
            let f = &self.frames[frame_idx];
            (
                f.cmd,
                f.in_flight_fence,
                f.image_available,
                f.descriptor_set,
                f.tile_remap_descriptor_set,
            )
        };

        // Wait for this frame's previous use to finish.
        self.wait_for_fence_reset(in_flight_fence)?;

        // Voxel-grid uploads may write memory the previous frame sampled, so
        // they only start after that frame's fence has signalled. This runs
        // before the UBO flush so a re-centre is published in the same frame.
        self.flush_light_grid()?;
        // Write UBO data now that the previous frame is done with this slot.
        self.flush_pending_ubos();

        // Read back the previous frame's GPU timestamps (now available after fence wait).
        // On the first 1-2 frames the queries haven't been written yet, so we
        // tolerate VK_NOT_READY and just skip the update.
        {
            // Read frame N-1's GPU timestamps (i.e. the slot that was
            // **just written** by the previous frame's cmd buffer). The
            // pattern is: `frame_idx` is the slot THIS frame will write;
            // the previous frame's data is at `(frame_idx + FRAMES_IN_FLIGHT - 1) % FRAMES_IN_FLIGHT`.
            // Reading from this frame's own slot would trip the
            // `get_query_pool_results(WAIT)` infinite wait, because the GPU
            // hasn't written those queries yet.
            //
            // Skip the readback on the very first frame: there is no prior
            // frame whose timestamps to read, and querying uninitialised
            // pool slots trips VUID-vkGetQueryPoolResults-None-09401 even
            // when the pool was host-reset at startup.
            let prev_offset = (((frame_idx + FRAMES_IN_FLIGHT - 1) % FRAMES_IN_FLIGHT) as u32)
                * GPU_TIMESTAMP_COUNT;
            if frame_idx > 0 {
                let mut timestamps = [0u64; GPU_TIMESTAMP_COUNT as usize];
                // Non-blocking read: if the previous frame's timestamps are
                // not ready yet we keep the last values instead of stalling
                // the whole frame loop on the GPU.
                let read_ok = unsafe {
                    self.device.get_query_pool_results(
                        self.query_pool,
                        prev_offset,
                        &mut timestamps,
                        vk::QueryResultFlags::TYPE_64,
                    )
                };
                if let Ok(()) = read_ok {
                    let ns_to_ms = self.timestamp_period / 1_000_000.0;
                    let t = &timestamps;
                    // saturating_sub: a skipped/partial frame can leave the
                    // query-pool slot with non-monotonic timestamps; clamp to
                    // 0 instead of panicking on underflow.
                    self.timings = GpuTimings {
                        sky_ms: t[1].saturating_sub(t[0]) as f32 * ns_to_ms,
                        opaque_ms: t[2].saturating_sub(t[1]) as f32 * ns_to_ms,
                        transparent_ms: t[GPU_TIMESTAMP_TRANSPARENT_END].saturating_sub(t[2])
                            as f32
                            * ns_to_ms,
                        ui_ms: t[GPU_TIMESTAMP_UI_END]
                            .saturating_sub(t[GPU_TIMESTAMP_TRANSPARENT_END])
                            as f32
                            * ns_to_ms,
                        post_ms: t[6].saturating_sub(t[5]) as f32 * ns_to_ms,
                        frame_ms: t[6].saturating_sub(t[0]) as f32 * ns_to_ms,
                    };
                }
                // On error (queries not yet available), keep previous timings.
            }
        }

        // Acquire the next swapchain image. NOT_READY / OUT_OF_DATE / SUBOPTIMAL
        // are non-fatal: skip this frame and retry next time.
        let acquire_result = unsafe {
            self.swapchain_device.acquire_next_image(
                self.swapchain,
                u64::MAX,
                image_available,
                vk::Fence::null(),
            )
        };
        let (image_index, _suboptimal) = match acquire_result {
            Ok(pair) => pair,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) | Err(vk::Result::SUBOPTIMAL_KHR) => {
                self.needs_resize = true;
                return Ok(());
            }
            Err(vk::Result::NOT_READY) | Err(vk::Result::TIMEOUT) => {
                // No image available right now; try again next frame.
                return Ok(());
            }
            Err(e) => return Err(anyhow!("acquire_next_image: {e:?}")),
        };

        // Update camera UBO.
        self.update_camera_ubo(&camera, underwater, frame_idx)?;

        let device = &self.device;

        // Record and submit the cull on the second graphics-family queue. The
        // main submission waits on the cull semaphore at the indirect-draw
        // stage, so sky/entity recording can overlap the dispatch.
        let async_cull = if let Some(compute_queue) = self.compute_queue {
            // Host-visible cull tables are shared, so only one cull may be in
            // flight while the CPU updates them.
            self.wait_for_fence_reset(self.cull_fence)?;
            // Rebuilding the indirect tables writes memory the previous frame's
            // indirect draws may still read; wait for that submission first.
            if self.gpu_driven.needs_rebuild() {
                let prev = self.frames[(frame_idx + FRAMES_IN_FLIGHT - 1) % FRAMES_IN_FLIGHT]
                    .in_flight_fence;
                unsafe { device.wait_for_fences(&[prev], true, u64::MAX)? };
            }
            let cull_cmd = self.cull_cmds[frame_idx];
            unsafe {
                device.reset_command_buffer(cull_cmd, vk::CommandBufferResetFlags::empty())?;
                device.begin_command_buffer(
                    cull_cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;
            }
            self.gpu_driven.record_cull(
                &self.device,
                cull_cmd,
                indirect::RecordUniforms {
                    vp_cols: &vp_cols,
                    cam_pos: camera.pos,
                },
            );
            unsafe { device.end_command_buffer(cull_cmd)? };
            let cull_semaphore = self.cull_semaphores[frame_idx];
            let cull_done = [cull_semaphore];
            let command_buffers = [cull_cmd];
            // Wait for the most recent graphics submission before touching
            // shared indirect/depth inputs. Skipped frames (acquire NOT_READY)
            // simply leave the semaphore signalled for the next cull.
            let prev_graphics = [self.cull_graphics_semaphore];
            let wait = if self.has_graphics_submission {
                &prev_graphics[..]
            } else {
                &[][..]
            };
            let wait_stages = [vk::PipelineStageFlags::ALL_COMMANDS];
            let submit = vk::SubmitInfo::default()
                .command_buffers(&command_buffers)
                .wait_semaphores(wait)
                .wait_dst_stage_mask(&wait_stages[..wait.len()])
                .signal_semaphores(&cull_done);
            unsafe { device.queue_submit(compute_queue, &[submit], self.cull_fence)? };
            true
        } else {
            false
        };

        // Record command buffer (cmd was copied out above).
        // Wrap query_offset by the pool size so long-running sessions
        // (frame_counter > FRAMES_IN_FLIGHT) don't write past the pool
        // capacity. The pool is sized for `FRAMES_IN_FLIGHT` slots; older
        // timestamps get overwritten by the wrap, which is fine for a
        // running frame profiler.
        let query_pool_size = GPU_TIMESTAMP_COUNT * FRAMES_IN_FLIGHT as u32;
        let query_offset = ((frame_idx as u32) * GPU_TIMESTAMP_COUNT) % query_pool_size;
        unsafe {
            device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            // Reset query pool for this frame's slice and write frame start timestamp.
            device.cmd_reset_query_pool(cmd, self.query_pool, query_offset, GPU_TIMESTAMP_COUNT);
            device.cmd_write_timestamp(
                cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                self.query_pool,
                query_offset, // timestamp 0: frame start
            );
        }


        // GPU-driven frustum cull runs OUTSIDE the main render pass (a compute
        // dispatch inside a render pass is illegal). It must precede
        // `record_main_pass_setup`, which begins the render pass. When a second
        // queue is available it was already submitted above.
        if !async_cull {
            let gpu = &mut self.gpu_driven;
            gpu.record_cull(
                &self.device,
                cmd,
                indirect::RecordUniforms {
                    vp_cols: &vp_cols,
                    cam_pos: camera.pos,
                },
            );
        }

        self.record_main_pass_setup(
            device,
            cmd,
            image_index,
            descriptor_set,
            tile_remap_descriptor_set,
        );

        // Sky or panorama pass: draw background before chunks.
        if show_panorama && self.panorama.loaded {
            self.record_panorama_pass(
                device,
                cmd,
                view_proj,
                camera.pos,
                panorama_rotation,
                Some(query_offset + 1),
            );
        } else {
            self.record_sky_pass(
                device,
                cmd,
                view_proj,
                camera.pos,
                descriptor_set,
                Some(query_offset + 1),
            );
        }

        // Chunk passes: one indirect multi-draw from the GPU-driven buffers.
        // Transparent geometry (water/foliage) renders in
        // `record_transparent_pass`, so query 3 is written there.
        let chunk_t0 = std::time::Instant::now();
        self.gpu_driven.record_opaque(
            &self.device,
            cmd,
            &indirect::OpaqueDrawParams {
                chunk_descriptor_set: descriptor_set,
                vp_cols: &vp_cols,
                game_time,
                water_time,
                query_pool: self.query_pool,
                opaque_end_ts: Some(query_offset + 2),
            },
        );
        self.chunk_record_cpu_ms = chunk_t0.elapsed().as_secs_f32() * 1000.0;

        // Entity pass: upload quad vertices then draw entity meshes.
        if !world_entities.is_empty() {
            let quad_verts = crate::entity::unit_quad_vertices();
            let vert_bytes = bytemuck::cast_slice(&quad_verts);
            if let Ok(slice) = self.entity_vbo.mapped_slice_mut() {
                let len = vert_bytes.len().min(slice.len());
                slice[..len].copy_from_slice(&vert_bytes[..len]);
            }
            if let Err(e) = self.entity_vbo.flush_whole(&self.device) {
                log::warn!("entity_vbo flush failed: {e}");
            }
            self.record_entity_pass(device, cmd, world_entities, view_proj);
        }

        // Held item pass: ALWAYS depth compare, rendered after world entities.
        if !held_items.is_empty() {
            self.record_held_item_pass(device, cmd, held_items, view_proj);
        }

        // Overlay pass: wireframe lines (brush preview, selection boxes).
        if !self.overlay_data.lines.is_empty() {
            let overlay_verts = self.overlay_data.to_vertices();
            let vert_bytes = bytemuck::cast_slice(&overlay_verts);
            if let Ok(slice) = self.overlay_vbo.mapped_slice_mut() {
                let len = vert_bytes.len().min(slice.len());
                slice[..len].copy_from_slice(&vert_bytes[..len]);
            }
            if let Err(e) = self.overlay_vbo.flush_whole(&self.device) {
                log::warn!("overlay_vbo flush failed: {e}");
            }
            self.record_overlay_pass(device, cmd, view_proj);
        }

        unsafe {
            // Timestamp 5 (UI end) is written inside
            // `record_transparent_pass`, right after the UI draw — that is
            // where the UI actually renders now.
            // Transition to subpass 1 (particles) so the chunks' depth
            // attachment is read as input (READ_ONLY_OPTIMAL) and the
            // particles composite onto the colour attachment above the
            // scene UI.
            device.cmd_next_subpass(cmd, vk::SubpassContents::INLINE);
        }
        // Subpass 1: particles. Emits a draw only when there's at least one
        // live particle; the pipeline's depth test occludes them where the
        // scene geometry blocks them.
        self.record_particle_subpass(
            device,
            cmd,
            descriptor_set,
            ParticleCamera {
                view_proj,
                near: camera.near,
                far: camera.far,
            },
            frame_idx,
        );

        unsafe {
            device.cmd_end_render_pass(cmd);
        }

        // Slice 2 (draw_frame): scene_opaque_color copy + transparent pass.
        self.record_scene_opaque_copy(device, cmd, image_index);
        // Build the Hi-Z pyramid from this frame's resolved depth for the
        // next frame's GPU-driven occlusion cull. Only when the feature is
        // enabled: otherwise the cull shader ignores it (`hiz.z == 0`) and the
        // per-mip compute dispatches would be pure waste.
        if self.gpu_driven.occlusion_enabled() {
            if let Some(h) = &self.hiz {
                h.record(device, cmd);
            }
        }
        self.record_transparent_pass(
            device,
            cmd,
            image_index,
            &vp_cols,
            game_time,
            water_time,
            ui_index_count,
            descriptor_set,
            tile_remap_descriptor_set,
            Some(query_offset + GPU_TIMESTAMP_TRANSPARENT_END as u32),
            Some(query_offset + GPU_TIMESTAMP_UI_END as u32),
        );

        // Timestamp 6: main pass end.
        unsafe {
            device.cmd_write_timestamp(
                cmd,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                self.query_pool,
                query_offset + 5,
            );
        }

        // â”€â”€ Post-processing pass: sample offscreen â†’ swapchain â”€â”€

        // Cluster B fix: depth -> SHADER_READ_ONLY transition before the
        // post pass. The post pass binds `depth_tex` at set 0 binding 1
        // unconditionally (the binding exists for SSAO + depth-of-field +
        // any future consumer, so it must always be in a shader-readable
        // layout). Previously this barrier was gated on
        // (scene depth is sampled by the water/reflection paths).
        // was disabled and tripped VUID-00344 on the post pass's
        // `vkCmdDraw` ("doesn't match the previous known layout
        // DEPTH_STENCIL_ATTACHMENT_OPTIMAL").
        if let Some(ref depth_img) = self.depth {
            crate::texture::transition_image_layout(
                device,
                cmd,
                depth_img.image,
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageAspectFlags::DEPTH,
                1,
                1,
            );
        }

        self.record_post_pass(device, cmd, image_index, Some(query_offset + 6));
        unsafe {
            device.end_command_buffer(cmd)?;
        }

        // Submit. The render-finished semaphore belongs to the acquired
        // swapchain image, not to the frame slot, so presentation can hold it
        // until that image returns to the pool without blocking a later frame.
        let present_semaphore = self.present_semaphores[image_index as usize];
        let mut wait_semaphores = vec![image_available];
        let mut wait_stages = vec![vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
        if async_cull {
            wait_semaphores.push(self.cull_semaphores[frame_idx]);
            wait_stages.push(vk::PipelineStageFlags::DRAW_INDIRECT);
        }
        let mut signal_semaphores = vec![present_semaphore];
        if async_cull {
            // Tell the next cull that this frame's indirect reads are done.
            signal_semaphores.push(self.cull_graphics_semaphore);
        }
        self.record_submit(
            device,
            cmd,
            &wait_semaphores,
            &wait_stages,
            &signal_semaphores,
            in_flight_fence,
        )?;
        if async_cull {
            self.has_graphics_submission = true;
        }

        // Present.
        self.record_present(image_index, &[present_semaphore], true)?;

        self.frame_counter += 1;
        Ok(())
    }

    /// Render one frame without presenting and read the colour attachment back
    /// as RGBA8 pixels (used by the engine to save a verification screenshot).
    pub fn capture_frame(&mut self, input: FrameInput<'_>) -> Result<Vec<u8>> {
        let FrameInput {
            camera,
            ui,
            game_time,
            water_time,
            underwater,
            world_entities,
            held_items,
            show_panorama,
            panorama_rotation,
        } = input;
        self.pump_chunk_uploads();
        // Resize-check, upload UI, precompute camera matrices.
        let (view_proj, vp_cols, ui_index_count) = self.prepare_frame(&camera, ui)?;

        // Wait for frame 0's previous GPU work to complete before we
        // write to its UBO and descriptor set. Captures use the inline cull,
        // so drain the async compute queue first.
        self.wait_for_fence_reset(self.frames[0].in_flight_fence)?;
        if self.compute_queue.is_some() {
            unsafe { self.device.device_wait_idle()? };
        }

        // Apply any grid re-centre / chunk uploads, then publish UBOs.
        self.flush_light_grid()?;
        // Write UBO data now that the previous frame is done.
        self.flush_pending_ubos();

        let device = &self.device;
        let cmd = begin_one_time(device, self.command_pool)?;

        // Acquire an image. A fence signals when the acquisition is safe; we
        // destroy it as soon as the acquire completes. The submit fence (used
        // later to wait for the readback command buffer) is created just before
        // queue_submit so it only needs cleanup on a narrow window of errors.
        let acquire_fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }?;
        let (image_index, _) = match unsafe {
            self.swapchain_device.acquire_next_image(
                self.swapchain,
                u64::MAX,
                vk::Semaphore::null(),
                acquire_fence,
            )
        } {
            Ok(pair) => pair,
            Err(e) => {
                unsafe { device.destroy_fence(acquire_fence, None) };
                return Err(anyhow!("capture acquire: {e:?}"));
            }
        };
        // Wait for the acquisition to complete before using the image.
        unsafe {
            if let Err(e) = device.wait_for_fences(&[acquire_fence], true, u64::MAX) {
                device.destroy_fence(acquire_fence, None);
                return Err(anyhow!("capture wait_for_fences: {e:?}"));
            }
            device.destroy_fence(acquire_fence, None);
        }

        // Update camera UBO (frame 0).
        self.update_camera_ubo(&camera, underwater, 0)?;
        let device = &self.device;


        // GPU-driven frustum cull runs OUTSIDE the main render pass.
        {
            let gpu = &mut self.gpu_driven;
            gpu.record_cull(
                &self.device,
                cmd,
                indirect::RecordUniforms {
                    vp_cols: &vp_cols,
                    cam_pos: camera.pos,
                },
            );
        }

        self.record_main_pass_setup(
            device,
            cmd,
            image_index,
            self.frames[0].descriptor_set,
            self.frames[0].tile_remap_descriptor_set,
        );

        // Sky or panorama pass (capture).
        if show_panorama && self.panorama.loaded {
            self.record_panorama_pass(device, cmd, view_proj, camera.pos, panorama_rotation, None);
        } else {
            self.record_sky_pass(
                device,
                cmd,
                view_proj,
                camera.pos,
                self.frames[0].descriptor_set,
                None,
            );
        }

        // Chunk passes: one indirect multi-draw from the GPU-driven buffers.
        let chunk_ds = self.frames[0].descriptor_set;
        self.gpu_driven.record_opaque(
            &self.device,
            cmd,
            &indirect::OpaqueDrawParams {
                chunk_descriptor_set: chunk_ds,
                vp_cols: &vp_cols,
                game_time,
                water_time,
                query_pool: self.query_pool,
                opaque_end_ts: None,
            },
        );

        // Entity, held-item and overlay draws must be recorded while the main
        // render pass is still active. They used to be emitted after
        // `record_post_pass`, which is illegal (`vkCmdDraw` outside a render
        // pass) and also targeted an image already transitioned for transfer.
        if !world_entities.is_empty() {
            let quad_verts = crate::entity::unit_quad_vertices();
            let vert_bytes = bytemuck::cast_slice(&quad_verts);
            if let Ok(slice) = self.entity_vbo.mapped_slice_mut() {
                let len = vert_bytes.len().min(slice.len());
                slice[..len].copy_from_slice(&vert_bytes[..len]);
            }
            if let Err(e) = self.entity_vbo.flush_whole(&self.device) {
                log::warn!("entity_vbo flush failed: {e}");
            }
            self.record_entity_pass(device, cmd, world_entities, view_proj);
        }
        if !held_items.is_empty() {
            self.record_held_item_pass(device, cmd, held_items, view_proj);
        }
        if !self.overlay_data.lines.is_empty() {
            let overlay_verts = self.overlay_data.to_vertices();
            let vert_bytes = bytemuck::cast_slice(&overlay_verts);
            if let Ok(slice) = self.overlay_vbo.mapped_slice_mut() {
                let len = vert_bytes.len().min(slice.len());
                slice[..len].copy_from_slice(&vert_bytes[..len]);
            }
            if let Err(e) = self.overlay_vbo.flush_whole(&self.device) {
                log::warn!("overlay_vbo flush failed: {e}");
            }
            self.record_overlay_pass(device, cmd, view_proj);
        }

        // â”€â”€ UI overlay pass â”€â”€
        // Advance to the final (particle) subpass before ending the render
        // pass. Ending from subpass 0 trips VUID-vkCmdEndRenderPass-None-00910;
        // particles are empty in a capture, so only the subpass transition is
        // needed.
        unsafe {
            device.cmd_next_subpass(cmd, vk::SubpassContents::INLINE);
            device.cmd_end_render_pass(cmd);
        }

        // Slice 2 (capture_frame): scene_opaque color+depth copies +
        // transparent pass. Runs BEFORE the post pass (matching draw_frame)
        // so captured screenshots actually contain water/glass; previously
        // this ran after post and captures silently dropped all translucent
        // geometry.
        self.record_scene_opaque_copy(device, cmd, image_index);
        // Build the Hi-Z pyramid from this frame's resolved depth for the
        // next frame's GPU-driven occlusion cull. Only when the feature is
        // enabled: otherwise the cull shader ignores it (`hiz.z == 0`) and the
        // per-mip compute dispatches would be pure waste.
        if self.gpu_driven.occlusion_enabled() {
            if let Some(h) = &self.hiz {
                h.record(device, cmd);
            }
        }
        self.record_transparent_pass(
            device,
            cmd,
            image_index,
            &vp_cols,
            game_time,
            water_time,
            ui_index_count,
            self.frames[0].descriptor_set,
            self.frames[0].tile_remap_descriptor_set,
            None,
            None,
        );

        // â”€â”€ Post pass (capture) â”€â”€
        self.record_post_pass(device, cmd, image_index, None);

        // Transition the swapchain image from PRESENT_SRC (the post pass's
        // final layout) to TRANSFER_SRC so we can copy it back to the host.
        transition_image_layout(
            device,
            cmd,
            self.swapchain_images[image_index as usize],
            vk::ImageLayout::PRESENT_SRC_KHR,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::ImageAspectFlags::COLOR,
            1,
            1,
        );

        let extent = self.swapchain_extent;
        let pixel_count = (extent.width * extent.height) as usize;
        let row_pitch = extent.width * 4; // RGBA8
        let buf_size = (row_pitch * extent.height) as vk::DeviceSize;
        let mut readback = GpuBuffer::host_visible(
            device,
            &self.alloc,
            buf_size,
            vk::BufferUsageFlags::TRANSFER_DST,
            "capture_readback",
        )?;

        let region = vk::BufferImageCopy::default()
            .buffer_offset(0)
            .buffer_row_length(extent.width)
            .buffer_image_height(extent.height)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
            .image_extent(vk::Extent3D {
                width: extent.width,
                height: extent.height,
                depth: 1,
            });
        unsafe {
            device.cmd_copy_image_to_buffer(
                cmd,
                self.swapchain_images[image_index as usize],
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                readback.buffer,
                &[region],
            );
            device.end_command_buffer(cmd)?;
        }

        let submit_fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(|e| anyhow!("capture submit_fence: {e:?}"))?;
        self.record_submit(device, cmd, &[], &[], &[], submit_fence)?;
        unsafe {
            if let Err(e) = device.wait_for_fences(&[submit_fence], true, u64::MAX) {
                device.destroy_fence(submit_fence, None);
                return Err(anyhow!("capture wait_for_fences (submit): {e:?}"));
            }
            device.destroy_fence(submit_fence, None);
            device.free_command_buffers(self.command_pool, &[cmd]);
        }

        let slice = readback.mapped_slice_mut()?;
        let mut out = vec![0u8; pixel_count * 4];
        out.copy_from_slice(&slice[..pixel_count * 4]);
        readback.destroy(device, &self.alloc);

        // Transition the image back to PRESENT_SRC and present it so the
        // swapchain image is returned to the pool (otherwise repeated captures
        // leak images until acquire_next_image deadlocks/crashes).
        let present_cmd = begin_one_time(device, self.command_pool)?;
        transition_image_layout(
            device,
            present_cmd,
            self.swapchain_images[image_index as usize],
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::ImageLayout::PRESENT_SRC_KHR,
            vk::ImageAspectFlags::COLOR,
            1,
            1,
        );
        unsafe {
            device.end_command_buffer(present_cmd)?;
        }

        let present_semaphore =
            unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }?;
        let command_buffers = [present_cmd];
        let signal_semaphores = [present_semaphore];
        let submit_info = vk::SubmitInfo::default()
            .command_buffers(&command_buffers)
            .signal_semaphores(&signal_semaphores);
        let submit_infos = [submit_info];
        unsafe {
            device.queue_submit(self.graphics_queue, &submit_infos, vk::Fence::null())?;
        }

        // `queue_submit` was the last OLD `device` use; the OLD `&self.device`
        // borrow ends here. `record_present` takes `&mut self` next.
        self.record_present(image_index, &signal_semaphores, false)?;

        // Fresh borrow for the post-present cleanup (record_present held
        // &mut self, so we need an immutable re-acquire here).
        let device = &self.device;

        unsafe {
            device.device_wait_idle()?;
            device.destroy_semaphore(present_semaphore, None);
            device.free_command_buffers(self.command_pool, &[present_cmd]);
        }

        // The swapchain is typically B8G8R8A8 (sRGB or unorm); the readback is
        // in that channel order. Convert to RGBA8 so callers can save it directly.
        let is_bgra = matches!(
            self.swapchain_format,
            vk::Format::B8G8R8A8_SRGB | vk::Format::B8G8R8A8_UNORM
        );
        if is_bgra {
            for px in out.chunks_exact_mut(4) {
                px.swap(0, 2); // B <-> R
            }
        }

        // Keep frame_counter in sync so the next draw_frame picks the right slot.
        self.frame_counter += 1;

        Ok(out)
    }

    fn record_entity_pass(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        entities: &[crate::entity::EntityRenderData],
        view_proj: glam::Mat4,
    ) {
        if entities.is_empty() {
            return;
        }

        // Bind entity pipeline and VBO.
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.entity_pipeline);
            let vbo = [self.entity_vbo.buffer];
            device.cmd_bind_vertex_buffers(cmd, 0, &vbo, &[0]);
        }

        // Draw each entity as a quad.
        for entity in entities {
            let translate = glam::Mat4::from_translation(entity.pos);
            let rotation = glam::Mat4::from_quat(entity.rot);
            let entity_model = translate * rotation;
            let mvp = view_proj * entity_model;
            let mvp_cols = mvp.to_cols_array_2d();

            let billboard: u32 = if entity.billboard { 1 } else { 0 };
            let push = crate::entity::EntityPushConstants {
                model: mvp_cols,
                tile: entity.tile,
                half_size: entity.half_size,
                billboard,
                light: entity.light.clamp(0.0, 1.0),
            };
            unsafe {
                device.cmd_push_constants(
                    cmd,
                    self.entity_pipeline_layout,
                    vk::ShaderStageFlags::VERTEX,
                    0,
                    bytemuck::bytes_of(&push),
                );
                device.cmd_draw(cmd, 6, 1, 0, 0);
            }
        }
    }

    /// Record the particle subpass (subpass 1). Reads the depth-written by
    /// subpass 0 (chunks + entities + held items + overlay + UI), enabling
    /// hard-edged scene occlusion via the fixed-function depth test in
    /// subpass 1's pipeline. Phase 2 will swap the depth attachment read
    /// mode to an input-attachment read so the fragment shader can compute
    /// a soft fade as the particle approaches geometry.
    ///
    /// `cam.view_proj` is the current frame's view-projection matrix; we push
    /// its inverse so the vertex shader can billboard quad vertices
    /// against the camera (right/up basis derived from the upper-3x3 of
    /// inverse(view_proj)) and project them back to clip space.
    fn record_particle_subpass(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        chunk_descriptor_set: vk::DescriptorSet,
        cam: ParticleCamera,
        frame_idx: usize,
    ) {
        let ParticleCamera {
            view_proj,
            near: camera_near,
            far: camera_far,
        } = cam;
        // CPU frustum cull before building the instance stream. Particles are
        // short-lived and numerous; this keeps camera-facing bursts cheap.
        let cull_frustum = voxel_core::Frustum::from_view_projection(view_proj);
        let instances: Vec<_> = self
            .particle_manager
            .instances()
            .into_iter()
            .filter(|p| {
                cull_frustum.intersects_sphere(
                    glam::Vec3::from_array(p.pos),
                    (p.size * 1.5).max(0.05),
                )
            })
            .collect();
        if instances.is_empty() {
            return;
        }

        // Inverse VP for vertex shader billboarding. Determinant guard
        // mirrors the sky shader's behaviour (avoid a NaN matrix on rare
        // degenerate matrices).
        let inv_vp = if view_proj.determinant().abs() > 1e-10 {
            view_proj.inverse()
        } else {
            glam::Mat4::IDENTITY
        };
        // mat4 (64 B) + vec4 soft_near_far (16 B) = 80 B; chunk range is 96 B
        // so this fits without changing the layout.
        let mut push = [0f32; 24];
        push[..16].copy_from_slice(&inv_vp.to_cols_array());
        push[16] = self.particle_softness;
        push[17] = camera_near;
        push[18] = camera_far;
        push[19] = 0.0;

        let pipeline_layout = self.particle_pipeline_layout;
        let depth_set = match self
            .particle_depth_descriptor_sets
            .get(frame_idx % FRAMES_IN_FLIGHT)
        {
            Some(&set) => set,
            None => return, // Descriptor sets not ready yet, skip particle rendering.
        };
        let sets = [chunk_descriptor_set, depth_set];
        let vbos = [self.entity_vbo.buffer, self.particle_instance_vbo.buffer];
        let offsets = [0u64, 0u64];
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.particle_pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                pipeline_layout,
                0,
                &sets,
                &[],
            );
            device.cmd_push_constants(
                cmd,
                pipeline_layout,
                vk::ShaderStageFlags::VERTEX,
                0,
                bytemuck::cast_slice(&push),
            );
            device.cmd_bind_vertex_buffers(cmd, 0, &vbos, &offsets);
            // 6 vertices per quad, N instances for N particles.
            device.cmd_draw(cmd, 6, instances.len() as u32, 0, 0);
        }
    }

    /// Update CPU-side particle simulation and upload the per-instance
    /// vertex stream. Called once per frame, before any cmd recording.
    /// Clamps the upload to [`crate::particle::MAX_PARTICLES`] so the
    /// HOST_VISIBLE VBO is never overrun.
    pub fn update_particles(&mut self, dt: f32) {
        self.particle_manager.update(dt);
        // Snap physics → GPU layout.
        let instances = self.particle_manager.instances();
        let bytes = bytemuck::cast_slice(&instances);
        if let Ok(slice) = self.particle_instance_vbo.mapped_slice_mut() {
            // `slice.len()` is exactly MAX_PARTICLES * stride; the
            // snapshot can be shorter if fewer particles are alive, we
            // only copy what we have. Anything we don't update is
            // stale but irrelevant because `instances.len()` controls
            // the draw count.
            let len = bytes.len().min(slice.len());
            slice[..len].copy_from_slice(&bytes[..len]);
        }
        if let Err(e) = self.particle_instance_vbo.flush_whole(&self.device) {
            log::warn!("particle_instance_vbo flush failed: {e}");
        }
    }

    /// Spawn break particles at a block breakage site. Called by the
    /// engine on block break; the renderer owns the simulation queue.
    pub fn spawn_particles_break(&mut self, pos: glam::Vec3, color: [u8; 4], normal: glam::Vec3) {
        self.particle_manager.emit_break(pos, color, normal);
    }

    /// Spawn place particles at a block placement site.
    pub fn spawn_particles_place(&mut self, pos: glam::Vec3, color: [u8; 4]) {
        self.particle_manager.emit_place(pos, color);
    }

    /// Number of live particles (mostly for telemetry / debug).
    pub fn particle_count(&self) -> usize {
        self.particle_manager.len()
    }

    fn record_held_item_pass(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        entities: &[crate::entity::EntityRenderData],
        view_proj: glam::Mat4,
    ) {
        if entities.is_empty() {
            return;
        }

        // Bind held item pipeline (ALWAYS depth compare).
        unsafe {
            device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.entity_held_pipeline,
            );
            let vbo = [self.entity_vbo.buffer];
            device.cmd_bind_vertex_buffers(cmd, 0, &vbo, &[0]);
        }

        for entity in entities {
            let translate = glam::Mat4::from_translation(entity.pos);
            let rotation = glam::Mat4::from_quat(entity.rot);
            let entity_model = translate * rotation;
            let mvp = view_proj * entity_model;
            let mvp_cols = mvp.to_cols_array_2d();

            let billboard: u32 = if entity.billboard { 1 } else { 0 };
            let push = crate::entity::EntityPushConstants {
                model: mvp_cols,
                tile: entity.tile,
                half_size: entity.half_size,
                billboard,
                light: entity.light.clamp(0.0, 1.0),
            };
            unsafe {
                device.cmd_push_constants(
                    cmd,
                    self.entity_pipeline_layout,
                    vk::ShaderStageFlags::VERTEX,
                    0,
                    bytemuck::bytes_of(&push),
                );
                device.cmd_draw(cmd, 6, 1, 0, 0);
            }
        }
    }

    fn record_sky_pass(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        view_proj: Mat4,
        camera_pos: Vec3,
        chunk_descriptor_set: vk::DescriptorSet,
        sky_end_timestamp_query: Option<u32>,
    ) {
        let vp = vk::Viewport::default()
            .x(0.0)
            .y(self.swapchain_extent.height as f32)
            .width(self.swapchain_extent.width as f32)
            .height(-(self.swapchain_extent.height as f32))
            .min_depth(0.0)
            .max_depth(1.0);
        let scissor = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: self.swapchain_extent,
        };

        // Compute inverse view-projection for the sky shader.
        let inv_vp = if view_proj.determinant().abs() > 1e-10 {
            view_proj.inverse()
        } else {
            Mat4::IDENTITY
        };
        let inv_vp_cols = inv_vp.to_cols_array();
        // Pack inverse VP (64 bytes) + camera position (16 bytes) = 80 bytes.
        let mut sky_push_data = [0.0f32; 20];
        sky_push_data[..16].copy_from_slice(&inv_vp_cols);
        sky_push_data[16] = camera_pos.x;
        sky_push_data[17] = camera_pos.y;
        sky_push_data[18] = camera_pos.z;
        sky_push_data[19] = 0.0;

        let sky_desc_sets = [self.sky_descriptor_set];

        unsafe {
            device.cmd_set_viewport(cmd, 0, &[vp]);
            device.cmd_set_scissor(cmd, 0, &[scissor]);
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.sky_pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.sky_pipeline_layout,
                0,
                &sky_desc_sets,
                &[],
            );
            device.cmd_push_constants(
                cmd,
                self.sky_pipeline_layout,
                vk::ShaderStageFlags::VERTEX,
                0,
                bytemuck::cast_slice(&sky_push_data),
            );
            // Draw 3 vertices = full-screen triangle (no vertex buffer).
            device.cmd_draw(cmd, 3, 1, 0, 0);
            if let Some(q) = sky_end_timestamp_query {
                device.cmd_write_timestamp(
                    cmd,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    self.query_pool,
                    q,
                );
            }

            // Restore the chunk pipeline + descriptor set so chunk draws
            // see the right state. The viewport is already correct (same
            // negative-height viewport) so it doesn't need to be reset.
            // Bind BOTH descriptor sets 0 (chunk material UBO group) and 1
            // (tile_remap UBO) because the chunk material pipeline statically
            // references both — binding only set 0 trips
            // VUID-vkCmdDrawIndexed-pDescriptorSets-04616 ("set 1 out of bounds
            // for the number of sets bound").
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.active_pipeline());
            let tile_remap_ds =
                self.frames[self.frame_counter % FRAMES_IN_FLIGHT].tile_remap_descriptor_set;
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline_layout,
                0,
                &[chunk_descriptor_set, tile_remap_ds],
                &[],
            );
        }
    }

    /// Record the panorama pass (cubemap background) into `cmd`.
    /// Used on the title screen when panorama textures are loaded.
    /// `rotation` is a yaw angle in radians applied to the view direction.
    fn record_panorama_pass(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        view_proj: Mat4,
        camera_pos: Vec3,
        rotation: f32,
        end_timestamp_query: Option<u32>,
    ) {
        let vp = vk::Viewport::default()
            .x(0.0)
            .y(self.swapchain_extent.height as f32)
            .width(self.swapchain_extent.width as f32)
            .height(-(self.swapchain_extent.height as f32))
            .min_depth(0.0)
            .max_depth(1.0);
        let scissor = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: self.swapchain_extent,
        };

        // Build a rotated view-projection: apply yaw rotation to the view matrix.
        let rot_mat = Mat4::from_rotation_y(rotation);
        let rotated_vp = view_proj * rot_mat;
        let inv_vp = if rotated_vp.determinant().abs() > 1e-10 {
            rotated_vp.inverse()
        } else {
            Mat4::IDENTITY
        };
        let inv_vp_cols = inv_vp.to_cols_array();

        let mut push_data = [0.0f32; 20];
        push_data[..16].copy_from_slice(&inv_vp_cols);
        push_data[16] = camera_pos.x;
        push_data[17] = camera_pos.y;
        push_data[18] = camera_pos.z;
        push_data[19] = 0.0;

        let desc_sets = [self.panorama_descriptor_set];

        unsafe {
            device.cmd_set_viewport(cmd, 0, &[vp]);
            device.cmd_set_scissor(cmd, 0, &[scissor]);
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.panorama_pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.panorama_pipeline_layout,
                0,
                &desc_sets,
                &[],
            );
            device.cmd_push_constants(
                cmd,
                self.panorama_pipeline_layout,
                vk::ShaderStageFlags::VERTEX,
                0,
                bytemuck::cast_slice(&push_data),
            );
            device.cmd_draw(cmd, 3, 1, 0, 0);
            if let Some(q) = end_timestamp_query {
                device.cmd_write_timestamp(
                    cmd,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    self.query_pool,
                    q,
                );
            }

            // Restore chunk pipeline.
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.active_pipeline());
            // Bind both chunk descriptor sets: set 0 (chunk material UBO group)
            // and set 1 (tile_remap UBO). The chunk material pipeline statically
            // references both layouts — binding only set 0 trips the
            // "set 1 out of bounds" validation.
            let cur_frame = self.frame_counter % FRAMES_IN_FLIGHT;
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline_layout,
                0,
                &[
                    self.frames[cur_frame].descriptor_set,
                    self.frames[cur_frame].tile_remap_descriptor_set,
                ],
                &[],
            );
        }
    }

    /// Record the post-processing pass into `cmd`. Both `draw_frame` and
    /// `capture_frame` need the same offscreen â†’ swapchain blit; this is
    /// the shared implementation.
    ///
    /// `post_end_timestamp_query` is `Some(query_offset + 6)` from
    /// `draw_frame` (GPU profiling). Capture frames pass `None` because
    /// they don't run the timing pool.
    fn record_post_pass(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        image_index: u32,
        post_end_timestamp_query: Option<u32>,
    ) {
        let post_begin = vk::RenderPassBeginInfo::default()
            .render_pass(self.post_render_pass)
            .framebuffer(self.post_framebuffers[image_index as usize])
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: self.swapchain_extent,
            })
            .clear_values(&[]);
        let post_vp = vk::Viewport::default()
            .x(0.0)
            .y(0.0)
            .width(self.swapchain_extent.width as f32)
            .height(self.swapchain_extent.height as f32)
            .min_depth(0.0)
            .max_depth(1.0);
        let post_scissor = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: self.swapchain_extent,
        };
        unsafe {
            device.cmd_begin_render_pass(cmd, &post_begin, vk::SubpassContents::INLINE);
            device.cmd_set_viewport(cmd, 0, &[post_vp]);
            device.cmd_set_scissor(cmd, 0, &[post_scissor]);
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.post_pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.post_pipeline_layout,
                0,
                &[self.post_descriptor_sets[image_index as usize]],
                &[],
            );
            let mut post_push = [0.0f32; 8];
            post_push[0..4].copy_from_slice(&self.post_params);
            post_push[4..8].copy_from_slice(&self.proj_params);
            device.cmd_push_constants(
                cmd,
                self.post_pipeline_layout,
                vk::ShaderStageFlags::FRAGMENT,
                0,
                bytemuck::cast_slice(&post_push),
            );
            device.cmd_draw(cmd, 3, 1, 0, 0);
            device.cmd_end_render_pass(cmd);
            if let Some(q) = post_end_timestamp_query {
                device.cmd_write_timestamp(
                    cmd,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    self.query_pool,
                    q,
                );
            }
        }
    }

    /// Begin the offscreen render pass for `image_index`, bind the active chunk
    /// pipeline, and bind the chunk descriptor set. Both `draw_frame` and
    /// `capture_frame` call this with the appropriate descriptor set
    /// (`draw_frame` uses the per-frame set; `capture_frame` uses frame 0).
    /// The render area + clear values are derived from `self.swapchain_extent`
    /// and `self.config.clear_color` internally so callers don't have to pass
    /// the same literal block each time.
    fn record_main_pass_setup(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        image_index: u32,
        descriptor_set: vk::DescriptorSet,
        tile_remap_descriptor_set: vk::DescriptorSet,
    ) {
        // Always 3 clear values. When MSAA is off the render pass has only
        // 2 attachments, so the 3rd entry is harmlessly ignored by Vulkan.
        let resolve_clear = if self.msaa_samples != vk::SampleCountFlags::TYPE_1 {
            vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: self.config.clear_color,
                },
            }
        } else {
            vk::ClearValue::default()
        };
        let clear_values = [
            vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: self.config.clear_color,
                },
            },
            vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 1.0,
                    stencil: 0,
                },
            },
            resolve_clear,
        ];
        let render_area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: self.swapchain_extent,
        };
        let render_pass_begin = vk::RenderPassBeginInfo::default()
            .render_pass(self.render_pass)
            .framebuffer(self.offscreen_framebuffers[image_index as usize])
            .render_area(render_area)
            .clear_values(&clear_values);
        unsafe {
            device.cmd_begin_render_pass(cmd, &render_pass_begin, vk::SubpassContents::INLINE);
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.active_pipeline());
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline_layout,
                0,
                // Two-set layout since cluster A wired in `tile_remap` at
                // set 1 binding 0: without binding both descriptor sets in a
                // single `cmd_bind_descriptor_sets` call the validation
                // layer fires VUID-08600 ("set (1) is out of bounds for the
                // number of sets bound (1)") on every chunk draw.
                &[descriptor_set, tile_remap_descriptor_set],
                &[],
            );
        }
    }

    /// Update `frames[frame_index].camera_ubo` with the current `camera` position
    /// and the underwater-aware fog distance. Required to be called after the
    /// frame's previous GPU work has finished (e.g. after `wait_for_fences`), so
    /// writes don't race GPU reads. Both `draw_frame` and `capture_frame` call
    /// this; only the `frame_index` differs (per-frame in draw, frame 0 in capture).
    fn update_camera_ubo(
        &mut self,
        camera: &Camera,
        underwater: bool,
        frame_index: usize,
    ) -> Result<()> {
        let mut cam_ubo = CameraUbo::default();
        let fog_dist = if underwater {
            self.config.fog_distance * 0.05 // Very close fog underwater for Minecraft-like look.
        } else {
            self.config.fog_distance
        };
        cam_ubo.cam_pos_and_maxdist = [camera.pos.x, camera.pos.y, camera.pos.z, fog_dist];
        let frame = &mut self.frames[frame_index];
        {
            let slice = frame.camera_ubo.mapped_slice_mut()?;
            let bytes: &[u8] = bytemuck::bytes_of(&cam_ubo);
            slice[..bytes.len()].copy_from_slice(bytes);
        }
        // Flush so the GPU sees the latest camera pos + fog distance.
        // Without this, non-coherent memory can serve stale camera data,
        // causing fog/lighting miscalculations visible as border artifacts.
        if let Err(e) = frame.camera_ubo.flush_whole(&self.device) {
            log::warn!("camera_ubo flush failed: {e}");
        }
        Ok(())
    }

    /// Common preamble for both `draw_frame` and `capture_frame`: handle a
    /// pending swapchain resize, upload any UI data, and precompute the
    /// camera matrices used by all `record_*_pass` helpers. Returns every
    /// derived value callers need before submitting any GPU work.
    ///
    /// `view_proj`/`vp_cols` are computed and returned
    /// BEFORE `update_camera_ubo` is called later in each method. This is
    /// safe because `view_projection` is a pure function of `camera` and
    /// does not read `self` state.
    ///
    /// **Return-tuple order:** `(Mat4, [f32; 16], u32)` —
    /// `draw_frame` and `capture_frame` destructure into
    /// `(view_proj, vp_cols, ui_index_count)`. Frustum culling runs
    /// GPU-side in the indirect cull shader now.
    fn prepare_frame(
        &mut self,
        camera: &Camera,
        ui: Option<&UiDrawData>,
    ) -> Result<(Mat4, [f32; 16], u32)> {
        if self.needs_resize {
            self.recreate_swapchain()?;
            self.needs_resize = false;
        }
        let ui_index_count = ui.map(|u| self.upload_ui(u)).unwrap_or(0);
        let view_proj = camera.view_projection();
        self.view_proj_cache = view_proj;
        let vp_cols = view_proj.to_cols_array(); // 16 floats, column-major
        Ok((view_proj, vp_cols, ui_index_count))
    }

    /// Wait for `fence` to signal (the previous frame's GPU work using this
    /// fence is done) and reset it back to unsignalled state. Called once per
    /// frame at the start of both `draw_frame` (uses the per-frame
    /// `in_flight_fence`) and `capture_frame` (uses `self.frames[0].in_flight_fence`).
    fn wait_for_fence_reset(&self, fence: vk::Fence) -> Result<()> {
        unsafe {
            self.device.wait_for_fences(&[fence], true, u64::MAX)?;
            self.device.reset_fences(&[fence])?;
        }
        Ok(())
    }

    /// Build a `vk::SubmitInfo` from the given command buffer + wait/signal
    /// semaphores and submit it to `self.graphics_queue`. Used by both
    /// `draw_frame` and `capture_frame`. The caller owns `fence` (passing
    /// `vk::Fence::null()` is fine if no completion signal is needed).
    fn record_submit(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        wait_semaphores: &[vk::Semaphore],
        wait_stages: &[vk::PipelineStageFlags],
        signal_semaphores: &[vk::Semaphore],
        fence: vk::Fence,
    ) -> Result<()> {
        let command_buffers = [cmd];
        let submit_info = vk::SubmitInfo::default()
            .wait_semaphores(wait_semaphores)
            .wait_dst_stage_mask(wait_stages)
            .command_buffers(&command_buffers)
            .signal_semaphores(signal_semaphores);
        let submit_infos = [submit_info];
        unsafe {
            device.queue_submit(self.graphics_queue, &submit_infos, fence)?;
        }
        Ok(())
    }

    /// Submit the present request for `image_index` and handle the result.
    /// If `set_resize_on_out_of_date` is true and the result is
    /// `ERROR_OUT_OF_DATE_KHR` or `SUBOPTIMAL_KHR`, `self.needs_resize` is
    /// set so the next frame triggers a swapchain recreate. If false (used by
    /// `capture_frame`), those errors are silently ignored.
    fn record_present(
        &mut self,
        image_index: u32,
        wait_semaphores: &[vk::Semaphore],
        set_resize_on_out_of_date: bool,
    ) -> Result<()> {
        let swapchains = [self.swapchain];
        let image_indices = [image_index];
        let present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(wait_semaphores)
            .swapchains(&swapchains)
            .image_indices(&image_indices);
        let result = unsafe {
            self.swapchain_device
                .queue_present(self.present_queue, &present_info)
        };
        match result {
            Ok(_) => {}
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) | Err(vk::Result::SUBOPTIMAL_KHR)
                if set_resize_on_out_of_date =>
            {
                self.needs_resize = true;
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) | Err(vk::Result::SUBOPTIMAL_KHR) => {
                // capture_frame: silently ignore OUT_OF_DATE/SUBOPTIMAL.
            }
            Err(e) => return Err(anyhow!("queue_present: {e:?}")),
        }
        Ok(())
    }

    /// Recreate the swapchain + dependent resources (called on resize).
    fn recreate_swapchain(&mut self) -> Result<()> {
        unsafe {
            self.device.device_wait_idle()?;
        }
        // Clean up old swapchain-dependent objects.
        for &fb in &self.offscreen_framebuffers {
            unsafe { self.device.destroy_framebuffer(fb, None) };
        }
        self.offscreen_framebuffers.clear();
        for img in self.offscreen_images.drain(..) {
            img.destroy(&self.device, &self.alloc);
        }
        // Destroy MSAA images.
        if let Some(img) = self.msaa_color.take() {
            img.destroy(&self.device, &self.alloc);
        }
        if let Some(img) = self.msaa_depth.take() {
            img.destroy(&self.device, &self.alloc);
        }
        for &fb in &self.post_framebuffers {
            unsafe { self.device.destroy_framebuffer(fb, None) };
        }
        self.post_framebuffers.clear();
        // Slice 2/3: destroy the transparent pass framebuffers + the
        // scene_opaque color/depth copy images. Both are sized to the
        // swapchain, so they must be recreated below (previously they were
        // leaked stale across resizes: the copy would target an image of the
        // old extent and the framebuffers referenced destroyed views).
        for &fb in &self.transparent_framebuffers {
            unsafe { self.device.destroy_framebuffer(fb, None) };
        }
        self.transparent_framebuffers.clear();
        self.scene_opaque_color
            .destroy_in_place(&self.device, &self.alloc);
        self.scene_opaque_depth
            .destroy_in_place(&self.device, &self.alloc);
        for &v in &self.swapchain_image_views {
            unsafe { self.device.destroy_image_view(v, None) };
        }
        // These were tied to the old swapchain images. Device idle above
        // ensures the graphics queue is done with them; the new image count
        // may differ, so recreate one per new image below.
        for semaphore in self.present_semaphores.drain(..) {
            unsafe { self.device.destroy_semaphore(semaphore, None) };
        }
        if let Some(depth) = self.depth.take() {
            depth.destroy(&self.device, &self.alloc);
        }
        unsafe {
            self.swapchain_device
                .destroy_swapchain(self.swapchain, None);
        }

        let (swapchain, swapchain_images, swapchain_format, swapchain_extent) =
            swapchain::create_swapchain(
                &self.device,
                &self.swapchain_device,
                &self.surface_instance,
                self.physical_device,
                self.surface,
                self.config.vsync,
                vk::Extent2D {
                    width: self.window_size.0,
                    height: self.window_size.1,
                },
            )?;
        let swapchain_image_views =
            swapchain::create_image_views(&self.device, &swapchain_images, swapchain_format)?;
        self.present_semaphores = (0..swapchain_images.len())
            .map(|_| unsafe {
                self.device
                    .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let depth_format = device::find_depth_format(&self.instance, self.physical_device);
        let depth = GpuImage::depth(&self.device, &self.alloc, swapchain_extent, depth_format)?;

        // Recreate MSAA images.
        if self.msaa_samples != vk::SampleCountFlags::TYPE_1 {
            self.msaa_color = Some(GpuImage::color_attachment_msaa(
                &self.device,
                &self.alloc,
                swapchain_extent,
                self.scene_color_format,
                self.msaa_samples,
                "msaa_color",
            )?);
            self.msaa_depth = Some(GpuImage::depth_msaa(
                &self.device,
                &self.alloc,
                swapchain_extent,
                depth_format,
                self.msaa_samples,
            )?);
        }

        // Recreate offscreen images + framebuffers.
        let mut offscreen_images = Vec::with_capacity(swapchain_images.len());
        for _ in 0..swapchain_images.len() {
            let img = GpuImage::color_attachment(
                &self.device,
                &self.alloc,
                swapchain_extent,
                self.scene_color_format,
                "offscreen",
            )?;
            let cmd_init = begin_one_time(&self.device, self.command_pool)?;
            transition_image_layout(
                &self.device,
                cmd_init,
                img.image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageAspectFlags::COLOR,
                1,
                1,
            );
            end_and_submit(
                &self.device,
                self.command_pool,
                self.graphics_queue,
                cmd_init,
            )?;
            offscreen_images.push(img);
        }
        let offscreen_framebuffers = if self.msaa_samples != vk::SampleCountFlags::TYPE_1 {
            let msaa_c = self.msaa_color.as_ref().unwrap();
            let msaa_d = self.msaa_depth.as_ref().unwrap();
            let depth_resolve_active = self.depth_resolve_active;
            offscreen_images
                .iter()
                .map(|img| {
                    if depth_resolve_active {
                        create_framebuffer_with(
                            &self.device,
                            self.render_pass,
                            &[msaa_c.view, msaa_d.view, img.view, depth.view],
                            swapchain_extent,
                        )
                    } else {
                        create_framebuffer_with(
                            &self.device,
                            self.render_pass,
                            &[msaa_c.view, msaa_d.view, img.view],
                            swapchain_extent,
                        )
                    }
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            offscreen_images
                .iter()
                .map(|img| {
                    create_framebuffer_with(
                        &self.device,
                        self.render_pass,
                        &[img.view, depth.view],
                        swapchain_extent,
                    )
                })
                .collect::<Result<Vec<_>>>()?
        };

        // Recreate the scene_opaque copy images at the new extent (same
        // initial SHADER_READ_ONLY transition as the constructor).
        let scene_opaque_color = GpuImage::scene_opaque(
            &self.device,
            &self.alloc,
            swapchain_extent,
            self.scene_color_format,
            "scene_opaque_color",
        )?;
        let scene_opaque_depth = GpuImage::scene_opaque_depth(
            &self.device,
            &self.alloc,
            swapchain_extent,
            depth_format,
            "scene_opaque_depth",
        )?;
        {
            let cmd_init = begin_one_time(&self.device, self.command_pool)?;
            transition_image_layout(
                &self.device,
                cmd_init,
                scene_opaque_color.image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageAspectFlags::COLOR,
                1,
                1,
            );
            transition_image_layout(
                &self.device,
                cmd_init,
                scene_opaque_depth.image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageAspectFlags::DEPTH,
                1,
                1,
            );
            end_and_submit(
                &self.device,
                self.command_pool,
                self.graphics_queue,
                cmd_init,
            )?;
        }
        self.scene_opaque_color = scene_opaque_color;
        self.scene_opaque_depth = scene_opaque_depth;

        // Recreate the Hi-Z depth pyramid for the new extent and re-point the
        // GPU-driven cull shader at it.
        if let Some(mut old) = self.hiz.take() {
            old.destroy(&self.device, &self.alloc);
        }
        let h = hiz::HiZ::new(
            &self.device,
            &self.alloc,
            self.command_pool,
            self.graphics_queue,
            swapchain_extent,
            self.scene_opaque_depth.view,
            self.scene_depth_sampler,
        )?;
        {
            let mut params = h.params();
            if !self.config.occlusion_culling {
                params[2] = 0.0;
            }
            self.gpu_driven
                .update_hiz(&self.device, h.sampled_view(), h.sampler(), params);
        }
        self.hiz = Some(h);

        // Recreate the transparent pass framebuffers against the new
        // offscreen images (they referenced the destroyed ones before).
        // Transparent pass is always single-sample (MSAA=1) — see comment
        // in Renderer::new() for rationale.
        self.transparent_framebuffers = offscreen_images
            .iter()
            .map(|img| {
                create_framebuffer_with(
                    &self.device,
                    self.transparent_render_pass,
                    &[img.view, depth.view],
                    swapchain_extent,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        // Recreate post framebuffers (one per swapchain image view).
        let post_framebuffers = swapchain_image_views
            .iter()
            .map(|&view| {
                create_framebuffer_with(
                    &self.device,
                    self.post_render_pass,
                    &[view],
                    swapchain_extent,
                )
            })
            .collect::<Result<Vec<_>>>()?;

        self.swapchain = swapchain;
        self.swapchain_images = swapchain_images;
        self.swapchain_image_views = swapchain_image_views;
        self.swapchain_format = swapchain_format;
        self.swapchain_extent = swapchain_extent;
        // Resize hook: depth.view changed; re-write every per-frame
        // particle depth descriptor so `subpassLoad(depth_input)` reads
        // from the just-recreated view. Capture the view BEFORE moving
        // `depth` into `self.depth`.
        // With MSAA the particle subpass reads the multisampled depth.
        let particle_depth_view = if self.msaa_samples != vk::SampleCountFlags::TYPE_1 {
            self.msaa_depth.as_ref().unwrap().view
        } else {
            depth.view
        };
        self.depth = Some(depth);
        for &set in &self.particle_depth_descriptor_sets {
            pipeline::update_particle_descriptor_set(&self.device, set, particle_depth_view);
        }
        self.offscreen_images = offscreen_images;
        self.offscreen_framebuffers = offscreen_framebuffers;
        self.post_framebuffers = post_framebuffers;

        // Re-write the descriptors that referenced the recreated images:
        //   - chunk sets: bindings 6/7 (scene_opaque color+depth copies)
        //   - post sets: binding 0 (offscreen color), binding 1 (depth)
        // Previously neither was refreshed on resize, so the first resized
        // frame sampled destroyed image views.
        for frame in self.frames.iter() {
            pipeline::update_scene_copy_descriptors(
                &self.device,
                frame.descriptor_set,
                self.scene_opaque_color.view,
                self.scene_opaque_sampler,
                self.scene_opaque_depth.view,
                self.scene_depth_sampler,
            );
        }
        {
            let depth_view = self.depth.as_ref().unwrap().view;
            for (i, &set) in self.post_descriptor_sets.iter().enumerate() {
                let color_info = vk::DescriptorImageInfo::default()
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .image_view(self.offscreen_images[i].view)
                    .sampler(self.post_sampler);
                let depth_info = vk::DescriptorImageInfo::default()
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .image_view(depth_view)
                    .sampler(self.depth_sampler);
                let color_infos = [color_info];
                let depth_infos = [depth_info];
                let writes = [
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&color_infos),
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&depth_infos),
                ];
                unsafe { self.device.update_descriptor_sets(&writes, &[]) };
            }
        }
        Ok(())
    }

    /// Record UI draw commands into `cmd`. Must be called inside the render pass
    /// (after the chunk pass). Uploads vertices to the persistent host-visible
    /// buffer, binds the UI pipeline, and draws.
    /// Upload UI vertex/index data to the persistent mapped buffers. Call before
    /// the render pass begins. Returns the index count to draw, or 0 if skipped.
    fn upload_ui(&mut self, ui: &UiDrawData) -> u32 {
        let vbytes = bytemuck::cast_slice(&ui.vertices);
        let ibytes = bytemuck::cast_slice(&ui.indices);
        {
            let vslice = match self.ui_vbo.mapped_slice_mut() {
                Ok(s) => s,
                Err(e) => {
                    log::error!("ui vbo map: {e}");
                    return 0;
                }
            };
            if vbytes.len() > vslice.len() {
                log::warn!(
                    "UI vertices {} exceed buffer {}",
                    vbytes.len(),
                    vslice.len()
                );
                return 0;
            }
            vslice[..vbytes.len()].copy_from_slice(vbytes);
        }
        if let Err(e) = self.ui_vbo.flush_whole(&self.device) {
            log::warn!("ui_vbo flush failed: {e}");
        }
        {
            let islice = match self.ui_ibo.mapped_slice_mut() {
                Ok(s) => s,
                Err(e) => {
                    log::error!("ui ibo map: {e}");
                    return 0;
                }
            };
            if ibytes.len() > islice.len() {
                log::warn!("UI indices {} exceed buffer {}", ibytes.len(), islice.len());
                return 0;
            }
            islice[..ibytes.len()].copy_from_slice(ibytes);
        }
        if let Err(e) = self.ui_ibo.flush_whole(&self.device) {
            log::warn!("ui_ibo flush failed: {e}");
        }
        ui.indices.len() as u32
    }

    /// Record UI draw commands into `cmd`. Must be called inside the render pass.
    fn record_ui(&self, device: &ash::Device, cmd: vk::CommandBuffer, index_count: u32) {
        let ui_viewport = vk::Viewport::default()
            .x(0.0)
            .y(0.0)
            .width(self.swapchain_extent.width as f32)
            .height(self.swapchain_extent.height as f32)
            .min_depth(0.0)
            .max_depth(1.0);
        let ui_scissor = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: self.swapchain_extent,
        };
        let push = [
            self.swapchain_extent.width as f32,
            self.swapchain_extent.height as f32,
        ];
        let ui_desc_sets = [self.ui_descriptor_set];
        let vbo = [self.ui_vbo.buffer];

        unsafe {
            device.cmd_set_viewport(cmd, 0, &[ui_viewport]);
            device.cmd_set_scissor(cmd, 0, &[ui_scissor]);
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.ui_pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.ui_pipeline_layout,
                0,
                &ui_desc_sets,
                &[],
            );
            device.cmd_push_constants(
                cmd,
                self.ui_pipeline_layout,
                vk::ShaderStageFlags::VERTEX,
                0,
                bytemuck::bytes_of(&push),
            );
            device.cmd_bind_vertex_buffers(cmd, 0, &vbo, &[0]);
            device.cmd_bind_index_buffer(cmd, self.ui_ibo.buffer, 0, vk::IndexType::UINT32);
            device.cmd_draw_indexed(cmd, index_count, 1, 0, 0, 0);
        }
    }
    /// Slice 2 helper: copy the just-rendered main-pass color into the
    /// `scene_opaque_color` sidecar that `TRANSLUCENT_ABSORB` reads via
    /// descriptor binding 6.
    fn record_scene_opaque_copy(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        image_index: u32,
    ) {
        let offscreen = &self.offscreen_images[image_index as usize];
        let extent3d = vk::Extent3D {
            width: self.swapchain_extent.width,
            height: self.swapchain_extent.height,
            depth: 1,
        };
        unsafe {
            crate::texture::transition_image_layout(
                device,
                cmd,
                offscreen.image,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageAspectFlags::COLOR,
                1,
                1,
            );
            crate::texture::transition_image_layout(
                device,
                cmd,
                self.scene_opaque_color.image,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageAspectFlags::COLOR,
                1,
                1,
            );
            let copy = vk::ImageCopy::default()
                .src_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .src_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                .dst_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .dst_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                .extent(extent3d);
            device.cmd_copy_image(
                cmd,
                offscreen.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                self.scene_opaque_color.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[copy],
            );
            crate::texture::transition_image_layout(
                device,
                cmd,
                self.scene_opaque_color.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageAspectFlags::COLOR,
                1,
                1,
            );
            crate::texture::transition_image_layout(
                device,
                cmd,
                offscreen.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageAspectFlags::COLOR,
                1,
                1,
            );
        }

        // ── Depth copy (SSR scene depth, binding 7) ──
        // The single-sample `depth` image holds the scene depth at this point:
        // without MSAA it was the main pass's depth attachment; with MSAA the
        // render pass resolved the multisampled depth into it
        // (`VkSubpassDescriptionDepthStencilResolve`). Copy it texel-for-texel
        // into `scene_opaque_depth` and leave both images in the layouts their
        // other consumers expect (`depth` back to DEPTH_STENCIL_ATTACHMENT so
        // the later SSAO transition stays valid; the copy target to
        // SHADER_READ_ONLY for the transparent pass).
        if self.ssr_depth_valid {
            if let Some(ref depth_img) = self.depth {
                unsafe {
                    crate::texture::transition_image_layout(
                        device,
                        cmd,
                        depth_img.image,
                        vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::ImageAspectFlags::DEPTH,
                        1,
                        1,
                    );
                    crate::texture::transition_image_layout(
                        device,
                        cmd,
                        self.scene_opaque_depth.image,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageAspectFlags::DEPTH,
                        1,
                        1,
                    );
                    let depth_copy = vk::ImageCopy::default()
                        .src_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::DEPTH,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .src_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                        .dst_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::DEPTH,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .dst_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                        .extent(extent3d);
                    device.cmd_copy_image(
                        cmd,
                        depth_img.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        self.scene_opaque_depth.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[depth_copy],
                    );
                    crate::texture::transition_image_layout(
                        device,
                        cmd,
                        self.scene_opaque_depth.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::ImageAspectFlags::DEPTH,
                        1,
                        1,
                    );
                    crate::texture::transition_image_layout(
                        device,
                        cmd,
                        depth_img.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                        vk::ImageAspectFlags::DEPTH,
                        1,
                        1,
                    );
                }
            }
        }
    }

    /// Slice 2 helper: the second render pass that LOADS color/depth from
    /// `offscreen_images[image_index]`, binds `transparent_pipeline` and the
    /// shared chunk descriptor set (binding 6 = scene_opaque sampler), draws
    /// the GPU-driven transparent slots, then ends.
    #[allow(clippy::too_many_arguments)]
    fn record_transparent_pass(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        image_index: u32,
        vp_cols: &[f32],
        game_time: f32,
        water_time: f32,
        ui_index_count: u32,
        descriptor_set: vk::DescriptorSet,
        tile_remap_descriptor_set: vk::DescriptorSet,
        transparent_end_timestamp_query: Option<u32>,
        ui_end_timestamp_query: Option<u32>,
    ) {
        let gpu_transparent = self.gpu_driven.transparent_slots();
        if ui_index_count == 0 && gpu_transparent == 0 {
            // No transparent draws this frame. Both bracketing timestamps
            // (4: transparent_end, 5: ui_end) must still be written — the
            // per-frame pool slots were reset at the top of draw_frame, and
            // an unwritten slot reads back as 0, which would make the
            // t[5]-t[4] GpuTimings subtraction go negative.
            unsafe {
                for q in [transparent_end_timestamp_query, ui_end_timestamp_query]
                    .into_iter()
                    .flatten()
                {
                    device.cmd_write_timestamp(
                        cmd,
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        self.query_pool,
                        q,
                    );
                }
            }
            // The scene_opaque copy restored
            // the offscreen image to COLOR_ATTACHMENT_OPTIMAL in anticipation
            // of this pass; since the pass won't run (its resolve attachment
            // final layout would have produced SHADER_READ_ONLY_OPTIMAL),
            // transition explicitly so the post pass samples a valid layout.
            let offscreen = &self.offscreen_images[image_index as usize];
            crate::texture::transition_image_layout(
                device,
                cmd,
                offscreen.image,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageAspectFlags::COLOR,
                1,
                1,
            );
            return;
        }
        let clear_values = [vk::ClearValue {
            color: vk::ClearColorValue { float32: [0.0; 4] },
        }];
        let rp_begin = vk::RenderPassBeginInfo::default()
            .render_pass(self.transparent_render_pass)
            .framebuffer(self.transparent_framebuffers[image_index as usize])
            .render_area(vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent: self.swapchain_extent,
            })
            .clear_values(&clear_values);

        // NEGATIVE-height viewport (y = H, height = -H) — the same Y-flip
        // convention every other pass in this renderer uses (see the sky pass,
        // whose viewport the opaque chunk draws inherit). The previous
        // positive-height viewport rendered all transparent geometry
        // vertically mirrored against the projection matrix.
        let vp = vk::Viewport {
            x: 0.0,
            y: self.swapchain_extent.height as f32,
            width: self.swapchain_extent.width as f32,
            height: -(self.swapchain_extent.height as f32),
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let sc = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: self.swapchain_extent,
        };
        unsafe {
            device.cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
            device.cmd_set_viewport(cmd, 0, &[vp]);
            device.cmd_set_scissor(cmd, 0, &[sc]);
            device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.transparent_pipeline,
            );
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline_layout,
                0,
                // Two-set bind: `transparent_pipeline` is created against the
                // chunk material layout (which now has set 1 = tile_remap
                // from cluster A), and `chunk.frag`'s `tile_remap` UBO read
                // would otherwise fail with VUID-08600. Same one-shot bind
                // pattern used in `record_main_pass_setup`.
                &[descriptor_set, tile_remap_descriptor_set],
                &[],
            );
            if gpu_transparent > 0 {
                self.gpu_driven.record_transparent(
                    device,
                    cmd,
                    descriptor_set,
                    vp_cols,
                    game_time,
                    water_time,
                );
            }
            // Timestamp 4: transparent pass end. Written here — after the
            // water/foliage draws, before the UI — because that is where
            // transparent geometry actually renders since it moved out of
            // the main pass.
            if let Some(q) = transparent_end_timestamp_query {
                device.cmd_write_timestamp(
                    cmd,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    self.query_pool,
                    q,
                );
            }
            // UI runs in subpass 1 of the transparent render pass — the final
            // subpass — so it is structurally guaranteed to composite over
            // water, foliage, and every other world pass drawn in subpass 0.
            if ui_index_count > 0 {
                device.cmd_next_subpass(cmd, vk::SubpassContents::INLINE);
                self.record_ui(device, cmd, ui_index_count);
            }
            // Timestamp 5: UI end (≈ the transparent-end timestamp on frames
            // with no UI vertices).
            if let Some(q) = ui_end_timestamp_query {
                device.cmd_write_timestamp(
                    cmd,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    self.query_pool,
                    q,
                );
            }
            device.cmd_end_render_pass(cmd);
        }
    }
}

impl Drop for Renderer {
    fn drop(&mut self) {
        // Wait for the GPU to finish before releasing any resources the
        // in-flight command buffers may still reference.
        if let Err(e) = unsafe { self.device.device_wait_idle() } {
            log::warn!("Renderer::drop: device_wait_idle failed: {e:?}");
        }
        let device = &self.device;

        // Phase-1 GPU-driven pipeline.
        self.gpu_driven.destroy(device, &self.alloc, self.command_pool);
        // Phase-3 Hi-Z depth pyramid.
        if let Some(mut h) = self.hiz.take() {
            h.destroy(device, &self.alloc);
        }

        // Loaded models.
        for model in self.models.drain(..) {
            model.destroy(device, &self.alloc);
        }

        // Per-frame.
        for f in self.frames.drain(..) {
            unsafe {
                device.destroy_semaphore(f.image_available, None);
                device.destroy_fence(f.in_flight_fence, None);
            }
            f.camera_ubo.destroy(device, &self.alloc);
            // Tile-remap UBO was added in cluster A so the chunk pipeline
            // layout has set-1 binding 0 wired up; without this destroy it
            // leaks `FRAMES_IN_FLIGHT` host-visible UBOs (each 1024 B + a
            // GPU allocation) every Renderer::drop.
            f.tile_remap_ubo.destroy(device, &self.alloc);
        }
        // Async-cull semaphores, fence and command pool.
        for semaphore in self.cull_semaphores.drain(..) {
            unsafe { device.destroy_semaphore(semaphore, None) };
        }
        if self.cull_graphics_semaphore != vk::Semaphore::null() {
            unsafe { device.destroy_semaphore(self.cull_graphics_semaphore, None) };
        }
        if self.cull_fence != vk::Fence::null() {
            unsafe { device.destroy_fence(self.cull_fence, None) };
        }
        if self.compute_command_pool != vk::CommandPool::null() {
            unsafe { device.destroy_command_pool(self.compute_command_pool, None) };
        }
        // Presentation semaphores are per swapchain image, so they are not
        // part of a frame slot's cleanup above.
        for semaphore in self.present_semaphores.drain(..) {
            unsafe { device.destroy_semaphore(semaphore, None) };
        }

        // Atlas + fog UBO + UI resources + sky resources.
        self.atlas.destroy_in_place(device, &self.alloc);
        self.fog_ubo.destroy_in_place(device, &self.alloc);
        self.font_texture.destroy_in_place(device, &self.alloc);
        self.ui_atlas_texture.destroy_in_place(device, &self.alloc);
        self.minimap_texture.destroy_in_place(device, &self.alloc);
        self.ui_vbo.destroy_in_place(device, &self.alloc);
        self.ui_ibo.destroy_in_place(device, &self.alloc);
        self.sky_ubo.destroy_in_place(device, &self.alloc);
        // Tile material lookup table (chunk binding 5). Was added in the
        // cluster A fix wave (engine pushes a fresh table each frame via
        // `set_tile_material_table`) but no Drop cleanup — leaked 4 KB
        // host-visible every Renderer::drop.
        self.tile_material_ubo.destroy_in_place(device, &self.alloc);
        self.water_surface_ubo.destroy_in_place(device, &self.alloc);

        // MSAA images.
        if let Some(mut img) = self.msaa_color.take() {
            img.destroy_in_place(device, &self.alloc);
        }
        if let Some(mut img) = self.msaa_depth.take() {
            img.destroy_in_place(device, &self.alloc);
        }

        // Depth attachment (the main render pass's depth image).
        if let Some(mut depth) = self.depth.take() {
            depth.destroy_in_place(device, &self.alloc);
        }

        // Entity pipeline VBO/IBO (shared between world entities and held items).
        self.entity_vbo.destroy_in_place(device, &self.alloc);
        self.entity_ibo.destroy_in_place(device, &self.alloc);

        // Overlay (brush wireframe) VBO.
        self.overlay_vbo.destroy_in_place(device, &self.alloc);

        // Particle instance VBO (the source of the leak shown in the warning).
        self.particle_instance_vbo
            .destroy_in_place(device, &self.alloc);

        // Panorama cubemap image/view/sampler.
        self.panorama.destroy(device, &self.alloc);
        // Placeholder cubemap (only allocated when no `assets/textures/panorama/*.png`
        // files were present this launch). Pre-refactor these four resources
        // lived in `let` locals inside the constructor's else-branch and
        // leaked 3 KB device-local every Renderer::drop.
        if let Some(mut pp) = self.panorama_placeholder.take() {
            pp.destroy(device, &self.alloc);
        }

        // Post-processing pass resources.
        for &fb in &self.post_framebuffers {
            unsafe {
                device.destroy_framebuffer(fb, None);
            }
        }
        self.post_framebuffers.clear();
        unsafe {
            device.destroy_pipeline(self.post_pipeline, None);
            device.destroy_pipeline_layout(self.post_pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.post_descriptor_set_layout, None);
            device.destroy_descriptor_pool(self.post_descriptor_pool, None);
            device.destroy_sampler(self.post_sampler, None);
            device.destroy_sampler(self.depth_sampler, None);
            device.destroy_render_pass(self.post_render_pass, None);
        }

        // Sky + panorama descriptor pool/layout (sets freed with their pools).
        unsafe {
            device.destroy_descriptor_set_layout(self.sky_descriptor_set_layout, None);
            device.destroy_descriptor_pool(self.sky_descriptor_pool, None);
            device.destroy_descriptor_set_layout(self.panorama_descriptor_set_layout, None);
            device.destroy_descriptor_pool(self.panorama_descriptor_pool, None);
        }

        // Ray-traced lighting resources.
        self.voxel_grid.destroy(device, &self.alloc);
        if let Some(mut staging) = self.light_staging.take() {
            staging.destroy_in_place(device, &self.alloc);
        }
        self.raytrace_ubo.destroy_in_place(device, &self.alloc);
        self.block_light_ubo.destroy_in_place(device, &self.alloc);
        self.emissive_lights_ubo.destroy_in_place(device, &self.alloc);

        // Offscreen resources.
        for &fb in &self.offscreen_framebuffers {
            unsafe { device.destroy_framebuffer(fb, None) };
        }
        self.offscreen_framebuffers.clear();
        for img in self.offscreen_images.drain(..) {
            img.destroy(device, &self.alloc);
        }

        unsafe {
            device.destroy_descriptor_pool(self.descriptor_pool, None);
            device.destroy_descriptor_set_layout(self.descriptor_set_layout, None);
            device.destroy_descriptor_set_layout(self.tile_remap_set_layout, None);
            device.destroy_query_pool(self.query_pool, None); /*SLICE2_DROP*/
            // --- Slice 2 cleanup: scene_opaque_color + transparent render pass (framebuffers first, then render_pass, sampler, image) ---
            for fb in self.transparent_framebuffers.drain(..) {
                device.destroy_framebuffer(fb, None);
            }
            device.destroy_render_pass(self.transparent_render_pass, None);
            // The main offscreen render pass was previously left alive at
            // shutdown; its framebuffers are destroyed above.
            device.destroy_render_pass(self.render_pass, None);
            device.destroy_sampler(self.scene_opaque_sampler, None);
            self.scene_opaque_color
                .destroy_in_place(&self.device, &self.alloc);
            // --- Slice 3 (reflections) cleanup ---
            device.destroy_sampler(self.scene_depth_sampler, None);
            self.scene_opaque_depth
                .destroy_in_place(&self.device, &self.alloc);
            self.reflection_ubo
                .destroy_in_place(&self.device, &self.alloc);
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline(self.wireframe_pipeline, None);
            device.destroy_pipeline(self.transparent_pipeline, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_pipeline(self.ui_pipeline, None);
            device.destroy_pipeline_layout(self.ui_pipeline_layout, None);
            device.destroy_descriptor_pool(self.ui_descriptor_pool, None);
            device.destroy_descriptor_set_layout(self.ui_descriptor_set_layout, None);
            device.destroy_pipeline(self.sky_pipeline, None);
            device.destroy_pipeline_layout(self.sky_pipeline_layout, None);
            device.destroy_pipeline(self.panorama_pipeline, None);
            device.destroy_pipeline_layout(self.panorama_pipeline_layout, None);
            device.destroy_pipeline(self.entity_pipeline, None);
            device.destroy_pipeline_layout(self.entity_pipeline_layout, None);
            device.destroy_pipeline(self.entity_held_pipeline, None);
            device.destroy_pipeline(self.overlay_pipeline, None);
            device.destroy_pipeline_layout(self.overlay_pipeline_layout, None);

            // Particle subpass resources.
            // Sets owned by `particle_depth_descriptor_pool` are freed when
            // the pool is destroyed; only the pool + layout + pipeline layout
            // need explicit destroy calls here.
            device.destroy_pipeline(self.particle_pipeline, None);
            device.destroy_pipeline_layout(self.particle_pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.particle_depth_set_layout, None);
            device.destroy_descriptor_pool(self.particle_depth_descriptor_pool, None);
        }

        // Swapchain image views are owned by the swapchain; destroy the views
        // before the swapchain itself. The swapchain was also left alive in
        // older shutdown paths.
        unsafe {
            for view in self.swapchain_image_views.drain(..) {
                device.destroy_image_view(view, None);
            }
            self.swapchain_device
                .destroy_swapchain(self.swapchain, None);
            device.destroy_command_pool(self.command_pool, None);
        }

        // Drop the allocator (frees remaining allocations) BEFORE destroying the device.
        unsafe {
            ManuallyDrop::drop(&mut self.alloc);
        }

        // Device, surface, debug messenger, instance.
        unsafe {
            device.destroy_device(None);
            self.surface_instance.destroy_surface(self.surface, None);
            if let Some(m) = self.debug_messenger.take() {
                let du = ash::ext::debug_utils::Instance::new(&self._entry, &self.instance);
                du.destroy_debug_utils_messenger(m, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

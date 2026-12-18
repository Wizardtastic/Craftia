//! Per-frame engine orchestration: drain the chunk streamer, run the
//! fixed-timestep ECS schedule, update camera + day/night sky, render,
//! handle auto/screenshot capture.

use std::time::Instant;

use crate::edit;
use crate::edit::terrain::TerrainOp;
use crate::{spawn_particles_break, spawn_particles_place, update_particles};
use voxel_core::Point;
use voxel_render::UiDrawData;
use voxel_world::ChunkStreamEvent;

// The world builder and renderer descriptor must agree on the layer count;
// `shaders/chunk.frag` repeats the same constant because it cannot import it.
const _: () = assert!(
    voxel_render::WATER_SURFACE_GRID_LAYERS
        == voxel_world::water::WATER_SURFACE_LAYERS
);

impl crate::EngineApp {
    /// Append the upload entries for `bundle` into the supplied `out` Vec.
    /// Each upload owns its vertex/index bytes via `to_vec()` on a slice
    /// cast from the bundle's POD arrays; this replaces the previous
    /// scratch-then-clone pattern that did two full copies per chunk with
    /// a single allocation. Only called from `frame()` in this module.
    fn extend_uploads(
        out: &mut Vec<voxel_render::ChunkUpload>,
        pos: voxel_core::ChunkPos,
        bundle: &voxel_world::ChunkMeshBundle,
        lod: u32,
    ) {
        Self::extend_uploads_bounded(out, pos, bundle, lod, None);
    }

    fn extend_uploads_bounded(
        out: &mut Vec<voxel_render::ChunkUpload>,
        pos: voxel_core::ChunkPos,
        bundle: &voxel_world::ChunkMeshBundle,
        lod: u32,
        bounds: Option<([f32; 3], [f32; 3])>,
    ) {
        if !bundle.opaque.is_empty() {
            out.push(voxel_render::ChunkUpload {
                pos,
                pass: voxel_render::MeshPass::Opaque,
                lod,
                vertices: bytemuck::cast_slice(&bundle.opaque.vertices).to_vec(),
                indices: bytemuck::cast_slice(&bundle.opaque.indices).to_vec(),
                index_count: bundle.opaque.indices.len() as u32,
                bounds,
            });
        }
        if !bundle.transparent.is_empty() {
            out.push(voxel_render::ChunkUpload {
                pos,
                pass: voxel_render::MeshPass::Transparent,
                lod,
                vertices: bytemuck::cast_slice(&bundle.transparent.vertices).to_vec(),
                indices: bytemuck::cast_slice(&bundle.transparent.indices).to_vec(),
                index_count: bundle.transparent.indices.len() as u32,
                bounds,
            });
        }
    }

    /// Run one render frame: drain hot-reload + streamer events, upload meshes,
    /// run the fixed-timestep sim, then render + present.
    pub(crate) fn frame(&mut self) {
        // ---- Hot-reload drain (runs before any GPU work so that atlas /
        // shader / config reloads produce a result on the very next frame). --
        // Non-blocking: we want the frame loop to keep ticking when no event
        // arrives. The watcher thread is the producer; the engine owns the
        // receiver exclusively through `self.hot_reload`.
        let mut pending_render_radius: Option<i32> = None;
        let mut pending_lod_radius: Option<i32> = None;
        if let Some(watcher) = self.hot_reload.as_mut() {
            // Drain up to N events per frame so a burst of saves doesn't
            // block the frame loop forever.
            const MAX_EVENTS_PER_FRAME: usize = 32;
            for _ in 0..MAX_EVENTS_PER_FRAME {
                let Some(event) = watcher.receiver.try_recv().ok() else {
                    break;
                };
                match event {
                    voxel_render::HotReloadEvent::ShaderChanged(name) => {
                        if let Some(r) = self.render.renderer.as_mut() {
                            match r.reload_shader(&name) {
                                Ok(()) => {
                                    self.gameplay
                                        .chat
                                        .push_message(format!("[shader] reloaded {name}"));
                                }
                                Err(e) => {
                                    log::warn!("reload_shader({name}): {e}");
                                    self.gameplay
                                        .chat
                                        .push_message(format!("[shader] {name}: {e}"));
                                }
                            }
                        }
                    }
                    voxel_render::HotReloadEvent::TextureAtlasChanged
                    | voxel_render::HotReloadEvent::TexturePackChanged => {
                        if let Some(r) = self.render.renderer.as_mut() {
                            match r.reload_atlas() {
                                Ok(()) => {
                                    // Sync pack info from renderer to engine UI manager.
                                    self.texture_pack_manager.loaded_packs = r
                                        .pack_infos()
                                        .iter()
                                        .map(|p| crate::TexturePackInfo {
                                            name: p.name.clone(),
                                            description: p.description.clone(),
                                            version: p.version.clone(),
                                            author: p.author.clone(),
                                            tile_count: p.tile_count,
                                            animation_count: p.animation_count,
                                            enabled: p.enabled,
                                        })
                                        .collect();
                                    self.gameplay.chat.push_message("[atlas] reloaded".into());
                                }
                                Err(e) => {
                                    log::warn!("reload_atlas: {e}");
                                    self.gameplay.chat.push_message(format!("[atlas] {e}"));
                                }
                            }
                        }
                    }
                    voxel_render::HotReloadEvent::ConfigChanged => {
                        // Re-read the on-disk config and reconcile into the
                        // live engine config + the chunk streamer. We split
                        // fields by what can actually hot-swap at runtime:
                        //
                        //   * live-applied: renderer fog/textures/shader_dir,
                        //     chunk streamer load_radius, player movement
                        //     values, keybinds (input system reads live).
                        //   * mirror-only + warn: unload_radius (worker holds
                        //     the initial StreamConfig in its closure),
                        //     world day_length, world seed (terrain regen
                        //     requires restart).
                        let path = self.config.config_path.clone();
                        let text = match std::fs::read_to_string(&path) {
                            Ok(t) => t,
                            Err(e) => {
                                log::warn!("config reload: read {path:?} failed: {e}");
                                continue;
                            }
                        };
                        let new_settings =
                            match toml::from_str::<crate::settings::GameSettings>(&text) {
                                Ok(s) => s,
                                Err(e) => {
                                    log::warn!("config reload: parse {path:?} failed: {e}");
                                    self.gameplay
                                        .chat
                                        .push_message("[config] parse error".to_string());
                                    continue;
                                }
                            };

                        // 1) Renderer-side hot-swap. Any
                        //    warnings the renderer logs (vsync / validation
                        //    are log-only) are silently absorbed. We skip the
                        //    whole swap when `RendererConfig` didn't change,
                        //    so noisy TOML saves (comment-only edits, format
                        //    changes) don't churn the GPU.
                        let new_rc = new_settings.to_renderer_config();
                        if new_rc != self.config.render {
                            if let Some(r) = self.render.renderer.as_mut() {
                                match r.reload_config(&new_rc) {
                                    Ok(()) => {
                                        // Mirror the renderer-eligible fields so
                                        // subsequent runtime decisions stay
                                        // aligned with what's actually on the GPU.
                                        self.config.render = new_rc.clone();
                                        self.gameplay
                                            .chat
                                            .push_message("[config] renderer reloaded".into());
                                    }
                                    Err(e) => {
                                        log::warn!("reload_config: {e}");
                                        self.gameplay.chat.push_message(format!("[config] {e}"));
                                    }
                                }
                            } else {
                                // No renderer yet (pre-resumed); still mirror so
                                // the config survives a later build.
                                self.config.render = new_rc.clone();
                            }
                        }

                        // 2) World section: gated on whole-struct inequality
                        //    via `WorldSettings`'s `PartialEq` derive. Inside
                        //    the gate we still take per-field actions:
                        //    load_radius hot-swaps via the streamer's
                        //    Cmd::LoadRadius channel; unload_radius /
                        //    day_length / seed need a worker or world-regen
                        //    restart. We capture old values from
                        //    `self.config.world` (canonical mirror) and
                        //    keep the older per-field mirrors in sync so
                        //    downstream code that reads them continues to
                        //    work. `self.config.seed` is intentionally NOT
                        //    mirrored — a worker holds the original startup
                        //    seed for terrain generation.
                        if new_settings.world != self.config.world {
                            let new_load = new_settings.world.load_radius.max(0) as u32;
                            let old_load = self.config.world.load_radius.max(0) as u32;
                            let old_unload = self.config.world.unload_radius;
                            let old_day_length = self.config.world.day_length;
                            let old_seed = self.config.world.seed;

                            self.config.world = new_settings.world.clone();
                            self.config.stream.load_radius = new_settings.world.load_radius;
                            self.config.stream.unload_radius = new_settings.world.unload_radius;
                            self.config.day_length = new_settings.world.day_length;

                            // Apply the reloaded radii through the same path
                            // as the sliders so fog, culling and streaming all
                            // stay in sync.
                            pending_render_radius = Some(new_load as i32);
                            pending_lod_radius = Some(new_settings.world.lod_radius);

                            if new_load != old_load {
                                if let Some(streamer) = &self.world_state.streamer {
                                    streamer.set_load_radius(new_load);
                                    log::info!(
                                        "config reload: load_radius {old_load} -> {new_load}"
                                    );
                                    self.gameplay.chat.push_message(format!(
                                        "[config] load_radius -> {new_load}"
                                    ));
                                }
                            }
                            if new_settings.world.unload_radius != old_unload {
                                log::info!(
                                    "config reload: unload_radius mirrored ({old_unload} -> {}); worker holds initial value, restart to apply",
                                    new_settings.world.unload_radius
                                );
                                self.gameplay.chat.push_message(format!(
                                    "[config] unload_radius = {} (needs restart)",
                                    new_settings.world.unload_radius
                                ));
                            }
                            if (new_settings.world.day_length - old_day_length).abs() > f64::EPSILON
                            {
                                log::info!(
                                    "config reload: day_length mirrored; restart to rescale the in-flight day cycle"
                                );
                                self.gameplay
                                    .chat
                                    .push_message("[config] day_length needs restart".into());
                            }
                            if new_settings.world.seed != old_seed {
                                log::info!(
                                    "config reload: seed changed; restart to regenerate terrain"
                                );
                                self.gameplay
                                    .chat
                                    .push_message("[config] seed needs restart".into());
                            }
                        }

                        // 3) Mirror player + keybinds. The movement and
                        //    input systems read through `self.config` so the
                        //    next frame picks them up. We compare via the
                        //    PartialEq derives on `PlayerConfig` /
                        //    `KeybindSettings` and skip the mirror (and chat
                        //    message) when nothing actually changed.
                        let new_player = new_settings.to_player_config();
                        let player_changed = new_player != self.config.player;
                        if player_changed {
                            self.config.player = new_player;
                        }
                        let keybinds_changed = new_settings.keys != self.config.keybinds;
                        if keybinds_changed {
                            self.config.keybinds = new_settings.keys.clone();
                        }
                        if player_changed || keybinds_changed {
                            self.gameplay
                                .chat
                                .push_message("[config] player + keybinds mirrored".into());
                        }
                    }
                }
            }
        }

        // Apply radius changes after the watcher borrow ends so the streamer
        // and renderer can be updated through `&mut self`.
        if let Some(base) = pending_render_radius {
            self.set_render_distance_base(base);
        }
        if let Some(lod) = pending_lod_radius {
            self.set_lod_radius(lod);
        }

        // Process queued audio events.
        self.audio.process_events();

        // Drain streamer events and sync GPU buffers. The `uploads` Vec is
        // allocated per-frame because `Renderer::upload_chunks` takes
        // ownership of the outer Vec. Full Phase 4 #12 reuse (a persistent
        // outer Vec whose capacity survives across frames) requires
        // `upload_chunks` to accept `&mut Vec<ChunkUpload>` + drain; until
        // then we allocate locally and let the renderer consume it.
        // Wall-clock ms spent polling streamer events + uploading chunk
        // meshes this frame, reported in the telemetry dashboard.
        let mut chunk_upload_ms = 0.0f32;
        if let Some(streamer) = &self.world_state.streamer {
            let upload_t0 = Instant::now();
            let events = streamer.poll_events();
            let mut uploads = Vec::new();
            for ev in events {
                match ev {
                    ChunkStreamEvent::MeshReady { pos, bundle } => {
                        // A mesh event can arrive after its chunk was unloaded
                        // (the worker queues the event before the main thread
                        // observes the unload). Uploading it would resurrect
                        // the chunk as a ghost with no streamer state, so drop
                        // stale results instead.
                        if self.world_state.world.is_chunk_loaded(pos) {
                            if bundle.is_empty() {
                                // Empty/enclosed chunks used to keep their old
                                // geometry because uploads with zero bytes were
                                // filtered. Clear any prior mesh explicitly.
                                if let Some(r) = self.render.renderer.as_mut() {
                                    r.remove_chunk(pos);
                                }
                            } else {
                                Self::extend_uploads(&mut uploads, pos, &bundle, 0);
                            }
                            // Keep the ray-tracing voxel grid in sync with
                            // edits: every remesh re-uploads the chunk's IDs.
                            let voxels = self.world_state.world.gpu_light_voxels(pos);
                            if let (Some(voxels), Some(r)) =
                                (voxels, self.render.renderer.as_mut())
                            {
                                r.queue_light_chunk(
                                    voxel_core::math::chunk_origin(pos),
                                    &voxels,
                                );
                            }
                        }
                    }
                    ChunkStreamEvent::MeshLodReady { pos, bundle } => {
                        if self.world_state.world.is_chunk_loaded(pos) {
                            Self::extend_uploads(&mut uploads, pos, &bundle, 1);
                        }
                    }
                    ChunkStreamEvent::FarLodReady {
                        key,
                        bundle,
                        bounds_min,
                        bounds_max,
                    } => {
                        let pos = voxel_world::far_tile_chunk_pos(key);
                        Self::extend_uploads_bounded(
                            &mut uploads,
                            pos,
                            &bundle,
                            1,
                            Some((bounds_min, bounds_max)),
                        );
                    }
                    ChunkStreamEvent::FarLodUnloaded { key } => {
                        if let Some(r) = self.render.renderer.as_mut() {
                            r.remove_chunk(voxel_world::far_tile_chunk_pos(key));
                        }
                    }
                    ChunkStreamEvent::Unloaded(pos) => {
                        if let Some(r) = self.render.renderer.as_mut() {
                            r.remove_chunk(pos);
                            r.clear_light_chunk(voxel_core::math::chunk_origin(pos));
                        }
                    }
                    ChunkStreamEvent::Generated(_) => {}
                    ChunkStreamEvent::GpuMeshReady { pos, voxels } => {
                        // Mesh LOD 0 (full 16³) and LOD 1 (2x downsample) for
                        // both passes so the cull shader can switch LOD by
                        // camera distance. Must stay in sync with `MAX_LODS`
                        // in renderer/indirect.rs. Jobs are only *queued* here;
                        // `drain_gpu_meshes` below runs them asynchronously.
                        const GPU_LODS: u32 = 2;
                        if let Some(r) = self.render.renderer.as_mut() {
                            for lod in 0..GPU_LODS {
                                r.enqueue_chunk_gpu_mesh(
                                    pos,
                                    voxel_render::MeshPass::Opaque,
                                    voxels.clone(),
                                    lod,
                                );
                                r.enqueue_chunk_gpu_mesh(
                                    pos,
                                    voxel_render::MeshPass::Transparent,
                                    voxels.clone(),
                                    lod,
                                );
                            }
                        }
                    }
                }
            }
            if !uploads.is_empty() {
                if let Some(r) = self.render.renderer.as_mut() {
                    r.upload_chunks(uploads);
                }
            }
            chunk_upload_ms = upload_t0.elapsed().as_secs_f32() * 1000.0;
        }

        // Drive the deferred GPU-mesh pipeline (Phase 2). Queued jobs are
        // processed asynchronously — the fence is polled, never waited on — so
        // a burst of distant chunks streaming in doesn't stall the render
        // thread on GPU round-trips.
        if let Some(r) = self.render.renderer.as_mut() {
            r.drain_gpu_meshes();
        }

        // Fixed-timestep simulation.
        let now = Instant::now();
        let frame_dt = now.duration_since(self.input.last_time).as_secs_f64();
        self.input.last_time = now;
        self.input.frame_time = frame_dt;
        self.gameplay.console.tick_cursor(frame_dt);

        // Accumulate play time while in Playing state.
        if self.gameplay.game_state == crate::GameState::Playing {
            self.gameplay.play_time_accumulator += frame_dt;
        }

        // Rotate panorama on title screen (~0.5 deg/frame ΓåÆ full rotation in ~90s).
        if matches!(
            self.gameplay.game_state,
            crate::GameState::TitleScreen | crate::GameState::WorldSelect
        ) {
            self.gameplay.panorama_rotation += 0.00873; // ~0.5 degrees in radians
        }

        // Wait for the player's chunk to load before running physics, so the
        // player doesn't fall through unloaded terrain. Once the first chunk
        // arrives, snap the player to the surface.
        if !self.input.spawned {
            let p = self
                .simulation
                .player_pos()
                .unwrap_or(self.gameplay.spawn_pos);
            if self.world_state.world.is_block_loaded(
                p.x.floor() as i32,
                p.y.floor() as i32,
                p.z.floor() as i32,
            ) {
                // Find the surface: scan down from current Y for the first solid.
                let mut surface_y = p.y.floor() as i32;
                for y in ((p.y.floor() as i32 - 20).max(1)..=p.y.floor() as i32 + 5).rev() {
                    if self
                        .world_state
                        .world
                        .is_solid(p.x.floor() as i32, y, p.z.floor() as i32)
                    {
                        surface_y = y;
                        break;
                    }
                }
                // Place the player standing on the surface.
                let new_pos =
                    glam::Vec3::new(p.x, surface_y as f32 + 1.0 + voxel_game::PLAYER_HALF.y, p.z);
                self.simulation.set_player_pos(new_pos);
                self.input.spawned = true;
                log::info!(
                    "spawn ready: player at ({:.1}, {:.1}, {:.1}), surface_y={}",
                    new_pos.x,
                    new_pos.y,
                    new_pos.z,
                    surface_y
                );
                // Auto-capture runs skip the title screen so verification
                // screenshots show actual gameplay (terrain, water) instead
                // of the main menu.
                if self.config.capture_after_frames.is_some()
                    && self.gameplay.game_state == crate::GameState::TitleScreen
                {
                    self.enter_playing();
                    // Optional camera override (--campos/--camrot): teleport
                    // the player, enable flying (no falling), and point the
                    // camera for a deterministic verification shot. Applied
                    // once, right after spawn, so chunks stream around the
                    // override position before the capture frame fires.
                    if let Some(p) = self.config.capture_cam_pos {
                        let pos = glam::Vec3::new(p[0], p[1], p[2]);
                        self.simulation.set_player_pos(pos);
                        // Survival does not allow flight, which previously let
                        // the verification camera fall to the water surface
                        // (and made "above water" shots impossible).
                        self.simulation
                            .set_player_game_mode(voxel_game::GameMode::Creative);
                        self.simulation.set_player_flying(true);
                        if let Some((yaw, pitch)) = self.config.capture_cam_rot {
                            // `update_camera_from_transform` rebuilds the camera
                            // yaw/pitch from the player transform every frame,
                            // so writing only CameraResource here was silently
                            // ignored. Rotate the player too.
                            if let Some(entity) = self.simulation.player_entity() {
                                if let Some(t) = self
                                    .simulation
                                    .ecs_world_mut()
                                    .get_mut::<voxel_game::Transform>(entity)
                                {
                                    t.rot = glam::Quat::from_euler(
                                        glam::EulerRot::YXZ,
                                        yaw,
                                        pitch,
                                        0.0,
                                    );
                                }
                            }
                            if let Some(mut cam) = self.simulation.player_camera() {
                                cam.pos = pos + glam::Vec3::new(0.0, voxel_game::EYE_HEIGHT, 0.0);
                                cam.yaw = yaw;
                                cam.pitch = pitch;
                                self.simulation.set_player_camera(cam);
                            }
                        }
                    }
                }
            }
            // Chunk not loaded yet: fall through and skip the entire
            // simulation block (rendering still happens). The fixed-step
            // accumulator lives on `Simulation` and is only updated when
            // we actually call `tick_fixed`, so the wall-clock gap is
            // simply discarded rather than unleashing a catch-up burst
            // once the chunk finally arrives.
        }

        // Consume clicks once per frame.
        let mut clicks = self.input.input.take_clicks();

        // Handle block picker clicks.
        if self.gameplay.block_picker_open && clicks.left {
            self.handle_block_picker_click();
            clicks.left = false;
            clicks.right = false;
        }

        // Handle survival inventory screen clicks (both buttons; right-click
        // picks up half / places one). Shift state decides quick-move.
        if self.gameplay.inventory_open && (clicks.left || clicks.right) {
            let shift = self.input.input.shift_held;
            self.handle_inventory_click(clicks.left, clicks.right, shift);
            clicks.left = false;
            clicks.right = false;
        }

        // Handle ECS inspector clicks (left = pin the row under cursor).
        if self.gameplay.ecs_inspector && clicks.left {
            self.handle_ecs_inspector_click();
            clicks.left = false;
            clicks.right = false;
        }

        // Handle pause-menu clicks (only in PauseMenu state).
        if self.gameplay.game_state == crate::GameState::PauseMenu && clicks.left {
            self.handle_pause_click();
            clicks.left = false;
            clicks.right = false;
        }

        // Handle death screen clicks (when playing and player is dead).
        if self.gameplay.game_state == crate::GameState::Playing && clicks.left {
            let is_dead = self
                .simulation
                .ecs_world()
                .resource::<voxel_game::PlayerEntity>()
                .and_then(|p| p.0)
                .and_then(|e| self.simulation.ecs_world().get::<voxel_game::Health>(e))
                .map(|h| h.dead)
                .unwrap_or(false);
            if is_dead {
                self.handle_death_screen_click();
                clicks.left = false;
                clicks.right = false;
            }
        }

        // Handle title screen clicks.
        if self.gameplay.game_state == crate::GameState::TitleScreen && clicks.left {
            self.handle_title_click();
            clicks.left = false;
            clicks.right = false;
        }

        // Handle world select clicks.
        if self.gameplay.game_state == crate::GameState::WorldSelect && clicks.left {
            self.handle_world_select_click();
            clicks.left = false;
            clicks.right = false;
        }

        // Handle settings menu clicks.
        if self.gameplay.game_state == crate::GameState::SettingsMenu && clicks.left {
            self.handle_settings_click();
            clicks.left = false;
            clicks.right = false;
        }

        // Update slider dragging each frame while mouse is held.
        if self.gameplay.game_state == crate::GameState::SettingsMenu {
            self.update_settings_slider_drag();
        }

        // Run simulation only when playing AND the spawn chunk has
        // loaded. `Simulation::tick_fixed` returns the union of chunks
        // whose blocks changed during the water tick; we hand those to
        // the streamer for remeshing.
        let water_affected =
            if self.gameplay.game_state == crate::GameState::Playing && self.input.spawned {
                // Check if player is dead — if so, skip input and unlock cursor.
                let is_dead = self
                    .simulation
                    .ecs_world()
                    .resource::<voxel_game::PlayerEntity>()
                    .and_then(|p| p.0)
                    .and_then(|e| self.simulation.ecs_world().get::<voxel_game::Health>(e))
                    .map(|h| h.dead)
                    .unwrap_or(false);

                if is_dead {
                    // Unlock cursor on first detection of death.
                    if self.input.cursor_locked {
                        self.unlock_cursor();
                    }
                    // Don't pass any movement input while dead.
                    let snap = voxel_game::InputSnapshot::default();
                    self.simulation.set_player_input(snap);
                    // Still tick so systems like regen can run (but movement is zeroed).

                    self.simulation.tick_fixed(frame_dt)
                } else if self.gameplay.block_picker_open || self.gameplay.inventory_open {
                    // An inventory overlay is open — no movement, no mouse look.
                    if self.input.cursor_locked {
                        self.unlock_cursor();
                    }
                    let snap = voxel_game::InputSnapshot::default();
                    self.simulation.set_player_input(snap);
                    self.simulation.tick_fixed(frame_dt)
                } else {
                    // Normal input flow.
                    let snap = voxel_game::InputSnapshot {
                        forward: self.input.input.held(voxel_game::input::Action::Forward),
                        back: self.input.input.held(voxel_game::input::Action::Back),
                        left: self.input.input.held(voxel_game::input::Action::Left),
                        right: self.input.input.held(voxel_game::input::Action::Right),
                        jump: self.input.input.held(voxel_game::input::Action::Jump),
                        sneak: self.input.input.held(voxel_game::input::Action::Sneak),
                        sprint: self.input.input.held(voxel_game::input::Action::Sprint),
                        flying: self.simulation.player_flying(),
                        mouse_delta: self.input.input.mouse_delta,
                        mining: self.input.input.held(voxel_game::input::Action::Attack),
                        use_item: self.input.input.clicks.right,
                    };
                    self.input.input.mouse_delta = (0.0, 0.0);
                    self.simulation.set_player_input(snap);
                    let affected = self.simulation.tick_fixed(frame_dt);
                    if self.simulation.timings_enabled() {
                        self.profiler.system_timings = self.simulation.last_frame_timings();
                    }
                    affected
                }
            } else {
                std::collections::HashSet::new()
            };
        if !water_affected.is_empty() {
            if let Some(streamer) = &self.world_state.streamer {
                for cp in water_affected {
                    streamer.request_remesh(cp);
                }
            }
        }

        // Blocks broken by survival mining: rebuild the chunk mesh and spawn
        // the same break particles the creative path uses.
        let mined = self
            .simulation
            .ecs_world_mut()
            .resource_mut::<voxel_game::MinedBlocks>()
            .map(|m| std::mem::take(&mut m.0))
            .unwrap_or_default();
        if !mined.is_empty() {
            let reg = self.world_state.world.registry();
            for (pos, block_id) in mined {
                let bp = glam::IVec3::new(pos[0], pos[1], pos[2]);
                let cp = voxel_core::math::block_to_chunk(bp);
                if let Some(streamer) = &self.world_state.streamer {
                    streamer.request_remesh(cp);
                    for n in voxel_core::chunk_neighbours(cp) {
                        streamer.request_remesh(n);
                    }
                }
                // Keep the ray-tracing grid in sync immediately for the same
                // reason as the creative edit path above.
                let voxels = self.world_state.world.gpu_light_voxels(cp);
                if let (Some(voxels), Some(r)) = (voxels, self.render.renderer.as_mut()) {
                    r.queue_light_chunk(voxel_core::math::chunk_origin(cp), &voxels);
                }
                // Breaking a block can reveal a previously enclosed torch.
                self.emissive_light_timer = 0.0;
                if (block_id.0 as usize) < reg.count() {
                    let center = glam::Vec3::new(
                        pos[0] as f32 + 0.5,
                        pos[1] as f32 + 0.5,
                        pos[2] as f32 + 0.5,
                    );
                    let light = Self::local_light_at(
                        &self.world_state.world,
                        &self.emissive_lights,
                        center,
                    );
                    let color = Self::dim_color(reg.get(block_id).map_color, light);
                    spawn_particles_break(
                        &mut self.render.renderer,
                        center,
                        color,
                        glam::Vec3::Y,
                    );
                }
            }
        }

        // Wall-clock ms spent in `tick_water` across this frame's fixed steps.
        let water_tick_ms = self.simulation.take_water_tick_ms();

        // Refresh the cached camera resource from the player's transform +
        // current eye offset. This is the camera the renderer will use.
        let player_camera_input = self.simulation.player_transform_state();
        if let (Some((t, s)), Some(cam_res)) = (
            player_camera_input,
            self.simulation
                .ecs_world_mut()
                .resource_mut::<voxel_game::CameraResource>(),
        ) {
            voxel_game::update_camera_from_transform(&mut cam_res.0, &t, &s);
        }

        // Pin-follow override: if `gameplay.pinned_entity` is set,
        // overwrite the camera from that entity's Transform. Sit *after*
        // the player-block above so when `pinned_entity = None` the
        // existing camera behavior is identical. Pinned debug entities
        // don't carry a `PlayerState` component, so we synthesize one
        // with the canonical `EYE_HEIGHT` to keep the camera sitting at
        // a sensible offset above the entity's feet.
        if let Some(pinned) = self.gameplay.pinned_entity {
            let ecs = self.simulation.ecs_world();
            if ecs.is_alive(pinned) {
                if let Some(t_ref) = ecs.get::<voxel_game::Transform>(pinned) {
                    let t = *t_ref;
                    if let Some(cam_res) = self
                        .simulation
                        .ecs_world_mut()
                        .resource_mut::<voxel_game::CameraResource>()
                    {
                        let synth_state = voxel_game::PlayerState {
                            eye_offset: voxel_game::EYE_HEIGHT,
                            ..Default::default()
                        };
                        voxel_game::update_camera_from_transform(&mut cam_res.0, &t, &synth_state);
                    }
                }
            } else {
                // Pinned entity despawned — clear the pin so the camera
                // doesn't get stuck locked to a freed entity handle.
                self.gameplay.pinned_entity = None;
                self.gameplay
                    .chat
                    .push_message("Pin cleared (entity gone)".into());
            }
        }

        // Update audio listener position from camera.
        if let Some(camera) = self.simulation.player_camera() {
            let fwd = camera.forward();
            self.audio.push_event(voxel_audio::AudioEvent::SetListener {
                pos: camera.pos.into(),
                forward: [fwd.x, fwd.y, fwd.z],
                up: [0.0, 1.0, 0.0],
            });
        }

        // Keep the streamer centred on the player (even before spawn, so the
        // spawn chunk loads ASAP).
        let player_pos_now = self
            .simulation
            .player_pos()
            .unwrap_or(self.gameplay.spawn_pos);
        let camera_now = self.simulation.player_camera().unwrap_or_default();
        self.update_light_grid(player_pos_now);
        if let Some(streamer) = &self.world_state.streamer {
            // Only send focus if player moved to a different chunk.
            let player_chunk =
                voxel_core::math::block_to_chunk(voxel_core::math::world_to_block(player_pos_now));
            let player_chunk_v = voxel_core::math::chunk_origin(player_chunk).as_vec3();
            if (player_chunk_v - self.input.last_focus_pos).length_squared() > 1.0 {
                streamer.set_focus(player_pos_now);
                self.input.last_focus_pos = player_chunk_v;
            }
            // Send frustum for mesh-building culling.
            let mut cam = camera_now;
            let h = self.render.window_size.1 as f32;
            cam.aspect = if h > 0.0 {
                self.render.window_size.0 as f32 / h
            } else {
                1.0
            };
            let vp = cam.view_projection();
            let frustum = voxel_core::Frustum::from_view_projection(vp);
            streamer.set_frustum(frustum, cam.forward());
            // Give streaming ~20% of the previous frame's CPU time (clamped),
            // so a heavy frame doesn't queue another heavy batch.
            streamer.set_budget(((self.input.frame_time * 1000.0 * 0.20) as f32).clamp(0.5, 4.0));
        }

        // --- Minimap update (rate-limited) ---
        if self.gameplay.game_state == crate::GameState::Playing {
            let pos = self.simulation.player_pos();
            if let Some(p) = pos {
                let px = p.x.floor() as i32;
                let pz = p.z.floor() as i32;
                self.gameplay.map.check_dirty(px, pz);

                // Always mark dirty if the framebuffer is empty (first load or
                // chunks weren't ready on the previous attempt).
                if self.gameplay.map.framebuffer.is_empty() {
                    self.gameplay.map.dirty = true;
                }

                if self.gameplay.map.dirty {
                    let elapsed = self.gameplay.map.last_update.elapsed();
                    if elapsed >= self.gameplay.map.update_interval {
                        let samples = self
                            .world_state
                            .world
                            .sample_columns_chunked((px, pz), self.gameplay.map.radius_blocks);
                        let sample_count = samples.len();
                        self.gameplay.map.samples = samples;
                        self.gameplay
                            .map
                            .rebuild_framebuffer(&self.world_state.world.registry());

                        // Only upload if we got data.
                        if sample_count > 0 {
                            if let Some(r) = self.render.renderer.as_mut() {
                                r.upload_minimap_texture(&self.gameplay.map.framebuffer);
                            }
                            log::debug!(
                                "minimap: uploaded {} samples, {} bytes",
                                sample_count,
                                self.gameplay.map.framebuffer.len()
                            );
                        } else {
                            // No samples yet — stay dirty so we retry next interval.
                            self.gameplay.map.dirty = true;
                            log::debug!("minimap: no samples at ({}, {}), retrying", px, pz);
                        }
                        self.gameplay.map.last_update = std::time::Instant::now();
                    }
                }
            }
        }

        // Block interactions only when playing, chat closed, picker closed, edit mode off.
        if (clicks.left || clicks.right)
            && self.input.cursor_locked
            && self.gameplay.game_state == crate::GameState::Playing
            && !self.gameplay.chat.open
            && !self.gameplay.block_picker_open
            && !self.gameplay.inventory_open
            && !self.gameplay.edit.mode.is_active()
        {
            if let Some(streamer) = &self.world_state.streamer {
                let eye = self.simulation.player_eye_pos().unwrap_or(camera_now.pos);
                let block_mode = self.simulation.player_game_mode();
                // Block actions need the player's inventory (selected block,
                // slot replacement); without a player entity there is nothing
                // to interact with.
                if let Some(result) = self.simulation.inventory_mut().map(|inventory| {
                    voxel_game::BlockAction::apply(
                        &voxel_game::BlockInteraction {
                            world: &self.world_state.world,
                            streamer,
                            eye,
                            look_dir: camera_now.forward(),
                            player_pos: player_pos_now,
                            mode: block_mode,
                        },
                        inventory,
                        clicks,
                    )
                }) {
                    if !result.edits.is_empty() {
                        // Clone edits for particle spawning before moving into undo.
                        let edits_for_particles = result.edits.clone();
                        // Push the edited chunks into the ray-tracing grid
                        // immediately instead of waiting for the remesh event.
                        // Otherwise point-light occlusion lags a frame or more,
                        // so freshly placed walls visibly leak torch light.
                        let mut touched_chunks: Vec<voxel_core::ChunkPos> = edits_for_particles
                            .iter()
                            .map(|edit| {
                                voxel_core::math::block_to_chunk(glam::IVec3::new(
                                    edit.x, edit.y, edit.z,
                                ))
                            })
                            .collect();
                        touched_chunks.sort_unstable_by_key(|c| (c.x(), c.y(), c.z()));
                        touched_chunks.dedup();
                        for cp in touched_chunks {
                            let voxels = self.world_state.world.gpu_light_voxels(cp);
                            if let (Some(voxels), Some(r)) =
                                (voxels, self.render.renderer.as_mut())
                            {
                                r.queue_light_chunk(voxel_core::math::chunk_origin(cp), &voxels);
                            }
                        }
                        // A placed/removed block can cover or uncover a torch.
                        // Rescan now instead of waiting up to 250 ms, otherwise
                        // the old point light keeps lighting the new cover.
                        self.emissive_light_timer = 0.0;
                        self.gameplay.undo_redo.push(voxel_game::EditAction {
                            edits: result.edits,
                        });
                        // Spawn particles on block break.
                        if result.broke {
                            if let Some(hit) = result.target {
                                // Skip if block ID is out of range (safety check).
                                if hit.block_id.0 as usize
                                    >= self.world_state.world.registry().count()
                                {
                                    // Block ID invalid, skip particles.
                                } else {
                                    let pos = glam::Vec3::new(
                                        hit.block.x as f32 + 0.5,
                                        hit.block.y as f32 + 0.5,
                                        hit.block.z as f32 + 0.5,
                                    );
                                    let reg = self.world_state.world.registry();
                                    let def = reg.get(hit.block_id);
                                    let light = Self::local_light_at(
                                        &self.world_state.world,
                                        &self.emissive_lights,
                                        pos,
                                    );
                                    let color = Self::dim_color(def.map_color, light);
                                    let normal = camera_now.forward();
                                    spawn_particles_break(
                                        &mut self.render.renderer,
                                        pos,
                                        color,
                                        normal,
                                    );
                                }
                            }
                        }
                        // Spawn particles on block place (mirrors the break branch
                        // above). Iterates `edits_for_particles` because brush-based
                        // placement may place multiple blocks per click.
                        if result.placed {
                            let reg = self.world_state.world.registry();
                            for edit in &edits_for_particles {
                                let block_id = voxel_core::BlockId(edit.new_block);
                                // Skip if block ID is out of range (safety check).
                                if block_id.0 as usize >= reg.count() {
                                    continue;
                                }
                                let pos = glam::Vec3::new(
                                    edit.x as f32 + 0.5,
                                    edit.y as f32 + 0.5,
                                    edit.z as f32 + 0.5,
                                );
                                let light = Self::local_light_at(
                                    &self.world_state.world,
                                    &self.emissive_lights,
                                    pos,
                                );
                                let color = Self::dim_color(reg.get(block_id).map_color, light);
                                spawn_particles_place(&mut self.render.renderer, pos, color);
                            }
                        }
                        // Trigger mining swing animation on PlayerState.
                        if clicks.left {
                            if let Some(player_entity) = self.simulation.player_entity() {
                                if let Some(state) =
                                    self.simulation
                                        .ecs_world_mut()
                                        .get_mut::<voxel_game::PlayerState>(player_entity)
                                {
                                    state.mining_swing = 1.0;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Update looked_at_block from raycast (for outline rendering and mining).
        if self.gameplay.game_state == crate::GameState::Playing && self.input.cursor_locked {
            let eye = self.simulation.player_eye_pos().unwrap_or(camera_now.pos);
            let mode = self.simulation.player_game_mode();
            let reach = if mode == voxel_game::GameMode::Creative {
                voxel_game::block::REACH_CREATIVE
            } else {
                voxel_game::block::REACH
            };
            let ray = voxel_core::Ray::new(eye, camera_now.forward(), reach);
            if let Some(hit) = voxel_physics::raycast_voxels(&self.world_state.world, ray) {
                self.gameplay.looked_at_block = Some([hit.block.x, hit.block.y, hit.block.z]);
                // Update ECS resource for mining system.
                if let Some(look) = self
                    .simulation
                    .ecs_world_mut()
                    .resource_mut::<voxel_game::PlayerLookTarget>()
                {
                    look.block = Some([hit.block.x, hit.block.y, hit.block.z]);
                    look.block_id =
                        self.world_state
                            .world
                            .get_block(hit.block.x, hit.block.y, hit.block.z);
                }
                // Update crosshair mode based on what we're looking at.
                let block_id =
                    self.world_state
                        .world
                        .get_block(hit.block.x, hit.block.y, hit.block.z);
                let reg = self.world_state.world.registry();
                let def = reg.get(block_id);
                if def.name.as_ref() == "chest" || def.name.as_ref() == "crafting_table" {
                    self.gameplay.crosshair_mode = crate::CrosshairMode::Interact;
                } else {
                    self.gameplay.crosshair_mode = crate::CrosshairMode::BlockTarget;
                }
            } else {
                self.gameplay.looked_at_block = None;
                if let Some(look) = self
                    .simulation
                    .ecs_world_mut()
                    .resource_mut::<voxel_game::PlayerLookTarget>()
                {
                    look.block = None;
                    look.block_id = voxel_core::BlockId::AIR;
                }
                self.gameplay.crosshair_mode = crate::CrosshairMode::Default;
            }
        } else {
            self.gameplay.looked_at_block = None;
            if let Some(look) = self
                .simulation
                .ecs_world_mut()
                .resource_mut::<voxel_game::PlayerLookTarget>()
            {
                look.block = None;
                look.block_id = voxel_core::BlockId::AIR;
            }
            self.gameplay.crosshair_mode = crate::CrosshairMode::Default;
        }

        // Update mining progress for crack overlay.
        if self.gameplay.game_state == crate::GameState::Playing {
            let player_entity = self.simulation.player_entity();
            if let Some(entity) = player_entity {
                let mining = self
                    .simulation
                    .ecs_world()
                    .get::<voxel_game::MiningProgress>(entity);
                if let Some(mining) = mining {
                    if let Some(target) = mining.target_block {
                        self.gameplay.mining_crack = Some((target, mining.crack_stage));
                    } else {
                        self.gameplay.mining_crack = None;
                    }
                } else {
                    self.gameplay.mining_crack = None;
                }
            }
        }

        // Update particles (CPU sim + GPU upload). Owned by the renderer;
        // the engine no longer hand-rolls a CPU-projected UI overlay (that
        // path was removed in Phase 1 in favour of real 3D billboards).
        update_particles(&mut self.render.renderer, frame_dt as f32);

        // Advance game time (day/night cycle). Modulo so a long frame wraps
        // correctly even if frame_dt > day_length.
        if self.gameplay.game_state == crate::GameState::Playing {
            self.gameplay.game_time =
                (self.gameplay.game_time + frame_dt) % self.gameplay.day_length;
        }

        // Sync game time to ECS resource so systems can read it.
        if let Some(gt) = self
            .simulation
            .ecs_world_mut()
            .resource_mut::<voxel_game::GameTimeResource>()
        {
            gt.0 = self.gameplay.game_time;
        }

        // The single source of truth for hotbar contents + selection is the
        // player's `SurvivalInventory` component; `simulation.inventory()` is
        // the engine-side view of it. `HeldBlock`/tile lookups are written by
        // the held-item system inside the sim, so no mirror sync needed here.

        // Drain one queued console script command per frame (from /exec).
        if let Some(script) = &mut self.gameplay.console_script {
            if let Some(line) = script.first().cloned() {
                script.remove(0);
                if script.is_empty() {
                    self.gameplay.console_script = None;
                }
                if line.starts_with('/') {
                    let pos = self
                        .simulation
                        .player_pos()
                        .unwrap_or(self.gameplay.spawn_pos);
                    let result = voxel_game::ChatState::parse_command(&line, pos);
                    match &result {
                        voxel_game::CommandResult::EcsList
                        | voxel_game::CommandResult::EcsInspect { .. }
                        | voxel_game::CommandResult::EcsResources
                        | voxel_game::CommandResult::EcsResource { .. }
                        | voxel_game::CommandResult::Get { .. }
                        | voxel_game::CommandResult::Set { .. }
                        | voxel_game::CommandResult::Exec(_) => {
                            let output = self.execute_console_command(result);
                            for line in output {
                                self.gameplay.console.println(line);
                            }
                        }
                        _ => {
                            self.execute_command(result);
                        }
                    }
                }
            }
        }

        // --- World editing brush / selection ---
        if self.gameplay.edit.mode.is_active() {
            if let Some(camera) = self.simulation.player_camera() {
                let ray = voxel_core::Ray::new(camera.pos, camera.forward(), 100.0);
                if let Some(hit) = voxel_physics::raycast_voxels(&self.world_state.world, ray) {
                    let center = hit.block + hit.normal;
                    self.gameplay.edit.brush_center = Some(center);
                    self.gameplay.edit.preview_valid = true;

                    // Check if click is outside UI panels. The editor draws
                    // in logical pixels now, so compare against the logical
                    // window size to match the panel rects.
                    let Point { x: mx, y: my } = self.gameplay.mouse_pos;
                    let (sw, sh) = self.render.logical_size();
                    let in_menu_bar = my < edit::theme::MENU_BAR_H;
                    let in_status_bar = my > sh - edit::theme::STATUS_BAR_H;
                    let in_cat_bar = mx < edit::theme::CAT_BAR_W;
                    let in_left_panel = (edit::theme::CAT_BAR_W
                        ..edit::theme::CAT_BAR_W + edit::theme::LEFT_PANEL_W)
                        .contains(&mx)
                        && my >= edit::theme::MENU_BAR_H
                        && my < sh - edit::theme::STATUS_BAR_H;
                    let in_right_panel = mx > sw - edit::theme::RIGHT_PANEL_W
                        && my >= edit::theme::MENU_BAR_H
                        && my < sh - edit::theme::STATUS_BAR_H;
                    let click_in_ui = in_menu_bar
                        || in_status_bar
                        || in_cat_bar
                        || in_left_panel
                        || in_right_panel;

                    // --- Selection tool interaction ---
                    if let Some(sel) = self.gameplay.edit.select_mut() {
                        // Left click starts/updates drag.
                        if clicks.left && (self.input.cursor_locked || !click_in_ui) {
                            if !sel.dragging {
                                sel.start_drag(hit.block);
                            }
                            clicks.left = false;
                        }
                        // Update drag while dragging (each frame).
                        if sel.dragging {
                            sel.update_drag(hit.block);
                        }
                        // Right click clears selection.
                        if clicks.right && (self.input.cursor_locked || !click_in_ui) {
                            sel.clear();
                            clicks.right = false;
                        }
                    }

                    // --- Brush tool interaction ---
                    if self.gameplay.edit.brush_ref().is_some() {
                        // Apply brush on left click.
                        if clicks.left && (self.input.cursor_locked || !click_in_ui) {
                            let affected = edit::brush::apply_brush(
                                &mut self.gameplay.edit,
                                &self.world_state.world,
                                center,
                                &mut self.gameplay.undo_redo,
                            );
                            if let Some(streamer) = &self.world_state.streamer {
                                for cp in affected {
                                    streamer.request_remesh(cp);
                                }
                            }
                            clicks.left = false;
                        }

                        // Pick block on right click. Shift+right-click picks replace target.
                        if clicks.right && (self.input.cursor_locked || !click_in_ui) {
                            let shift_held =
                                self.input.input.held(voxel_game::input::Action::Sneak);
                            if shift_held
                                && self.gameplay.edit.brush_ref().is_some_and(|b| b.replace)
                            {
                                edit::brush::pick_replace_target(
                                    &mut self.gameplay.edit,
                                    &self.world_state.world,
                                    hit.block,
                                );
                            } else {
                                edit::brush::pick_brush_block(
                                    &mut self.gameplay.edit,
                                    &self.world_state.world,
                                    hit.block,
                                );
                            }
                            clicks.right = false;
                        }
                    }

                    // --- Terrain tool interaction ---
                    if self.gameplay.edit.terrain_ref().is_some()
                        && clicks.left
                        && (self.input.cursor_locked || !click_in_ui)
                    {
                        let terrain = self.gameplay.edit.terrain_ref().unwrap().clone();
                        let affected = match &terrain.op {
                            TerrainOp::Raise { amount } => edit::terrain::apply_raise(
                                &self.world_state.world,
                                center,
                                terrain.radius,
                                *amount as i32,
                                terrain.block,
                                &mut self.gameplay.undo_redo,
                            ),
                            TerrainOp::Lower { amount } => edit::terrain::apply_lower(
                                &self.world_state.world,
                                center,
                                terrain.radius,
                                *amount as i32,
                                &mut self.gameplay.undo_redo,
                            ),
                            TerrainOp::Flatten { target_height } => {
                                let ty = target_height.unwrap_or(center.y);
                                edit::terrain::apply_flatten(
                                    &self.world_state.world,
                                    center,
                                    terrain.radius,
                                    ty,
                                    terrain.block,
                                    &mut self.gameplay.undo_redo,
                                )
                            }
                            TerrainOp::Smooth { iterations } => edit::terrain::apply_smooth(
                                &self.world_state.world,
                                center,
                                terrain.radius,
                                *iterations,
                                terrain.block,
                                &mut self.gameplay.undo_redo,
                            ),
                            TerrainOp::Noise {
                                scale,
                                amplitude,
                                seed,
                            } => edit::terrain::apply_noise(
                                &self.world_state.world,
                                center,
                                edit::terrain::NoiseParams {
                                    radius: terrain.radius,
                                    scale: *scale,
                                    amplitude: *amplitude,
                                    seed: *seed,
                                },
                                terrain.block,
                                &mut self.gameplay.undo_redo,
                            ),
                        };
                        if let Some(streamer) = &self.world_state.streamer {
                            for cp in affected {
                                streamer.request_remesh(cp);
                            }
                        }
                        clicks.left = false;
                    }

                    // --- Paint tool interaction ---
                    if self.gameplay.edit.paint_ref().is_some()
                        && clicks.left
                        && (self.input.cursor_locked || !click_in_ui)
                    {
                        let paint = self.gameplay.edit.paint_ref().unwrap().clone();
                        let affected = edit::paint::apply_gradient(
                            &paint,
                            &self.world_state.world,
                            center,
                            &mut self.gameplay.undo_redo,
                        );
                        if let Some(streamer) = &self.world_state.streamer {
                            for cp in affected {
                                streamer.request_remesh(cp);
                            }
                        }
                        clicks.left = false;
                    }

                    // --- Filter tool interaction ---
                    // Filters apply via UI button, not click in world.
                } else {
                    self.gameplay.edit.brush_center = None;
                    self.gameplay.edit.preview_valid = false;
                }
            }

            // Finalize selection drag when mouse is released (not held).
            if let Some(sel) = self.gameplay.edit.select_mut() {
                if sel.dragging && !clicks.left && !self.input.input.clicks.left {
                    sel.end_drag();
                }
            }
        }

        // Build UI overlay.
        let ui: UiDrawData = self.build_ui();

        // Collect entity render data from ECS (entities with Mesh + Transform).
        // Sort opaque front-to-back, transparent back-to-front for correct blending.
        // Partition held items (ALWAYS depth) from world entities (LESS_OR_EQUAL depth).
        let player_pos = self
            .simulation
            .player_pos()
            .unwrap_or(self.gameplay.spawn_pos);
        let entity_frustum = self
            .simulation
            .player_camera()
            .map(|c| voxel_core::Frustum::from_view_projection(c.view_projection()));
        let (mut entity_data, mut held_item_data): (Vec<_>, Vec<_>) = {
            let ecs = self.simulation.ecs_world();
            let mut opaque = Vec::new();
            let mut transparent = Vec::new();
            let mut held = Vec::new();
            for arch in ecs.archetypes() {
                let has_mesh = arch.has::<voxel_game::Mesh>();
                let has_transform = arch.has::<voxel_game::Transform>();
                if !has_mesh || !has_transform {
                    continue;
                }
                for &entity in arch.entities().iter() {
                    if let (Some(mesh), Some(transform)) = (
                        ecs.get::<voxel_game::Mesh>(entity),
                        ecs.get::<voxel_game::Transform>(entity),
                    ) {
                        // Billboard/entity bounds are cheap spheres; skip
                        // anything fully outside the view. Held items are
                        // appended separately below after projection.
                        if entity_frustum.as_ref().is_some_and(|f| {
                            !f.intersects_sphere(
                                transform.pos,
                                (mesh.half_size * 1.5).max(0.05),
                            )
                        }) {
                            continue;
                        }
                        let data = voxel_render::entity::EntityRenderData {
                            pos: transform.pos,
                            rot: transform.rot,
                            tile: mesh.tile,
                            billboard: mesh.billboard,
                            half_size: mesh.half_size,
                            transparent: mesh.transparent,
                            held_item: false,
                            light: 1.0,
                        };
                        if mesh.transparent {
                            transparent.push(data);
                        } else {
                            opaque.push(data);
                        }
                    }
                }
            }

            // Sort opaque front-to-back (ascending squared distance).
            opaque.sort_by(|a, b| {
                let da = (a.pos - player_pos).length_squared();
                let db = (b.pos - player_pos).length_squared();
                da.total_cmp(&db)
            });
            // Sort transparent back-to-front (descending squared distance).
            transparent.sort_by(|a, b| {
                let da = (a.pos - player_pos).length_squared();
                let db = (b.pos - player_pos).length_squared();
                db.total_cmp(&da)
            });
            opaque.extend(transparent);

            // Check HeldBlock component on player for held item rendering.
            if let Some(player_entity) = self.simulation.player_entity() {
                if let Some(held_block) = self
                    .simulation
                    .ecs_world()
                    .get::<voxel_game::HeldBlock>(player_entity)
                {
                    if held_block.in_first_person && held_block.tile != 0 {
                        let cam = self.simulation.player_camera().unwrap_or_default();
                        let forward = cam.forward();
                        let right = cam.right();
                        let up = glam::Vec3::Y;

                        // Get player state for bob and swing.
                        let player_state = self
                            .simulation
                            .ecs_world()
                            .get::<voxel_game::PlayerState>(player_entity)
                            .copied();
                        let bob_phase = player_state.map(|s| s.bob_phase).unwrap_or(0.0);
                        let bob_amplitude =
                            player_state.map(|s| s.bob_amplitude).unwrap_or(0.0).clamp(0.0, 1.0);
                        let mining_swing = player_state.map(|s| s.mining_swing).unwrap_or(0.0);

                        // Compute bob offset (synced with camera bob, amplified 2x).
                        let bob_v = bob_phase.sin() * 0.025 * bob_amplitude;
                        let bob_h = (bob_phase * 2.0).sin() * 0.008 * bob_amplitude;
                        let bob_vec = glam::Vec3::new(bob_h, bob_v, 0.0);

                        // Compute swing rotation (ease-out arc).
                        let swing_rot = if mining_swing > 0.0 {
                            let progress = 1.0 - mining_swing;
                            let eased = 1.0 - (1.0 - progress).powi(2);
                            glam::Quat::from_rotation_z(-eased * 1.0)
                        } else {
                            glam::Quat::IDENTITY
                        };

                        // Position held item in bottom-right of view.
                        let base_offset = glam::Vec3::new(0.4, -0.3, -0.5);
                        let pos = cam.pos
                            + forward * base_offset.z
                            + right * base_offset.x
                            + up * base_offset.y
                            + bob_vec;
                        held.push(voxel_render::entity::EntityRenderData {
                            pos,
                            rot: swing_rot,
                            tile: held_block.tile,
                            billboard: false,
                            half_size: 0.15,
                            transparent: false,
                            held_item: true,
                            light: 1.0,
                        });

                        // Add arm below the held item.
                        let arm_offset = glam::Vec3::new(0.25, -0.38, -0.45);
                        let arm_pos = cam.pos
                            + forward * arm_offset.z
                            + right * arm_offset.x
                            + up * arm_offset.y
                            + bob_vec * 0.7; // Arm bobs slightly less
                                             // Arm uses a skin-colored tile (use tile 0 with a special color push).
                                             // For now, use a reserved tile index or the held block tile with different size.
                        held.push(voxel_render::entity::EntityRenderData {
                            pos: arm_pos,
                            rot: swing_rot,
                            tile: held_block.tile, // Will be replaced with arm texture tile
                            billboard: false,
                            half_size: 0.08, // Narrower than held item
                            transparent: false,
                            held_item: true,
                            light: 1.0,
                        });
                    }
                }
            }

            (opaque, held)
        };

        // Entities and held items use their own local light level so they go
        // fully black underground instead of inheriting the global sky ambient.
        for data in entity_data.iter_mut().chain(held_item_data.iter_mut()) {
            data.light = Self::local_light_at(
                &self.world_state.world,
                &self.emissive_lights,
                data.pos,
            );
        }

        // Compute the physical sun/moon state for this frame.
        let mut dp = self.day_params();

        // Detect actual water overlap at the camera point for visual effects;
        // a shallow liquid block should not tint the view above its surface.
        let eye_extent = glam::Vec3::splat(0.01);
        let underwater = self
            .world_state
            .world
            .water_submersion(camera_now.pos - eye_extent, camera_now.pos + eye_extent)
            > 0.5;

        // Refresh the local water-surface height grid (chunk binding 11) that
        // drives lake/river caustics and wet edges. Centred on the camera and
        // rebuilt every couple of seconds or when the camera moves far enough.
        self.sync_water_surface_grid(camera_now.pos);

        // Build & push the per-tile material lookup table (chunk shader
        // binding 5). The registry + scalars are read once per frame; cost
        // is ~256 std430 entries of plain-struct writes, well under 0.01 ms
        // on any modern CPU. If profiling later shows it matters we can
        // hoist to a cache invalidated on registry/config edits.
        // Borrow the registry directly — the old code cloned the whole
        // registry (block defs, strings, texture tables) every frame just to
        // read the per-block material fields.
        let material_table = {
            let world_registry = self.world_state.world.registry();
            Self::build_material_table_from_registry(
                &world_registry,
                self.config.water_y,
                self.config.wet_edge_strength,
                self.config.caustics_strength,
                self.config.leaves_sss_strength,
            )
        };
        if let Some(r) = self.render.renderer.as_mut() {
            r.set_tile_material_table(material_table);
        }

        // Render.
        let mut camera = camera_now;
        let h = self.render.window_size.1 as f32;
        camera.aspect = if h > 0.0 {
            self.render.window_size.0 as f32 / h
        } else {
            1.0
        };
        dp.lighting.underwater = underwater;
        self.refresh_emissive_lights(camera.pos);
        let block_light_table = {
            let reg = self.world_state.world.registry();
            Self::build_block_light_table(&reg)
        };
        if let Some(r) = self.render.renderer.as_mut() {
            r.set_raytrace_lighting(dp.lighting);
            r.set_block_light_table(block_light_table);
            r.set_emissive_lights(&self.emissive_lights);
            r.set_post_params(
                self.config.exposure * dp.exposure,
                self.config.vignette_strength,
                self.gameplay.game_time as f32,
                underwater,
            );
            r.set_reflection_strength(self.config.reflection_strength);
            {
                let ext = r.extent();
                r.set_proj_params(camera.near, camera.far, ext.width as f32, ext.height as f32);
            }

            // Collect overlay data (brush wireframe preview + selection wireframe).
            let mut overlay_data =
                if let edit::EditModeState::Active { tool } = &self.gameplay.edit.mode {
                    if let Some(center) = self.gameplay.edit.brush_center {
                        let valid = self.gameplay.edit.preview_valid;
                        edit::brush::brush_wireframe(center, tool.shape(), tool.radius(), valid)
                    } else {
                        voxel_render::overlay::OverlayData::default()
                    }
                } else {
                    voxel_render::overlay::OverlayData::default()
                };
            // Add selection wireframe overlay if selection tool is active.
            if let Some(sel) = self.gameplay.edit.select_ref() {
                let sel_data = edit::select::selection_wireframe(sel);
                overlay_data.lines.extend(sel_data.lines);
            }

            // Add block selection outline (when not in edit mode).
            if !self.gameplay.edit.mode.is_active() {
                if let Some(block_pos) = self.gameplay.looked_at_block {
                    let x = block_pos[0] as f32;
                    let y = block_pos[1] as f32;
                    let z = block_pos[2] as f32;
                    let outline_color = [0, 0, 0, 255]; // Black outline
                    let _inner_color = [255, 255, 255, 64]; // White with low alpha

                    // 12 edges of a unit cube.
                    let edges = [
                        // Bottom face
                        ([x, y, z], [x + 1.0, y, z]),
                        ([x + 1.0, y, z], [x + 1.0, y, z + 1.0]),
                        ([x + 1.0, y, z + 1.0], [x, y, z + 1.0]),
                        ([x, y, z + 1.0], [x, y, z]),
                        // Top face
                        ([x, y + 1.0, z], [x + 1.0, y + 1.0, z]),
                        ([x + 1.0, y + 1.0, z], [x + 1.0, y + 1.0, z + 1.0]),
                        ([x + 1.0, y + 1.0, z + 1.0], [x, y + 1.0, z + 1.0]),
                        ([x, y + 1.0, z + 1.0], [x, y + 1.0, z]),
                        // Vertical edges
                        ([x, y, z], [x, y + 1.0, z]),
                        ([x + 1.0, y, z], [x + 1.0, y + 1.0, z]),
                        ([x + 1.0, y, z + 1.0], [x + 1.0, y + 1.0, z + 1.0]),
                        ([x, y, z + 1.0], [x, y + 1.0, z + 1.0]),
                    ];

                    for (a, b) in edges {
                        overlay_data.lines.push(voxel_render::overlay::OverlayLine {
                            a,
                            b,
                            color: outline_color,
                        });
                    }
                }
            }

            // Add mining crack overlay.
            if let Some((crack_pos, crack_stage)) = self.gameplay.mining_crack {
                if crack_stage > 0 {
                    let x = crack_pos[0] as f32;
                    let y = crack_pos[1] as f32;
                    let z = crack_pos[2] as f32;
                    // Draw crack lines based on stage (more lines = more cracks).
                    let crack_alpha = (crack_stage as f32 / 10.0 * 255.0) as u8;
                    let crack_color = [128, 128, 128, crack_alpha];

                    // Draw random crack lines based on stage.
                    let line_count = crack_stage as usize + 1;
                    for i in 0..line_count {
                        let t = i as f32 / line_count as f32;
                        let start = [x + t, y + 0.01, z + 0.01];
                        let end = [x + t * 0.5, y + 0.99, z + 0.99];
                        overlay_data.lines.push(voxel_render::overlay::OverlayLine {
                            a: start,
                            b: end,
                            color: crack_color,
                        });
                    }
                }
            }

            r.set_overlay(overlay_data);

            // Determine if we should show the panorama (title screen or world select).
            let show_panorama = matches!(
                self.gameplay.game_state,
                crate::GameState::TitleScreen | crate::GameState::WorldSelect
            );

            if let Err(e) = r.draw_frame(voxel_render::FrameInput {
                camera,
                ui: Some(&ui),
                game_time: self.gameplay.game_time as f32,
                water_time: self.world_state.world.water_time(),
                underwater,
                world_entities: &entity_data,
                held_items: &held_item_data,
                show_panorama,
                panorama_rotation: self.gameplay.panorama_rotation,
            }) {
                log::error!("draw_frame: {e}");
            }
            self.water_grid_upload_ms = r.last_water_surface_upload_ms();
            // Collect profiler data.
            if self.profiler.enabled {
                self.profiler.end_frame(self.input.frame_time * 1000.0);
                let gpu = r.latest_timings();
                self.profiler.gpu_timings.push_back(gpu);
                if self.profiler.gpu_timings.len() > 120 {
                    self.profiler.gpu_timings.pop_front();
                }
            }

            // Collect telemetry (always, regardless of dashboard visibility).
            {
                let gpu = r.latest_timings();
                let (alloc_bytes, reserved_bytes) = r.allocator_stats();
                let (chunk_verts, chunk_idxs) = r.chunk_buffer_stats();
                let cull = r.cull_stats();
                let streamer_stats = self
                    .world_state
                    .streamer
                    .as_ref()
                    .and_then(|s| s.stats())
                    .unwrap_or_default();
                let ecs = self.simulation.ecs_world();
                let snap = crate::telemetry::TelemetrySnapshot {
                    time: self.telemetry.elapsed_secs(),
                    cpu_frame_ms: (self.input.frame_time * 1000.0) as f32,
                    chunk_record_cpu_ms: r.chunk_record_cpu_ms(),
                    gpu_frame_ms: gpu.frame_ms,
                    gpu_sky_ms: gpu.sky_ms,
                    gpu_opaque_ms: gpu.opaque_ms,
                    gpu_transparent_ms: gpu.transparent_ms,
                    gpu_ui_ms: gpu.ui_ms,
                    gpu_post_ms: gpu.post_ms,
                    gpu_allocated_mb: alloc_bytes as f32 / 1_048_576.0,
                    gpu_reserved_mb: reserved_bytes as f32 / 1_048_576.0,
                    process_rss_mb: {
                        // Refresh sysinfo every 60 frames to avoid overhead.
                        self.sysinfo_refresh_counter += 1;
                        if self.sysinfo_refresh_counter >= 60 {
                            self.sysinfo_refresh_counter = 0;
                            self.sysinfo
                                .refresh_processes(sysinfo::ProcessesToUpdate::All, false);
                        }
                        let pid = sysinfo::get_current_pid().unwrap_or(sysinfo::Pid::from_u32(0));
                        self.sysinfo
                            .process(pid)
                            .map(|p| p.memory() as f32 / 1_048_576.0)
                            .unwrap_or(0.0)
                    },
                    chunks_loaded: self.world_state.world.loaded_chunk_count() as u32,
                    chunks_meshed: self.world_state.world.meshed_chunk_count() as u32,
                    chunks_gpu: r.chunk_count() as u32,
                    chunk_vertices: chunk_verts,
                    chunk_indices: chunk_idxs,
                    cull_visible: cull.visible,
                    cull_frustum: cull.frustum_culled,
                    cull_occlusion: cull.occlusion_culled,
                    cull_total: cull.total,
                    streamer_gen_queue: streamer_stats.gen_queue,
                    streamer_mesh_queue: streamer_stats.mesh_queue,
                    streamer_pending_remesh: streamer_stats.pending_remesh,
                    streamer_gen_ms: streamer_stats.gen_ms,
                    streamer_mesh_ms: streamer_stats.mesh_ms,
                    water_tick_ms,
                    water_columns: self.world_state.world.water_column_count() as u32,
                    water_grid_build_ms: self.water_grid_build_ms,
                    water_grid_upload_ms: self.water_grid_upload_ms,
                    chunk_upload_ms,
                    entity_count: ecs.entity_count(),
                    archetype_count: ecs.archetype_count() as u32,
                };
                self.telemetry.push(snap);
            }
        }

        // Screenshot requested via keybind (deferred from event handler).
        if self.input.screenshot_requested {
            self.input.screenshot_requested = false;
            self.do_capture();
        }

        // Auto-capture for verification.
        self.input.frame_count += 1;
        if let Some(after) = self.config.capture_after_frames {
            if !self.input.captured && self.input.frame_count >= after {
                self.input.captured = true;
                self.do_capture();
                self.log_bench_summary();
            }
        }
    }

    /// Push a local water-body grid to the renderer so caustics and wet edges
    /// use the actual lake/river surface and wave state instead of global sea
    /// level.
    fn sync_water_surface_grid(&mut self, camera_pos: glam::Vec3) {
        const REFRESH_FRAMES: u32 = 120;
        let size = voxel_render::WATER_SURFACE_GRID_SIZE;
        let half = (size / 2) as i32;
        let origin = [
            camera_pos.x.floor() as i32 - half,
            camera_pos.z.floor() as i32 - half,
        ];
        self.water_grid_build_ms = 0.0;
        self.water_grid_age = self.water_grid_age.saturating_add(1);
        if self.water_grid_origin == Some(origin) && self.water_grid_age < REFRESH_FRAMES {
            return;
        }
        let build_start = Instant::now();
        let mut bodies = vec![
            voxel_render::WATER_SURFACE_GRID_NONE;
            size * size * voxel_world::water::WATER_SURFACE_FLOATS_PER_CELL
        ];
        self.world_state.world.fill_water_surface_grid(
            origin[0],
            origin[1],
            size,
            &mut bodies,
        );
        if let Some(r) = self.render.renderer.as_mut() {
            r.set_water_surface_grid([origin[0] as f32, origin[1] as f32], &bodies);
        }
        self.water_grid_build_ms = build_start.elapsed().as_secs_f32() * 1000.0;
        self.water_grid_origin = Some(origin);
        self.water_grid_age = 0;
    }

    /// Render a still frame to PNG via the auto-capture machinery.
    pub(crate) fn do_capture(&mut self) {
        if let Some(t) = self.config.capture_time {
            self.gameplay.game_time = t;
        }
        let mut camera = self.simulation.player_camera().unwrap_or_default();
        let h = self.render.window_size.1 as f32;
        camera.aspect = if h > 0.0 {
            self.render.window_size.0 as f32 / h
        } else {
            1.0
        };
        let ui = self.build_ui();
        let dp = self.day_params();
        let eye_extent = glam::Vec3::splat(0.01);
        let underwater = self
            .world_state
            .world
            .water_submersion(camera.pos - eye_extent, camera.pos + eye_extent)
            > 0.5;
        self.sync_water_surface_grid(camera.pos);
        self.refresh_emissive_lights(camera.pos);
        let block_light_table = {
            let reg = self.world_state.world.registry();
            Self::build_block_light_table(&reg)
        };
        let Some(r) = self.render.renderer.as_mut() else {
            return;
        };
        r.set_block_light_table(block_light_table);
        r.set_emissive_lights(&self.emissive_lights);
        let mut lighting = dp.lighting;
        lighting.underwater = underwater;
        r.set_raytrace_lighting(lighting);
        r.set_reflection_strength(self.config.reflection_strength);
        {
            let ext = r.extent();
            r.set_proj_params(camera.near, camera.far, ext.width as f32, ext.height as f32);
        }
        match r.capture_frame(voxel_render::FrameInput {
            camera,
            ui: Some(&ui),
            game_time: self.gameplay.game_time as f32,
            water_time: self.world_state.world.water_time(),
            underwater,
            world_entities: &[],
            held_items: &[],
            show_panorama: false,
            panorama_rotation: 0.0,
        }) {
            Ok(rgba) => {
                self.water_grid_upload_ms = r.last_water_surface_upload_ms();
                let (w, h) = self.render.window_size;
                if let Some(img) = image::RgbaImage::from_raw(w, h, rgba) {
                    match img.save(&self.config.capture_path) {
                        Ok(()) => log::info!(
                            "captured frame to {} ({}x{}, chunks={})",
                            self.config.capture_path.display(),
                            w,
                            h,
                            r.chunk_count()
                        ),
                        Err(e) => log::error!("save capture: {e}"),
                    }
                } else {
                    log::error!("capture: image size mismatch, failed to create RgbaImage");
                }
            }
            Err(e) => log::error!("capture_frame: {e}"),
        }
    }

    /// Log a trimmed telemetry summary after an auto-capture run so headless
    /// benchmarks (`--capture N --no-vsync`) can compare CPU, GPU, shadow and
    /// chunk-generation costs without the interactive dashboard.
    fn log_bench_summary(&self) {
        let samples = self.telemetry.samples();
        let n = samples.len();
        if n < 10 {
            return;
        }
        // Skip the first 20% of frames as warmup: world streaming, pipeline
        // builds, and first-frame stalls dominate the head of the run.
        let window = samples.iter().skip(n / 5);
        let mut count = 0usize;
        let mut cpu_sum = 0f32;
        let mut cpu_min = f32::MAX;
        let mut cpu_max = 0f32;
        let mut gpu_sum = 0f32;
        let mut chunk_sum = 0f32;
        let mut gen_sum = 0f32;
        let mut mesh_sum = 0f32;
        let mut transparent_sum = 0f32;
        let mut water_build_sum = 0f32;
        let mut water_upload_sum = 0f32;
        for s in window {
            count += 1;
            cpu_sum += s.cpu_frame_ms;
            cpu_min = cpu_min.min(s.cpu_frame_ms);
            cpu_max = cpu_max.max(s.cpu_frame_ms);
            gpu_sum += s.gpu_frame_ms;
            chunk_sum += s.chunk_record_cpu_ms;
            gen_sum += s.streamer_gen_ms;
            mesh_sum += s.streamer_mesh_ms;
            transparent_sum += s.gpu_transparent_ms;
            water_build_sum += s.water_grid_build_ms;
            water_upload_sum += s.water_grid_upload_ms;
        }
        if count == 0 {
            return;
        }
        let last = samples.back();
        log::info!(
            "bench summary: frames={} avg_cpu={:.2}ms [{:.2}..{:.2}] avg_chunk_cpu={:.3}ms avg_gpu={:.2}ms avg_transparent={:.2}ms avg_gen={:.2}ms avg_mesh={:.2}ms water_grid={:.3}ms build + {:.3}ms upload | chunks gpu={} loaded={} meshed={} upload={:.2}ms",
            count,
            cpu_sum / count as f32,
            cpu_min,
            cpu_max,
            chunk_sum / count as f32,
            gpu_sum / count as f32,
            transparent_sum / count as f32,
            gen_sum / count as f32,
            mesh_sum / count as f32,
            water_build_sum / count as f32,
            water_upload_sum / count as f32,
            last.map(|s| s.chunks_gpu).unwrap_or(0),
            last.map(|s| s.chunks_loaded).unwrap_or(0),
            last.map(|s| s.chunks_meshed).unwrap_or(0),
            last.map(|s| s.chunk_upload_ms).unwrap_or(0.0),
        );
    }
}

/// Compute cascaded shadow-map view-projection matrices for the four cascades
/// used by the renderer. Each cascade projects the camera frustum sub-frustum
/// from the sun's POV.
impl crate::EngineApp {
    /// Build the [`voxel_render::MaterialTable`] consumed by the chunk
    /// fragment shader's binding 5 (leaves SSS + wet-edge tint + sun caustics).
    ///
    /// Each `BlockDef` contributes its `material` field to every face-tile
    /// index it owns (six entries from `BlockTextures::tiles`). When two
    /// blocks reference the same texture tile, the LATER block definition
    /// wins; in practice this only happens for special-cased "shared-tile"
    /// blocks like `light_pink` and friends, and the resulting visual is
    /// indistinguishable from the per-block ownership we already encode.
    ///
    /// `water_y / wet_edge / caustics / leaves` are the master scalars from
    /// `GraphicsSettings`, packed into `world_params.wxyz` matching the GLSL
    /// std430 layout in `shaders/chunk.frag`. `water_y` is only the fallback
    /// used before the local surface grid (binding 11) is uploaded.
    /// Re-centre the renderer's voxel grid on the player when they travel a
    /// few chunks, and repopulate it with every loaded chunk. Between recentres
    /// the grid is updated incrementally by the streamer's remesh events.
    /// Refresh the dynamic emissive-light list used by the ray-traced point
    /// lights. Throttled to 4 Hz because it walks every voxel in the nearby
    /// loaded chunks; edits become visible within a quarter second.
    fn refresh_emissive_lights(&mut self, center: glam::Vec3) {
        const MAX_LIGHTS: usize = voxel_render::MAX_EMISSIVE_LIGHTS;
        const SCAN_CHUNK_RADIUS: i32 = 2;
        self.emissive_light_timer -= self.input.frame_time.max(0.0) as f32;
        if self.emissive_light_timer > 0.0 && !self.emissive_lights.is_empty() {
            return;
        }
        self.emissive_light_timer = 0.25;

        let center_block = voxel_core::math::world_to_block(center);
        let mut raw = self
            .world_state
            .world
            .emissive_lights_near(center_block, SCAN_CHUNK_RADIUS);
        raw.sort_by_key(|(p, _, _)| p.distance_squared(center_block));

        let to_linear = |v: u8| (v as f32 / 255.0).powf(2.2);
        self.emissive_lights.clear();
        self.emissive_lights
            .extend(raw.into_iter().take(MAX_LIGHTS).map(
                |(p, color, level)| voxel_render::EmissiveLight {
                    position: [p.x as f32 + 0.5, p.y as f32 + 0.5, p.z as f32 + 0.5],
                    // A torch reaches a little over ten blocks before its
                    // inverse-square contribution is negligible.
                    range: 4.0 + level as f32 * 0.55,
                    color: [
                        to_linear(color[0]),
                        to_linear(color[1]),
                        to_linear(color[2]),
                    ],
                    // Calibrated for the shader's inverse-square falloff so
                    // the 2-block brightness stays close to the old look
                    // while the near field is brighter and the far field falls
                    // away much sooner.
                    intensity: 52.0 * (level as f32 / 15.0).powi(2),
                },
            ));
    }

    fn update_light_grid(&mut self, player_pos: glam::Vec3) {
        const GRID_HALF_XZ: i32 = 96;
        const RECENTER_CHUNKS: i32 = 4;
        let center = voxel_core::math::block_to_chunk(voxel_core::math::world_to_block(player_pos));
        let needs = self.input.light_grid_center.map_or(true, |c| {
            (c.x() - center.x())
                .abs()
                .max((c.y() - center.y()).abs())
                .max((c.z() - center.z()).abs())
                >= RECENTER_CHUNKS
        });
        if !needs {
            return;
        }
        let world = self.world_state.world.clone();
        if let Some(r) = self.render.renderer.as_mut() {
            let chunk = voxel_core::math::chunk_origin(center);
            // Y starts at 0: the grid spans the full 256-block world height.
            let origin = glam::IVec3::new(chunk.x - GRID_HALF_XZ, 0, chunk.z - GRID_HALF_XZ);
            r.reset_light_grid(origin);
            for pos in world.loaded_chunk_positions() {
                if let Some(voxels) = world.gpu_light_voxels(pos) {
                    r.queue_light_chunk(voxel_core::math::chunk_origin(pos), &voxels);
                }
            }
        }
        self.input.light_grid_center = Some(center);
    }

    /// Local light at an entity/held-item position: how much sky reaches it
    /// vertically plus any nearby torch/emissive light with a clear line of
    /// sight. Zero means the object should be renderered pitch black.
    fn local_light_at(
        world: &voxel_world::World,
        lights: &[voxel_render::EmissiveLight],
        pos: glam::Vec3,
    ) -> f32 {
        use voxel_world::registry::BlockKind;

        let x = pos.x.floor() as i32;
        let z = pos.z.floor() as i32;
        let mut y = pos.y.floor() as i32 + 1;
        let mut sky = 1.0f32;
        let registry = world.registry();
        while y < voxel_core::WORLD_HEIGHT_BLOCKS {
            let id = world.get_block(x, y, z);
            if !id.is_air() {
                let def = registry.get(id);
                match def.kind {
                    BlockKind::Solid | BlockKind::Cactus => return 0.0,
                    BlockKind::Liquid => sky *= 0.70,
                    BlockKind::Foliage => sky *= 0.62,
                    BlockKind::Transparent => sky *= 0.86,
                    BlockKind::Air => {}
                }
                if sky < 0.01 {
                    return 0.0;
                }
            }
            y += 1;
        }

        let mut light = sky;
        for l in lights {
            let lp = glam::Vec3::from(l.position);
            // Stale point lights can survive one edit frame on the CPU list.
            // Ignore any whose source voxel is no longer emissive.
            let src = world.get_block(
                lp.x.floor() as i32,
                lp.y.floor() as i32,
                lp.z.floor() as i32,
            );
            if registry.get(src).emission == 0 {
                continue;
            }
            let to_light = lp - pos;
            let d = to_light.length();
            if d <= 0.001 || d >= l.range {
                continue;
            }
            // Match the shader's inverse-square falloff, with a smooth
            // range fade so entity lighting doesn't end in a hard ring.
            let range_t = ((d / l.range - 0.6) / 0.4).clamp(0.0, 1.0);
            let range_fade = 1.0 - range_t * range_t * (3.0 - 2.0 * range_t);
            let atten = range_fade / (0.25 + d * d);
            let contrib = (l.intensity * atten * 0.12).clamp(0.0, 1.0);
            if contrib <= light {
                continue;
            }
            // A wall between the entity and the light blocks it.
            let ray = voxel_core::Ray::new(pos, to_light / d, (d - 0.35).max(0.0));
            if voxel_physics::raycast_voxels(world, ray).is_some() {
                continue;
            }
            light = contrib;
        }
        light.clamp(0.0, 1.0)
    }

    /// Dim a particle/block colour by the local light level, including its
    /// alpha, so break/place dust is invisible in pitch-dark caves.
    fn dim_color(color: [u8; 4], light: f32) -> [u8; 4] {
        let l = light.clamp(0.0, 1.0);
        [
            (color[0] as f32 * l) as u8,
            (color[1] as f32 * l) as u8,
            (color[2] as f32 * l) as u8,
            (color[3] as f32 * l) as u8,
        ]
    }

    /// Build the per-block ray-tracing table (opacity kind, emission and
    /// roughness) indexed by block ID, consumed by `chunk.frag` binding 9.
    pub(crate) fn build_block_light_table(
        reg: &voxel_world::BlockRegistry,
    ) -> voxel_render::BlockLightTable {
        use voxel_render::{BlockLightGpu, BlockLightTable};
        let mut table = BlockLightTable::default();
        let count = reg.count().min(256);
        for i in 0..count {
            let def = reg.get(voxel_core::BlockId(i as u16));
            let kind = match def.kind {
                voxel_world::BlockKind::Air => BlockLightGpu::KIND_AIR,
                voxel_world::BlockKind::Solid | voxel_world::BlockKind::Cactus => {
                    BlockLightGpu::KIND_OPAQUE
                }
                voxel_world::BlockKind::Liquid => BlockLightGpu::KIND_WATER,
                voxel_world::BlockKind::Transparent => BlockLightGpu::KIND_TRANSLUCENT,
                voxel_world::BlockKind::Foliage => BlockLightGpu::KIND_FOLIAGE,
            };
            let roughness = match kind {
                BlockLightGpu::KIND_OPAQUE => 235,
                BlockLightGpu::KIND_FOLIAGE => 205,
                BlockLightGpu::KIND_TRANSLUCENT => 55,
                BlockLightGpu::KIND_WATER => 30,
                _ => 255,
            };
            table.blocks[i] = BlockLightGpu::new(
                kind,
                def.emission,
                def.emission_color,
                roughness,
                [def.map_color[0], def.map_color[1], def.map_color[2]],
            );
        }
        table
    }

    pub(crate) fn build_material_table_from_registry(
        reg: &voxel_world::BlockRegistry,
        water_y: f32,
        wet_edge: f32,
        caustics: f32,
        leaves: f32,
    ) -> voxel_render::MaterialTable {
        use voxel_render::{BlockMaterialGpu, MaterialTable, TILE_MATERIAL_TABLE_LEN};
        let mut table = MaterialTable::empty();
        let count = reg.count();
        for i in 0..count {
            let def = reg.get(voxel_core::BlockId(i as u16));
            let m = def.material;
            let gpu = BlockMaterialGpu::pack(
                m.flags,
                m.roughness,
                m.emissive,
                m.sss_tint,
                m.wet_tint,
                m.absorption,
            );
            for &tile in &def.textures.tiles {
                let idx = tile as usize;
                if idx < TILE_MATERIAL_TABLE_LEN {
                    table.materials[idx] = gpu;
                }
            }
        }
        table.world_params = [water_y, wet_edge, caustics, leaves];
        table
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec3;
    use voxel_core::ChunkPos;
    use voxel_world::{Chunk, World};

    #[test]
    fn entity_light_is_pitch_black_under_a_solid_roof() {
        let world = World::new(0);
        let cp = ChunkPos::new(0, 0, 0);
        let mut chunk = Chunk::new(cp);
        let stone = world.registry().id_of("stone").unwrap();
        chunk.set(0, 5, 0, stone);
        world.insert_chunk(cp, chunk);

        let light = crate::EngineApp::local_light_at(
            &world,
            &[],
            Vec3::new(0.5, 2.0, 0.5),
        );
        assert_eq!(light, 0.0, "a solid roof must block all local light");
    }

    #[test]
    fn entity_light_is_full_under_open_sky() {
        let world = World::new(0);
        let cp = ChunkPos::new(0, 0, 0);
        world.insert_chunk(cp, Chunk::new(cp));

        let light = crate::EngineApp::local_light_at(
            &world,
            &[],
            Vec3::new(0.5, 2.0, 0.5),
        );
        assert_eq!(light, 1.0, "open sky must fully light an entity");
    }
}


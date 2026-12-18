//! `World` — the shared facade over chunk storage, block registry, terrain
//! generation, and chunk meshes. Safe to share across threads via `Arc`; all
//! mutation goes through internal `RwLock`s.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use parking_lot::{Mutex, RwLock};

use glam::{IVec2, IVec3};
use voxel_core::{
    math::{block_to_chunk, chunk_origin, ChunkPos},
    BlockId, BlockPos, CHUNK_SIZE, WORLD_HEIGHT_BLOCKS,
};

use crate::schematic::{SchematicEntity, SchematicId};
use crate::water::{
    column_from_meta, infer_kind, water_vertex_info_from_bodies, WaterColumn, WaterColumnMeta,
    WaterKind, WaterSample, WaterVertexInfo, MAX_FLOW_SPEED,
};
use crate::{chunk::Chunk, gen::TerrainGenerator, registry::BlockRegistry};

/// Number of shards for the chunk storage. Must be a power of two.
const NUM_SHARDS: usize = 16;
const SHARD_MASK: usize = NUM_SHARDS - 1;

/// Sharded chunk storage: splits the chunk map across N independent `RwLock`s
/// so concurrent readers/writers hitting different regions of the world don't
/// contend on the same lock. The shard is selected by hashing the chunk
/// position.
pub struct ShardedChunks {
    shards: [RwLock<HashMap<ChunkPos, Chunk>>; NUM_SHARDS],
}

impl ShardedChunks {
    fn new() -> Self {
        // `HashMap::new()` is const-capable in recent Rust; build the array
        // with a small loop to avoid needing `MaybeUninit`.
        let mut shards: Vec<RwLock<HashMap<ChunkPos, Chunk>>> = Vec::with_capacity(NUM_SHARDS);
        for _ in 0..NUM_SHARDS {
            shards.push(RwLock::new(HashMap::new()));
        }
        // Convert `Vec` → `[T; N]` via `try_into()`.
        let vec: Vec<RwLock<HashMap<ChunkPos, Chunk>>> = shards;
        let arr: [RwLock<HashMap<ChunkPos, Chunk>>; NUM_SHARDS] =
            vec.try_into().unwrap_or_else(|_| {
                panic!("shard count mismatch");
            });
        Self { shards: arr }
    }

    #[inline]
    fn shard_index(pos: ChunkPos) -> usize {
        // Simple hash: XOR the coordinate components and mask to shard count.
        let h = (pos.x() as usize).wrapping_mul(0x9e3779b9)
            ^ (pos.y() as usize).wrapping_mul(0x85ebca6b)
            ^ (pos.z() as usize).wrapping_mul(0xc2b2ae35);
        h & SHARD_MASK
    }

    /// Read-only access to the shard containing `pos`.
    #[inline]
    pub fn read_shard(
        &self,
        pos: ChunkPos,
    ) -> parking_lot::RwLockReadGuard<'_, HashMap<ChunkPos, Chunk>> {
        self.shards[Self::shard_index(pos)].read()
    }

    /// Write access to the shard containing `pos`.
    #[inline]
    pub fn write_shard(
        &self,
        pos: ChunkPos,
    ) -> parking_lot::RwLockWriteGuard<'_, HashMap<ChunkPos, Chunk>> {
        self.shards[Self::shard_index(pos)].write()
    }

    /// Read access to ALL shards (for operations like `all_loaded_chunks`).
    /// Caller must be careful not to deadlock by holding multiple shard reads.
    pub fn read_all(&self) -> Vec<parking_lot::RwLockReadGuard<'_, HashMap<ChunkPos, Chunk>>> {
        self.shards.iter().map(|s| s.read()).collect()
    }

    /// Total number of loaded chunks across all shards.
    pub fn len(&self) -> usize {
        self.shards.iter().map(|s| s.read().len()).sum()
    }

    /// True if no chunks are loaded.
    pub fn is_empty(&self) -> bool {
        self.shards.iter().all(|s| s.read().is_empty())
    }
}

pub(crate) enum ConditionalBlockWrite {
    Unloaded,
    Skipped,
    Changed(BlockId),
}

/// Two water runs closer than this are contiguous slices of the same body.
const WATER_BODY_EPS: f32 = 0.05;

/// Sort bodies from highest surface to lowest and merge contiguous or
/// overlapping runs. The top run's body metadata wins, which preserves the
/// lake/ocean classification when a lower chunk supplies the rest of a deep
/// body. Separated runs stay independent cave aquifers.
fn normalize_water_bodies(mut bodies: Vec<WaterColumn>) -> Vec<WaterColumn> {
    bodies.sort_by(|a, b| b.surface_y.total_cmp(&a.surface_y));
    let mut out: Vec<WaterColumn> = Vec::with_capacity(bodies.len());
    for body in bodies {
        if let Some(last) = out.last_mut() {
            // `surface_y` carries the two-pixel inset, but connectivity is a
            // property of the raw voxel runs: a lower run that fills its top
            // voxel up to the upper run's bed is part of the same body.
            if body.top_y() >= last.bed_y - WATER_BODY_EPS {
                last.bed_y = last.bed_y.min(body.bed_y);
                continue;
            }
        }
        out.push(body);
    }
    out
}

pub struct World {
    seed: i32,
    reg: Arc<BlockRegistry>,
    gen: Arc<TerrainGenerator>,
    pub(crate) chunks: ShardedChunks,
    /// Positions of chunks with a finished mesh. The mesh data itself
    /// travels to the renderer via `ChunkStreamEvent::MeshReady`; the world
    /// only tracks which chunks are meshed (for counts / debug overlays).
    meshes: RwLock<HashSet<ChunkPos>>,
    /// Live water bodies keyed by world `(x, z)`. Each entry contains every
    /// disjoint body in that vertical column, sorted from highest surface to
    /// lowest. Keeping all bodies (not just the top one) is what makes a cave
    /// aquifer below a lake/ocean visible to physics.
    water_columns: RwLock<HashMap<IVec2, Vec<WaterColumn>>>,
    /// Accumulated time driving the analytic wave/current field. Advanced by
    /// `tick_water` and sampled by both physics and the shader.
    water_time: RwLock<f32>,
    /// Registry of named schematics pasted into this world. Each entry
    /// is the post-paste metadata (origin / rotation / mirror / bounds)
    /// plus a count of distinct blocks actually written. Lives behind a
    /// `RwLock` because paste operations can come from any system or
    /// network thread and list-snapshot reads are common from the UI.
    ///
    /// `pub(crate)` because sibling modules inside `voxel-world`
    /// (notably `schematic::impl World { paste_schematic, … }`) need to
    /// read/write this map; keeping it private to `world.rs` while
    /// letting methods live in `schematic.rs` would otherwise require
    /// a separate accessor layer for every operation.
    pub(crate) schematic_entities: RwLock<HashMap<SchematicId, SchematicEntity>>,
    /// Dirty 8³ mesh sections per chunk. Edits mark the section they touch
    /// plus any adjacent section/chunk whose border sample changed. The
    /// streamer takes (and clears) this mask when it remeshes a chunk.
    section_dirty: Mutex<HashMap<ChunkPos, u8>>,
}

/// Immutable snapshot used by the CPU mesher. All hot-path samplers read this
/// owned data instead of taking chunk/water locks per voxel.
pub struct ChunkMeshSnapshot {
    pub chunk: Chunk,
    neighbours: HashMap<ChunkPos, Chunk>,
    loaded: HashSet<ChunkPos>,
    water_columns: HashMap<IVec2, Vec<WaterColumn>>,
    water_id: Option<BlockId>,
    seed: i32,
}

impl ChunkMeshSnapshot {
    #[inline]
    pub fn sample(&self, x: i32, y: i32, z: i32) -> BlockId {
        if !(0..WORLD_HEIGHT_BLOCKS).contains(&y) {
            return BlockId::AIR;
        }
        let cp = block_to_chunk(IVec3::new(x, y, z));
        match self.neighbours.get(&cp) {
            Some(c) => c.get(
                x.rem_euclid(CHUNK_SIZE),
                y.rem_euclid(CHUNK_SIZE),
                z.rem_euclid(CHUNK_SIZE),
            ),
            None => BlockId::AIR,
        }
    }

    #[inline]
    pub fn sample_loaded(&self, x: i32, y: i32, z: i32) -> bool {
        self.loaded
            .contains(&block_to_chunk(IVec3::new(x, y, z)))
    }

    /// True if the target chunk contains any water voxel. Computed once per
    /// mesh snapshot instead of rescanning 4096 blocks for every section.
    pub fn has_water(&self) -> bool {
        let Some(water_id) = self.water_id else {
            return false;
        };
        for y in 0..CHUNK_SIZE {
            for z in 0..CHUNK_SIZE {
                for x in 0..CHUNK_SIZE {
                    if self.chunk.get(x, y, z) == water_id {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Render-side water description using the snapshot's block IDs and
    /// 18×18 water-column strip. Mirrors `World::water_vertex_info` without
    /// any RwLock traffic.
    pub fn water_vertex_info(&self, x: i32, y: i32, z: i32) -> WaterVertexInfo {
        let id = self.sample(x, y, z);
        if id.is_air() {
            return WaterVertexInfo::default();
        }
        let Some(water_id) = self.water_id else {
            return WaterVertexInfo::default();
        };
        if id != water_id {
            return WaterVertexInfo {
                fill: 255,
                surface: true,
                ..Default::default()
            };
        }
        let bodies = self
            .water_columns
            .get(&IVec2::new(x, z))
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        water_vertex_info_from_bodies(y, self.sample(x, y + 1, z) == water_id, bodies)
    }

    /// Content hash of a section's meshing input. The old path performed 1000
    /// lock-taking `World::get_block` calls per section; the snapshot makes it
    /// a pure array/hash-map read.
    pub fn section_cache_hash(
        &self,
        pos: ChunkPos,
        section: u8,
        registry_fp: u64,
    ) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.seed.hash(&mut h);
        pos.x().hash(&mut h);
        pos.y().hash(&mut h);
        pos.z().hash(&mut h);
        section.hash(&mut h);
        registry_fp.hash(&mut h);
        let base = IVec3::new(
            (section as i32 & 1) * 8,
            ((section as i32 >> 1) & 1) * 8,
            ((section as i32 >> 2) & 1) * 8,
        );
        let origin = chunk_origin(pos);
        for y in -1..=8 {
            for z in -1..=8 {
                for x in -1..=8 {
                    self.sample(origin.x + base.x + x, origin.y + base.y + y, origin.z + base.z + z)
                        .0
                        .hash(&mut h);
                }
            }
        }
        h.finish()
    }
}

impl World {
    pub fn new(seed: i32) -> Arc<Self> {
        Self::new_with_path(seed, None)
    }

    /// Create a world, optionally loading block definitions from a JSON file
    /// at `assets_path/blocks/blocks.json`. Falls back to built-in blocks if
    /// the path is `None` or the file doesn't exist.
    pub fn new_with_path(seed: i32, assets_path: Option<&std::path::Path>) -> Arc<Self> {
        let reg = match assets_path {
            Some(path) => {
                let loader = voxel_assets::AssetLoader::new(path);
                match loader.load_blocks() {
                    Ok(blocks) => {
                        log::info!("loaded {} blocks from {}", blocks.len(), path.display());
                        Arc::new(BlockRegistry::from_assets(&blocks))
                    }
                    Err(e) => {
                        log::warn!(
                            "failed to load blocks from {}: {e}. Using builtins.",
                            path.display()
                        );
                        Arc::new(BlockRegistry::with_builtins())
                    }
                }
            }
            None => Arc::new(BlockRegistry::with_builtins()),
        };
        let gen = Arc::new(TerrainGenerator::new(seed));
        Arc::new(Self {
            seed,
            reg,
            gen,
            chunks: ShardedChunks::new(),
            meshes: RwLock::new(HashSet::new()),
            water_columns: RwLock::new(HashMap::new()),
            water_time: RwLock::new(0.0),
            schematic_entities: RwLock::new(HashMap::new()),
            section_dirty: Mutex::new(HashMap::new()),
        })
    }

    pub fn seed(&self) -> i32 {
        self.seed
    }
    pub fn registry(&self) -> Arc<BlockRegistry> {
        self.reg.clone()
    }
    pub fn terrain(&self) -> Arc<TerrainGenerator> {
        self.gen.clone()
    }

    // --- chunk storage -----------------------------------------------------

    pub fn insert_chunk(&self, pos: ChunkPos, mut chunk: Chunk) {
        self.section_dirty.lock().remove(&pos);
        chunk.pos = pos;
        // Replacing a generated chunk (the structure pass) is the common case
        // after startup. It must not rescan all 256 water columns: compare the
        // old and new metadata and refresh only columns that actually changed.
        let old_meta = {
            let chunks = self.chunks.read_shard(pos);
            chunks
                .get(&pos)
                .map(|old| old.water_meta_data().to_vec())
        };
        let replacing = old_meta.is_some();
        let columns = if replacing {
            Vec::new()
        } else {
            self.scan_chunk_water(pos, &chunk)
        };
        let changed_columns: Vec<(i32, i32)> = old_meta
            .as_ref()
            .map(|old| {
                let new = chunk.water_meta_data();
                old.iter()
                    .zip(new.iter())
                    .enumerate()
                    .filter_map(|(i, (a, b))| (a != b).then_some((i / CHUNK_SIZE as usize, i % CHUNK_SIZE as usize)))
                    .map(|(lx, lz)| (lx as i32, lz as i32))
                    .collect()
            })
            .unwrap_or_default();
        self.chunks.write_shard(pos).insert(pos, chunk);

        if replacing {
            if changed_columns.is_empty() {
                return;
            }
            let origin = chunk_origin(pos);
            for (lx, lz) in changed_columns {
                self.refresh_water_column(origin.x + lx, origin.z + lz);
            }
            return;
        }

        // Register every disjoint body in the chunk. Contiguous slices of the
        // same body loaded in adjacent vertical chunks are merged; separated
        // cave pools stay as additional bodies instead of being dropped.
        if !columns.is_empty() {
            let mut map = self.water_columns.write();
            for (key, column) in columns {
                let bodies = map.entry(key).or_default();
                bodies.push(column);
                *bodies = normalize_water_bodies(std::mem::take(bodies));
            }
        }
    }

    /// Fraction of an axis-aligned box occupied by water. The topmost water
    /// voxel in a column uses the body's continuous surface height (and its
    /// analytic wave field) instead of a flow level, so shallow water and
    /// wave troughs affect physics only when the box actually intersects the
    /// moving surface.
    pub fn water_submersion(&self, min: glam::Vec3, max: glam::Vec3) -> f32 {
        let size = max - min;
        let volume = size.x * size.y * size.z;
        if !volume.is_finite() || volume <= 0.0 {
            return 0.0;
        }
        let min_block = voxel_core::math::world_to_block(min);
        let max_block = voxel_core::math::world_to_block(max - glam::Vec3::splat(0.001));
        let time = self.water_time();
        let columns = self.water_columns.read();
        let mut submerged_volume = 0.0;
        // Integrate every body in each horizontal column. A wave crest above
        // the top water voxel still counts, and a cave aquifer below a lake or
        // ocean contributes separately instead of being hidden by the top
        // body's bed.
        for bz in min_block.z..=max_block.z {
            for bx in min_block.x..=max_block.x {
                let Some(bodies) = columns.get(&IVec2::new(bx, bz)) else {
                    continue;
                };
                let overlap_x = (max.x.min(bx as f32 + 1.0) - min.x.max(bx as f32)).max(0.0);
                let overlap_z = (max.z.min(bz as f32 + 1.0) - min.z.max(bz as f32)).max(0.0);
                for column in bodies {
                    let surface = column.surface_at(bx as f32 + 0.5, bz as f32 + 0.5, time);
                    let overlap_y = (max.y.min(surface) - min.y.max(column.bed_y)).max(0.0);
                    submerged_volume += overlap_x * overlap_y * overlap_z;
                }
            }
        }
        (submerged_volume / volume).clamp(0.0, 1.0)
    }

    pub fn remove_chunk(&self, pos: ChunkPos) {
        let removed = self.chunks.write_shard(pos).remove(&pos);
        self.meshes.write().remove(&pos);
        self.section_dirty.lock().remove(&pos);

        // Removing a slice can expose or shorten a water body only where the
        // removed chunk actually owned water metadata. Most chunks (air or
        // deep stone) have none; the old unconditional 256-column refresh was
        // the source of large unload hitches.
        let Some(removed) = removed else {
            return;
        };
        let origin = chunk_origin(pos);
        for lx in 0..CHUNK_SIZE {
            for lz in 0..CHUNK_SIZE {
                if removed.water_meta(lx, lz).is_some() {
                    self.refresh_water_column(origin.x + lx, origin.z + lz);
                }
            }
        }
    }

    /// Record that the chunk at `pos` has a finished mesh. The world does not
    /// store mesh data itself — the bundle travels to the renderer via
    /// `ChunkStreamEvent::MeshReady`; this map only tracks which positions
    /// are meshed (for counts and debug overlays).
    pub fn insert_mesh(&self, pos: ChunkPos) {
        self.meshes.write().insert(pos);
    }

    pub fn loaded_chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// Non-air block count of a loaded chunk, or 0 when it is not loaded.
    /// The streamer uses this to skip meshing chunks that cannot produce any
    /// faces (empty air sections above and below the terrain).
    pub fn chunk_non_air(&self, pos: ChunkPos) -> usize {
        let chunks = self.chunks.read_shard(pos);
        chunks.get(&pos).map_or(0, |c| c.non_air_count())
    }

    /// True when every block in the chunk is opaque and every block of all
    /// six neighbouring border layers is loaded and opaque. Such a chunk is
    /// completely sealed: no face can ever be visible, so the streamer can
    /// mark it meshed without running the greedy mesher at all.
    ///
    /// Scans at most 4096 + 6×256 blocks and never holds two shard locks at
    /// once, so it is safe to call from the meshing worker.
    pub fn chunk_is_enclosed(&self, pos: ChunkPos) -> bool {
        const S: usize = CHUNK_SIZE as usize;
        {
            let chunks = self.chunks.read_shard(pos);
            let Some(chunk) = chunks.get(&pos) else {
                return false;
            };
            if chunk.non_air_count() != S * S * S {
                return false;
            }
            for ly in 0..CHUNK_SIZE {
                for lz in 0..CHUNK_SIZE {
                    for lx in 0..CHUNK_SIZE {
                        if !self.reg.get(chunk.get(lx, ly, lz)).opaque {
                            return false;
                        }
                    }
                }
            }
        }
        for (dx, dy, dz) in [
            (-1, 0, 0),
            (1, 0, 0),
            (0, -1, 0),
            (0, 1, 0),
            (0, 0, -1),
            (0, 0, 1),
        ] {
            let npos = ChunkPos::new(pos.x() + dx, pos.y() + dy, pos.z() + dz);
            let chunks = self.chunks.read_shard(npos);
            let Some(n) = chunks.get(&npos) else {
                return false;
            };
            let mut sealed = true;
            for v in 0..CHUNK_SIZE {
                for u in 0..CHUNK_SIZE {
                    // Sample the neighbour's layer touching this chunk.
                    let (x, y, z) = match (dx, dy, dz) {
                        (-1, 0, 0) => (S as i32 - 1, v, u),
                        (1, 0, 0) => (0, v, u),
                        (0, -1, 0) => (u, S as i32 - 1, v),
                        (0, 1, 0) => (u, 0, v),
                        (0, 0, -1) => (u, v, S as i32 - 1),
                        _ => (u, v, 0),
                    };
                    if !self.reg.get(n.get(x, y, z)).opaque {
                        sealed = false;
                        break;
                    }
                }
                if !sealed {
                    break;
                }
            }
            if !sealed {
                return false;
            }
        }
        true
    }
    pub fn meshed_chunk_count(&self) -> usize {
        self.meshes.read().len()
    }

    /// Number of live water-surface columns across loaded chunks.
    pub fn water_column_count(&self) -> usize {
        self.water_columns.read().len()
    }

    /// True when a chunk contains geometry the compute mesher cannot produce:
    /// animated liquids, foliage crosses, or inset cacti. Such chunks stay on
    /// the CPU mesher even when the GPU path is enabled.
    pub fn chunk_needs_cpu_mesher(&self, pos: ChunkPos) -> bool {
        let chunks = self.chunks.read_shard(pos);
        let Some(chunk) = chunks.get(&pos) else {
            return false;
        };
        for ly in 0..CHUNK_SIZE {
            for lz in 0..CHUNK_SIZE {
                for lx in 0..CHUNK_SIZE {
                    let def = self.reg.get(chunk.get(lx, ly, lz));
                    if matches!(
                        def.kind,
                        crate::registry::BlockKind::Liquid
                            | crate::registry::BlockKind::Foliage
                            | crate::registry::BlockKind::Cactus
                    ) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// True if a chunk contains any water voxel. Used by the streamer to keep
    /// animated water on the CPU mesher instead of the naive GPU mesher.
    pub fn chunk_has_water(&self, pos: ChunkPos) -> bool {
        let Some(water_id) = self.reg.id_of("water") else {
            return false;
        };
        let chunks = self.chunks.read_shard(pos);
        let Some(chunk) = chunks.get(&pos) else {
            return false;
        };
        for ly in 0..CHUNK_SIZE {
            for lz in 0..CHUNK_SIZE {
                for lx in 0..CHUNK_SIZE {
                    if chunk.get(lx, ly, lz) == water_id {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Get all loaded chunks (for save).
    pub fn all_loaded_chunks(&self) -> Vec<(ChunkPos, Chunk)> {
        let mut result = Vec::new();
        for shard in self.chunks.shards.iter() {
            let guard = shard.read();
            for (&cp, c) in guard.iter() {
                result.push((cp, c.clone()));
            }
        }
        result
    }

    /// Insert multiple chunks (for load).
    pub fn insert_chunks(&self, chunks: Vec<(ChunkPos, Chunk)>) {
        for (cp, chunk) in chunks {
            self.insert_chunk(cp, chunk);
        }
    }

    /// True if a chunk is loaded (generated) at the given chunk position.
    pub fn is_chunk_loaded(&self, pos: ChunkPos) -> bool {
        self.chunks.read_shard(pos).contains_key(&pos)
    }

    /// Chunk debug info for the minimap visualization.
    /// Returns (loaded, dirty, palette_mode, has_mesh).
    pub fn chunk_debug_info(&self, pos: ChunkPos) -> (bool, bool, bool, bool) {
        let loaded = {
            let chunks = self.chunks.read_shard(pos);
            match chunks.get(&pos) {
                Some(c) => (true, c.dirty, c.is_palette_mode()),
                None => return (false, false, false, false),
            }
        };
        let has_mesh = self.meshes.read().contains(&pos);
        (loaded.0, loaded.1, loaded.2, has_mesh)
    }

    /// Batch version: acquires chunks + meshes locks once for an entire minimap grid.
    pub fn chunk_debug_info_batch(
        &self,
        center: ChunkPos,
        half: i32,
    ) -> Vec<(ChunkPos, bool, bool, bool, bool)> {
        let mut result = Vec::with_capacity(((half * 2 + 1) * (half * 2 + 1)) as usize);
        let meshes = self.meshes.read();
        for dx in -half..=half {
            for dz in -half..=half {
                let pos = ChunkPos::new(center.x() + dx, 0, center.z() + dz);
                let (loaded, dirty, palette_mode) = {
                    let chunks = self.chunks.read_shard(pos);
                    match chunks.get(&pos) {
                        Some(c) => (true, c.dirty, c.is_palette_mode()),
                        None => (false, false, false),
                    }
                };
                let has_mesh = meshes.contains(&pos);
                result.push((pos, loaded, dirty, palette_mode, has_mesh));
            }
        }
        result
    }

    /// True if the chunk containing the given world block position is loaded.
    pub fn is_block_loaded(&self, x: i32, y: i32, z: i32) -> bool {
        if !(0..WORLD_HEIGHT_BLOCKS).contains(&y) {
            return false;
        }
        self.is_chunk_loaded(block_to_chunk(IVec3::new(x, y, z)))
    }

    // --- block queries -----------------------------------------------------

    /// Get a block by world coordinate. Returns air for unloaded chunks or Y
    /// out of range (so the world looks "empty" where data isn't loaded yet).
    pub fn get_block(&self, x: i32, y: i32, z: i32) -> BlockId {
        if !(0..WORLD_HEIGHT_BLOCKS).contains(&y) {
            return BlockId::AIR;
        }
        let cp = block_to_chunk(IVec3::new(x, y, z));
        let chunks = self.chunks.read_shard(cp);
        let Some(chunk) = chunks.get(&cp) else {
            return BlockId::AIR;
        };
        let origin = chunk_origin(cp);
        chunk.get(x - origin.x, y - origin.y, z - origin.z)
    }

    /// Get a read reference to the chunks storage for batch access.
    /// The caller must not hold this longer than necessary to avoid blocking writers.
    pub fn chunks_ref(&self) -> &ShardedChunks {
        &self.chunks
    }

    /// Get a reference to the block registry.
    pub fn registry_ref(&self) -> &BlockRegistry {
        &self.reg
    }
    #[inline]
    pub fn get_block_guarded(
        chunks: &std::collections::HashMap<ChunkPos, Chunk>,
        x: i32,
        y: i32,
        z: i32,
    ) -> BlockId {
        if !(0..WORLD_HEIGHT_BLOCKS).contains(&y) {
            return BlockId::AIR;
        }
        let cp = block_to_chunk(IVec3::new(x, y, z));
        let Some(chunk) = chunks.get(&cp) else {
            return BlockId::AIR;
        };
        let origin = chunk_origin(cp);
        chunk.get(x - origin.x, y - origin.y, z - origin.z)
    }

    /// Check solidity using a pre-acquired chunks read guard.
    #[inline]
    pub fn is_solid_guarded(
        chunks: &std::collections::HashMap<ChunkPos, Chunk>,
        reg: &BlockRegistry,
        x: i32,
        y: i32,
        z: i32,
    ) -> bool {
        let id = Self::get_block_guarded(chunks, x, y, z);
        reg.is_solid(id)
    }

    /// Set a block without extra bookkeeping. Returns true on success.
    ///
    /// Used by world generation when placing many blocks (e.g. tree leaves
    /// spilling across chunk borders).
    pub fn set_block_no_light(&self, x: i32, y: i32, z: i32, id: BlockId) -> bool {
        if !(0..WORLD_HEIGHT_BLOCKS).contains(&y) {
            return false;
        }
        let cp = block_to_chunk(IVec3::new(x, y, z));
        let origin = chunk_origin(cp);
        let lx = x - origin.x;
        let ly = y - origin.y;
        let lz = z - origin.z;

        let mut chunks = self.chunks.write_shard(cp);
        let Some(chunk) = chunks.get_mut(&cp) else {
            return false;
        };
        chunk.set(lx, ly, lz, id);
        true
    }

    /// Set a block by world coordinate. Returns true if its chunk is loaded.
    /// Editing water (or ground under it) refreshes that column's registered
    /// surface immediately; there is no flow solver to tick.
    pub fn set_block(&self, x: i32, y: i32, z: i32, id: BlockId) -> bool {
        if !(0..WORLD_HEIGHT_BLOCKS).contains(&y) {
            return false;
        }
        match self.set_block_if(x, y, z, id, crate::volume::BlockPredicate::Any) {
            ConditionalBlockWrite::Unloaded => false,
            ConditionalBlockWrite::Skipped => true,
            ConditionalBlockWrite::Changed(_) => true,
        }
    }

    /// Conditionally replace a block, evaluating the built-in predicate
    /// against the current value while holding the owning chunk's write lock.
    /// Returns `Skipped` if the value already equals `id` or the predicate
    /// rejects it.
    pub(crate) fn set_block_if(
        &self,
        x: i32,
        y: i32,
        z: i32,
        id: BlockId,
        predicate: crate::volume::BlockPredicate,
    ) -> ConditionalBlockWrite {
        if !(0..WORLD_HEIGHT_BLOCKS).contains(&y) {
            return ConditionalBlockWrite::Unloaded;
        }
        let cp = block_to_chunk(IVec3::new(x, y, z));
        let origin = chunk_origin(cp);
        let lx = x - origin.x;
        let ly = y - origin.y;
        let lz = z - origin.z;

        let old = {
            let mut chunks = self.chunks.write_shard(cp);
            let Some(chunk) = chunks.get_mut(&cp) else {
                return ConditionalBlockWrite::Unloaded;
            };
            let old = chunk.get(lx, ly, lz);
            if old == id || !predicate.matches(old) {
                return ConditionalBlockWrite::Skipped;
            }
            chunk.set(lx, ly, lz, id);
            old
        };

        // Water metadata is per column: recompute the registered surface when
        // the edit touches water or an existing water body. This keeps the
        // physics/render queries in sync without a BFS flow pass.
        let water_related = self
            .reg
            .id_of("water")
            .is_some_and(|water_id| old == water_id || id == water_id)
            || self.water_column_at(x, z).is_some();
        if water_related {
            self.refresh_water_column(x, z);
        }
        self.mark_sections_dirty(cp, lx, ly, lz, water_related);
        ConditionalBlockWrite::Changed(old)
    }

    /// Record the 8³ sections whose mesh depends on one block edit. Besides
    /// the owning section this marks the section on the other side of an
    /// internal section boundary, and the border section of each adjacent
    /// chunk. Water can change a whole column, so it dirties the full chunk
    /// and its six face neighbours.
    fn mark_sections_dirty(
        &self,
        cp: ChunkPos,
        lx: i32,
        ly: i32,
        lz: i32,
        water_related: bool,
    ) {
        let mut dirty = self.section_dirty.lock();
        let mut mark = |pos: ChunkPos, mask: u8| {
            *dirty.entry(pos).or_insert(0) |= mask;
        };
        if water_related {
            mark(cp, 0xFF);
            for (dx, dy, dz) in [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)] {
                mark(ChunkPos::new(cp.x() + dx, cp.y() + dy, cp.z() + dz), 0xFF);
            }
            return;
        }
        let sec = |x: i32, y: i32, z: i32| -> u8 {
            ((x / 8) | ((y / 8) << 1) | ((z / 8) << 2)) as u8
        };
        mark(cp, 1u8 << sec(lx, ly, lz));
        // Internal section boundaries: the neighbouring section samples this
        // block in its one-voxel padding shell.
        if lx == 7 {
            mark(cp, 1u8 << sec(lx + 1, ly, lz));
        } else if lx == 8 {
            mark(cp, 1u8 << sec(lx - 1, ly, lz));
        }
        if ly == 7 {
            mark(cp, 1u8 << sec(lx, ly + 1, lz));
        } else if ly == 8 {
            mark(cp, 1u8 << sec(lx, ly - 1, lz));
        }
        if lz == 7 {
            mark(cp, 1u8 << sec(lx, ly, lz + 1));
        } else if lz == 8 {
            mark(cp, 1u8 << sec(lx, ly, lz - 1));
        }
        // Chunk borders: the adjacent chunk's border section samples it.
        let mut border = |dx: i32, dy: i32, dz: i32, x: i32, y: i32, z: i32| {
            let n = ChunkPos::new(cp.x() + dx, cp.y() + dy, cp.z() + dz);
            mark(n, 1u8 << sec(x, y, z));
        };
        if lx == 0 {
            border(-1, 0, 0, 15, ly, lz);
        } else if lx == 15 {
            border(1, 0, 0, 0, ly, lz);
        }
        if ly == 0 && cp.y() > 0 {
            border(0, -1, 0, lx, 15, lz);
        } else if ly == 15 {
            border(0, 1, 0, lx, 0, lz);
        }
        if lz == 0 {
            border(0, 0, -1, lx, ly, 15);
        } else if lz == 15 {
            border(0, 0, 1, lx, ly, 0);
        }
    }

    /// Take (and clear) the dirty-section mask for a chunk. `None` means no
    /// edit information is available, so the caller should rebuild all 8.
    pub fn take_dirty_sections(&self, pos: ChunkPos) -> Option<u8> {
        self.section_dirty.lock().remove(&pos)
    }

    /// Content hash of one section's meshing input: the 8³ cells plus the
    /// one-voxel padding shell, the world seed, and a registry fingerprint.
    /// Used as the validation tag for the on-disk section mesh cache.
    pub fn section_cache_hash(&self, pos: ChunkPos, section: u8, registry_fp: u64) -> u64 {
        self.mesh_snapshot(pos)
            .section_cache_hash(pos, section, registry_fp)
    }

    /// Convenience: set a block and report the owning chunk position, if any.
    pub fn set_block_world(&self, pos: BlockPos, id: BlockId) -> Option<ChunkPos> {
        if self.set_block(pos.0.x, pos.0.y, pos.0.z, id) {
            Some(block_to_chunk(pos.0))
        } else {
            None
        }
    }

    /// True if the block at (x,y,z) is collidable per the registry.
    pub fn is_solid(&self, x: i32, y: i32, z: i32) -> bool {
        let id = self.get_block(x, y, z);
        self.reg.is_solid(id)
    }

    // --- water queries ---------------------------------------------------

    /// Current water-field time in seconds (drives waves and currents).
    #[inline]
    pub fn water_time(&self) -> f32 {
        *self.water_time.read()
    }

    /// Advance the analytic water field by `dt`. There is no per-voxel flow
    /// solver anymore: waves and currents are evaluated from the body state,
    /// so this only advances the clock. Returns the set of chunks that need a
    /// remesh (always empty; the API is kept for the engine's fixed-step loop).
    pub fn tick_water(&self, dt: f32) -> HashSet<ChunkPos> {
        if dt.is_finite() && dt > 0.0 {
            let mut t = self.water_time.write();
            *t = (*t + dt) % 100_000.0;
        }
        HashSet::new()
    }

    /// Highest water body in the world column at `(x, z)`.
    pub fn water_column_at(&self, x: i32, z: i32) -> Option<WaterColumn> {
        self.water_bodies_at(x, z).into_iter().next()
    }

    /// Every disjoint water body in the column, sorted highest surface first.
    pub fn water_bodies_at(&self, x: i32, z: i32) -> Vec<WaterColumn> {
        self.water_columns
            .read()
            .get(&IVec2::new(x, z))
            .cloned()
            .unwrap_or_default()
    }

    /// Fill a row-major `size x size` grid of local water bodies for the
    /// chunk shader's caustics / wet-edge shader path.
    ///
    /// Each cell contains [`crate::water::WATER_SURFACE_LAYERS`] body records:
    /// surface, bed, kind, wave amplitude, flow angle and rapids. The shader
    /// traces refracted sunlight through that wave field, so the metadata is
    /// part of the same upload as the heights. Positive surface values are
    /// real water bodies; negative surfaces mark dry wet-edge fringe cells
    /// (the bed stores the fringe height). Layers are ordered highest surface
    /// first, so a cave aquifer below a lake/ocean is still present in the
    /// second layer.
    ///
    /// `out` must contain at least `size * size *
    /// WATER_SURFACE_FLOATS_PER_CELL` entries.
    pub fn fill_water_surface_grid(
        &self,
        origin_x: i32,
        origin_z: i32,
        size: usize,
        out: &mut [f32],
    ) {
        use crate::water::{
            WATER_SURFACE_FLOATS_PER_CELL, WATER_SURFACE_FLOATS_PER_LAYER,
            WATER_SURFACE_LAYERS, WATER_SURFACE_NONE,
        };
        let cells = size.saturating_mul(size);
        let floats = cells.saturating_mul(WATER_SURFACE_FLOATS_PER_CELL);
        if size == 0 || out.len() < floats {
            return;
        }
        out[..floats].fill(WATER_SURFACE_NONE);

        {
            let columns = self.water_columns.read();
            for lz in 0..size {
                for lx in 0..size {
                    let Some(bodies) =
                        columns.get(&IVec2::new(origin_x + lx as i32, origin_z + lz as i32))
                    else {
                        continue;
                    };
                    let base = (lz * size + lx) * WATER_SURFACE_FLOATS_PER_CELL;
                    for (layer, body) in bodies.iter().take(WATER_SURFACE_LAYERS).enumerate() {
                        let o = base + layer * WATER_SURFACE_FLOATS_PER_LAYER;
                        out[o] = body.surface_y.max(0.01);
                        out[o + 1] = body.bed_y;
                        // Wave state for the refracted-light caustic trace.
                        out[o + 2] = body.kind.as_u8() as f32;
                        out[o + 3] = body.wave_amplitude();
                        out[o + 4] = body.flow_angle;
                        out[o + 5] = body.rapids;
                        out[o + 6] = 0.0;
                        out[o + 7] = 0.0;
                    }
                }
            }
        }

        // Wet-edge fringe: the first two dry blocks around a shoreline get
        // the neighbouring water height (negative = no caustics). Process
        // radius 1 before radius 2 so the nearest body wins on mixed shores.
        for radius in 1..=2i32 {
            for lz in 0..size {
                for lx in 0..size {
                    let base = (lz * size + lx) * WATER_SURFACE_FLOATS_PER_CELL;
                    for layer in 0..WATER_SURFACE_LAYERS {
                        let surface = out[base + layer * WATER_SURFACE_FLOATS_PER_LAYER];
                        if surface <= 0.0 {
                            continue;
                        }
                        for dz in -radius..=radius {
                            for dx in -radius..=radius {
                                if dx.abs().max(dz.abs()) != radius {
                                    continue;
                                }
                                let nx = lx as i32 + dx;
                                let nz = lz as i32 + dz;
                                if nx < 0 || nz < 0 || nx >= size as i32 || nz >= size as i32 {
                                    continue;
                                }
                                let n = (nz as usize * size + nx as usize)
                                    * WATER_SURFACE_FLOATS_PER_CELL;
                                // Only dry cells get a wet fringe. A cave body
                                // can occupy the top layer under dry land; it
                                // is still real water, so leave it alone.
                                if out[n] > 0.0 {
                                    continue;
                                }
                                // Fill the first free layer; never overwrite a
                                // real water body.
                                for target in 0..WATER_SURFACE_LAYERS {
                                    let o = n + target * WATER_SURFACE_FLOATS_PER_LAYER;
                                    if out[o] <= WATER_SURFACE_NONE + 1.0 {
                                        out[o] = -surface;
                                        out[o + 1] = surface;
                                        // Dry cells never trace caustics; clear
                                        // the wave metadata so a later frame
                                        // cannot read a stale body.
                                        for extra in 2..WATER_SURFACE_FLOATS_PER_LAYER {
                                            out[o + extra] = 0.0;
                                        }
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Sample the water body at a world position. Returns `None` when the
    /// point is not inside water. Waves move the sampled surface, so this is
    /// the correct query for buoyancy, swimming and item drift.
    pub fn water_sample(&self, pos: glam::Vec3) -> Option<WaterSample> {
        let block = voxel_core::math::world_to_block(pos);
        // Query the registered bodies rather than the voxel under `pos`: a
        // wave crest can rise above its top water voxel, and a cave aquifer
        // can be hidden beneath a lake/ocean body in the same column.
        let bodies = self.water_bodies_at(block.x, block.z);
        let time = self.water_time();
        for column in bodies {
            let wave = crate::water::wave_height(
                column.kind,
                column.wave_amplitude(),
                column.flow_angle,
                column.rapids,
                pos.x,
                pos.z,
                time,
            );
            let surface = column.surface_y + wave;
            if pos.y > surface + 0.001 || pos.y < column.bed_y - 0.001 {
                continue;
            }
            return Some(WaterSample {
                kind: column.kind,
                surface_y: surface,
                bed_y: column.bed_y,
                depth: column.depth(),
                flow: column.flow(),
                flow_speed: column.flow_speed,
                rapids: column.rapids,
                wave,
            });
        }
        None
    }

    /// True if the block at (x,y,z) is any liquid.
    pub fn is_liquid(&self, x: i32, y: i32, z: i32) -> bool {
        let id = self.get_block(x, y, z);
        self.reg.is_liquid(id)
    }

    /// Render-side description of a liquid voxel's top/side surface.
    /// Non-water liquids (lava) get a full-height surface with no animation.
    pub fn water_vertex_info(&self, x: i32, y: i32, z: i32) -> WaterVertexInfo {
        let id = self.get_block(x, y, z);
        if id.is_air() {
            return WaterVertexInfo::default();
        }
        let Some(water_id) = self.reg.id_of("water") else {
            return WaterVertexInfo::default();
        };
        if id != water_id {
            return WaterVertexInfo {
                fill: 255,
                surface: true,
                ..Default::default()
            };
        }

        let bodies = self.water_bodies_at(x, z);
        water_vertex_info_from_bodies(y, self.get_block(x, y + 1, z) == water_id, &bodies)
    }

    /// Scan every disjoint water run in one horizontal column of a chunk.
    ///
    /// The chunk stores one metadata record per column, which describes the
    /// topmost run (generation never overwrites an existing record with a
    /// cave pool). Lower runs are disconnected cave aquifers: they are still,
    /// full-height and are always classified as `Aquifer`.
    fn scan_column_bodies_in_chunk(&self, chunk: &Chunk, lx: i32, lz: i32) -> Vec<WaterColumn> {
        let Some(water_id) = self.reg.id_of("water") else {
            return Vec::new();
        };
        let origin = chunk_origin(chunk.pos);
        let meta = chunk.water_meta(lx, lz);
        let mut bodies = Vec::new();
        let mut ly = CHUNK_SIZE as i32 - 1;
        while ly >= 0 {
            if chunk.get(lx, ly, lz) != water_id {
                ly -= 1;
                continue;
            }
            let top_ly = ly;
            while ly > 0 && chunk.get(lx, ly - 1, lz) == water_id {
                ly -= 1;
            }
            let bed_ly = ly;
            let column = if bodies.is_empty() {
                // `column_from_meta` owns the two-pixel inset and derives the
                // raw fill from the chunk metadata, converting the top-cell
                // base into the live surface.
                let top_cell_y = origin.y as f32 + top_ly as f32;
                let mut column =
                    column_from_meta(meta, top_cell_y, origin.y as f32 + bed_ly as f32);
                if !meta.is_some() || column.kind == WaterKind::None {
                    // Kind inference is about the raw body height, not the
                    // inset live surface (which sits 0.125 lower).
                    column.kind = infer_kind(column.top_y());
                }
                column
            } else {
                WaterColumn {
                    kind: WaterKind::Aquifer,
                    surface_y: crate::water::inset_surface_y(
                        (origin.y + top_ly) as f32,
                        1.0,
                    ),
                    bed_y: (origin.y + bed_ly) as f32,
                    fill: 1.0,
                    ..Default::default()
                }
            };
            bodies.push(column);
            ly = bed_ly - 1;
        }
        bodies
    }

    /// All water bodies contained in a chunk (used when registering a newly
    /// loaded chunk).
    fn scan_chunk_water(&self, pos: ChunkPos, chunk: &Chunk) -> Vec<(IVec2, WaterColumn)> {
        let origin = chunk_origin(pos);
        let mut out = Vec::new();
        for lx in 0..CHUNK_SIZE {
            for lz in 0..CHUNK_SIZE {
                for column in self.scan_column_bodies_in_chunk(chunk, lx, lz) {
                    out.push((IVec2::new(origin.x + lx, origin.z + lz), column));
                }
            }
        }
        out
    }

    /// Recompute every water body in one world column by scanning all loaded
    /// vertical chunks at that `(x, z)`. Used after block edits and unloads.
    pub fn refresh_water_column(&self, x: i32, z: i32) {
        let cx = x.div_euclid(CHUNK_SIZE);
        let cz = z.div_euclid(CHUNK_SIZE);
        let mut found = Vec::new();
        for cy in 0..(WORLD_HEIGHT_BLOCKS / CHUNK_SIZE) {
            let cp = ChunkPos::new(cx, cy, cz);
            let bodies = {
                let chunks = self.chunks.read_shard(cp);
                chunks.get(&cp).map_or_else(Vec::new, |chunk| {
                    let origin = chunk_origin(cp);
                    self.scan_column_bodies_in_chunk(chunk, x - origin.x, z - origin.z)
                })
            };
            found.extend(bodies);
        }
        let bodies = normalize_water_bodies(found);
        let mut map = self.water_columns.write();
        let key = IVec2::new(x, z);
        if bodies.is_empty() {
            map.remove(&key);
        } else {
            map.insert(key, bodies);
        }
    }

    /// Fill a single water column from `bottom` up to `surface` and write the
    /// body metadata onto its top chunk. Returns true if anything changed.
    fn fill_water_column(
        &self,
        x: i32,
        z: i32,
        bottom: i32,
        surface: f32,
        kind: WaterKind,
        flow_angle: f32,
        flow_speed: f32,
        rapids: f32,
    ) -> bool {
        let Some(water_id) = self.reg.id_of("water") else {
            return false;
        };
        let top_cell = (surface - 0.001).floor() as i32;
        if top_cell < bottom {
            return false;
        }
        let mut changed = false;
        for y in bottom..=top_cell {
            let cp = block_to_chunk(IVec3::new(x, y, z));
            let mut chunks = self.chunks.write_shard(cp);
            let Some(chunk) = chunks.get_mut(&cp) else {
                continue;
            };
            let origin = chunk_origin(cp);
            let (lx, ly, lz) = (x - origin.x, y - origin.y, z - origin.z);
            let current = chunk.get(lx, ly, lz);
            if current == water_id {
                changed = true;
                continue;
            }
            if current.is_air() || self.reg.get(current).replaceable {
                chunk.set(lx, ly, lz, water_id);
                changed = true;
            } else {
                break;
            }
        }
        if !changed {
            return false;
        }

        let cp = block_to_chunk(IVec3::new(x, top_cell, z));
        let fill = (surface - top_cell as f32).clamp(0.02, 1.0);
        let meta = WaterColumnMeta::new(
            kind,
            (fill * 255.0).round() as u8,
            crate::water::pack_angle(flow_angle),
            crate::water::pack_unit(flow_speed / MAX_FLOW_SPEED),
            crate::water::pack_unit(rapids),
        );
        {
            let mut chunks = self.chunks.write_shard(cp);
            if let Some(chunk) = chunks.get_mut(&cp) {
                let origin = chunk_origin(cp);
                chunk.set_water_meta(x - origin.x, z - origin.z, meta);
            }
        }
        self.refresh_water_column(x, z);
        true
    }

    /// Remove a water voxel. Returns true if a water block was removed.
    pub fn remove_water(&self, x: i32, y: i32, z: i32) -> bool {
        let Some(water_id) = self.reg.id_of("water") else {
            return false;
        };
        if self.get_block(x, y, z) != water_id {
            return false;
        }
        self.set_block(x, y, z, BlockId::AIR)
    }

    /// Place water at `(x,y,z)`. The water falls to the first solid floor and
    /// fills a small puddle at the requested level; it is a still pond body.
    pub fn place_water(&self, x: i32, y: i32, z: i32) -> bool {
        let Some(water_id) = self.reg.id_of("water") else {
            return false;
        };
        let current = self.get_block(x, y, z);
        if !current.is_air()
            && current != water_id
            && (!self.reg.get(current).replaceable || self.reg.is_liquid(current))
        {
            return false;
        }
        let mut bottom = 0;
        for gy in (0..=y).rev() {
            if self.reg.is_solid(self.get_block(x, gy, z)) {
                bottom = gy + 1;
                break;
            }
        }
        let surface = y as f32 + 1.0;
        let mut placed = self.fill_water_column(
            x,
            z,
            bottom,
            surface,
            WaterKind::Pond,
            0.0,
            0.0,
            0.0,
        );
        // Spread one ring so a bucket on flat ground forms a visible puddle
        // rather than a one-block pillar.
        for (dx, dz) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
            let nx = x + dx;
            let nz = z + dz;
            if self.get_block(nx, y, nz).is_air() && self.is_solid(nx, y - 1, nz) {
                placed |= self.fill_water_column(
                    nx,
                    nz,
                    y,
                    surface,
                    WaterKind::Pond,
                    0.0,
                    0.0,
                    0.0,
                );
            }
        }
        placed
    }

    // --- meshing support ---------------------------------------------------

    /// Build a lock-free snapshot of a chunk, its 3×3×3 neighbourhood, and
    /// the water columns that can border its mesh. The old `with_chunk_for_mesh`
    /// re-cloned this snapshot once per 8³ section (and again for LOD1), which
    /// was up to ~240 chunk clones per chunk. The caller now builds it once and
    /// reuses it for every section and LOD level.
    pub fn mesh_snapshot(&self, pos: ChunkPos) -> ChunkMeshSnapshot {
        let chunk = {
            let chunks = self.chunks.read_shard(pos);
            chunks.get(&pos).cloned()
        };
        let mut neighbours: HashMap<ChunkPos, Chunk> = HashMap::with_capacity(27);
        let mut loaded: HashSet<ChunkPos> = HashSet::with_capacity(27);
        for dy in -1..=1 {
            for dz in -1..=1 {
                for dx in -1..=1 {
                    let cp = ChunkPos::new(pos.x() + dx, pos.y() + dy, pos.z() + dz);
                    let found = {
                        let chunks = self.chunks.read_shard(cp);
                        chunks.get(&cp).cloned()
                    };
                    if let Some(c) = found {
                        loaded.insert(cp);
                        neighbours.insert(cp, c);
                    }
                }
            }
        }
        // The mesher only samples water one voxel outside the target chunk.
        // Snapshot that 18×18 strip instead of the whole 3×3×3 water map.
        let origin = chunk_origin(pos);
        let mut water_columns = HashMap::with_capacity(18 * 18);
        {
            let columns = self.water_columns.read();
            for x in origin.x - 1..=origin.x + CHUNK_SIZE {
                for z in origin.z - 1..=origin.z + CHUNK_SIZE {
                    let key = IVec2::new(x, z);
                    if let Some(bodies) = columns.get(&key) {
                        water_columns.insert(key, bodies.clone());
                    }
                }
            }
        }
        ChunkMeshSnapshot {
            chunk: chunk.unwrap_or_else(|| Chunk::new(pos)),
            neighbours,
            loaded,
            water_columns,
            water_id: self.reg.id_of("water"),
            seed: self.seed,
        }
    }

    /// Backwards-compatible wrapper used by tests and external meshing code.
    pub fn with_chunk_for_mesh<R>(
        &self,
        pos: ChunkPos,
        f: impl FnOnce(
            &Chunk,
            &dyn Fn(i32, i32, i32) -> BlockId,
            &dyn Fn(i32, i32, i32) -> WaterVertexInfo,
            &dyn Fn(i32, i32, i32) -> bool,
        ) -> R,
    ) -> R {
        let snapshot = self.mesh_snapshot(pos);
        let sample = |x: i32, y: i32, z: i32| snapshot.sample(x, y, z);
        let sample_water = |x: i32, y: i32, z: i32| snapshot.water_vertex_info(x, y, z);
        let sample_loaded = |x: i32, y: i32, z: i32| snapshot.sample_loaded(x, y, z);
        f(&snapshot.chunk, &sample, &sample_water, &sample_loaded)
    }

    /// Snapshot a chunk's 16³ block IDs as one byte per voxel for the
    /// renderer's ray-tracing voxel grid. Layout is x fastest, then y, then z
    /// (matching a `VkBufferImageCopy` into a 3D image). Block IDs above 255
    /// are stored as stone so they stay opaque to shadow rays.
    pub fn gpu_light_voxels(&self, pos: ChunkPos) -> Option<Vec<u8>> {
        let chunks = self.chunks.read_shard(pos);
        let chunk = chunks.get(&pos)?;
        let blocks = chunk.snapshot_blocks();
        let mut out = vec![0u8; 16 * 16 * 16];
        for z in 0..16usize {
            for y in 0..16usize {
                for x in 0..16usize {
                    let idx = voxel_core::math::local_index(x as i32, y as i32, z as i32);
                    let id = blocks[idx].0;
                    out[(z * 16 + y) * 16 + x] = if id <= 255 { id as u8 } else { 1 };
                }
            }
        }
        Some(out)
    }

    /// Collect emissive blocks (torches, lava, glowstone) in the loaded chunks
    /// within `chunk_radius` of `center`. Returns `(world position, emission
    /// colour, emission level)`. Used to build the shader's dynamic point-light
    /// list; scanning is O(loaded voxels) so callers should throttle it.
    pub fn emissive_lights_near(
        &self,
        center: IVec3,
        chunk_radius: i32,
    ) -> Vec<(IVec3, [u8; 3], u8)> {
        let center_chunk = block_to_chunk(center);
        let mut out = Vec::new();
        for shard in self.chunks.read_all() {
            for (pos, chunk) in shard.iter() {
                if (pos.x() - center_chunk.x()).abs() > chunk_radius
                    || (pos.y() - center_chunk.y()).abs() > chunk_radius
                    || (pos.z() - center_chunk.z()).abs() > chunk_radius
                {
                    continue;
                }
                let origin = chunk_origin(*pos);
                for ly in 0..CHUNK_SIZE {
                    for lz in 0..CHUNK_SIZE {
                        for lx in 0..CHUNK_SIZE {
                            let id = chunk.get(lx, ly, lz);
                            if id.is_air() {
                                continue;
                            }
                            let def = self.reg.get(id);
                            if def.emission == 0 {
                                continue;
                            }
                            out.push((
                                origin + IVec3::new(lx, ly, lz),
                                def.emission_color,
                                def.emission,
                            ));
                        }
                    }
                }
            }
        }
        out
    }

    /// Positions of every currently loaded chunk (cheap: keys only).
    pub fn loaded_chunk_positions(&self) -> Vec<ChunkPos> {
        let mut out = Vec::new();
        for shard in self.chunks.read_all() {
            out.extend(shard.keys().copied());
        }
        out
    }

    /// Snapshot a chunk as an 18³ `u16` BlockId volume for the GPU compute
    /// mesher: the 16³ chunk interior plus a 1-voxel border from the 26
    /// neighbouring chunks. Output layout is z-major, then y, then x so it
    /// matches the `cmd_copy_buffer_to_image` upload (`buffer_row_length =
    /// buffer_image_height = 18`): index `(z * 18 + y) * 18 + x` holds the
    /// block at chunk-local `(x - 1, y - 1, z - 1)`. Border voxels (coords
    /// 0 or 17) read the neighbour block, falling back to air when the
    /// neighbour chunk is unloaded or the coordinate is outside world Y.
    pub fn gpu_mesh_voxels(&self, pos: ChunkPos) -> Box<[u16]> {
        const N: usize = 18;
        let origin = chunk_origin(pos);
        let mut out = vec![0u16; N * N * N];
        for oz in 0..N {
            for oy in 0..N {
                for ox in 0..N {
                    let wx = origin.x + ox as i32 - 1;
                    let wy = origin.y + oy as i32 - 1;
                    let wz = origin.z + oz as i32 - 1;
                    out[(oz * N + oy) * N + ox] = self.get_block(wx, wy, wz).0;
                }
            }
        }
        out.into_boxed_slice()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk::Chunk;
    use voxel_core::BlockId;

    #[test]
    fn set_block_returns_false_for_unloaded_chunk() {
        let world = World::new(42);
        // No chunks loaded.
        assert!(!world.set_block(0, 0, 0, BlockId(1)));
    }

    #[test]
    fn emissive_lights_near_finds_torch() {
        let world = World::new(42);
        let cp = ChunkPos::new(0, 0, 0);
        let mut chunk = Chunk::new(cp);
        let torch = world.registry().id_of("torch").unwrap();
        chunk.set(1, 2, 3, torch);
        world.insert_chunk(cp, chunk);

        let lights = world.emissive_lights_near(IVec3::new(1, 2, 3), 1);
        assert_eq!(lights.len(), 1);
        assert_eq!(lights[0].0, IVec3::new(1, 2, 3));
        assert_eq!(lights[0].2, 14);
        assert_eq!(lights[0].1, [255, 200, 100]);
    }

    #[test]
    fn set_block_loaded_same_value_reports_success_without_changing_value() {
        let world = World::new(42);
        let cp = ChunkPos::new(0, 0, 0);
        let mut chunk = Chunk::new(cp);
        chunk.set(0, 0, 0, BlockId(2));
        world.insert_chunk(cp, chunk);

        assert!(world.set_block(0, 0, 0, BlockId(2)));
        assert_eq!(world.get_block(0, 0, 0), BlockId(2));
    }

    #[test]
    fn get_block_returns_air_for_unloaded() {
        let world = World::new(42);
        assert_eq!(world.get_block(0, 0, 0), BlockId::AIR);
    }

    #[test]
    fn get_block_out_of_y_range_returns_air() {
        let world = World::new(42);
        assert_eq!(world.get_block(0, 1000, 0), BlockId::AIR);
        assert_eq!(world.get_block(0, -1, 0), BlockId::AIR);
    }

    #[test]
    fn is_block_loaded_false_for_unloaded() {
        let world = World::new(42);
        assert!(!world.is_block_loaded(0, 0, 0));
    }

    #[test]
    fn insert_and_remove_chunk() {
        let world = World::new(42);
        let cp = ChunkPos::new(0, 0, 0);
        let chunk = Chunk::new(cp);
        world.insert_chunk(cp, chunk);
        assert!(world.is_chunk_loaded(cp));
        assert_eq!(world.loaded_chunk_count(), 1);
        world.remove_chunk(cp);
        assert!(!world.is_chunk_loaded(cp));
        assert_eq!(world.loaded_chunk_count(), 0);
    }

    #[test]
    fn set_block_loaded_chunk() {
        let world = World::new(42);
        let cp = ChunkPos::new(0, 0, 0);
        let chunk = Chunk::new(cp);
        world.insert_chunk(cp, chunk);
        assert!(world.set_block(0, 0, 0, BlockId(2)));
        assert_eq!(world.get_block(0, 0, 0), BlockId(2));
    }

    #[test]
    fn is_solid_uses_registry() {
        let world = World::new(42);
        let cp = ChunkPos::new(0, 0, 0);
        let mut chunk = Chunk::new(cp);
        let stone = world.registry().id_of("stone").unwrap();
        chunk.set(0, 0, 0, stone);
        world.insert_chunk(cp, chunk);
        assert!(world.is_solid(0, 0, 0));
        assert!(!world.is_solid(1, 0, 0));
    }

    #[test]
    fn chunk_debug_info_unloaded() {
        let world = World::new(42);
        let info = world.chunk_debug_info(ChunkPos::new(0, 0, 0));
        assert!(!info.0);
    }

    #[test]
    fn all_loaded_chunks_roundtrip() {
        let world = World::new(42);
        let cp = ChunkPos::new(0, 0, 0);
        let mut chunk = Chunk::new(cp);
        chunk.set(0, 0, 0, BlockId(5));
        world.insert_chunk(cp, chunk);
        let chunks = world.all_loaded_chunks();
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].0, cp);
        assert_eq!(chunks[0].1.get(0, 0, 0), BlockId(5));
    }

    fn chunk_with_water(kind: crate::water::WaterKind, fill: u8, surface_cell: i32) -> Chunk {
        let world = World::new(42);
        let cp = ChunkPos::new(0, 0, 0);
        let mut chunk = Chunk::new(cp);
        let stone = world.registry().id_of("stone").unwrap();
        let water = world.registry().id_of("water").unwrap();
        for x in 0..16 {
            for z in 0..16 {
                chunk.set(x, 0, z, stone);
                if x < 2 && z < 2 {
                    for y in 1..=surface_cell {
                        chunk.set(x, y, z, water);
                    }
                    chunk.set_water_meta(
                        x,
                        z,
                        WaterColumnMeta::new(
                            kind,
                            fill,
                            crate::water::pack_angle(0.5),
                            crate::water::pack_unit(0.5),
                            0,
                        ),
                    );
                }
            }
        }
        chunk
    }

    #[test]
    fn inserted_chunk_registers_water_columns() {
        let world = World::new(42);
        let cp = ChunkPos::new(0, 0, 0);
        world.insert_chunk(cp, chunk_with_water(WaterKind::Ocean, 255, 4));

        let column = world.water_column_at(0, 0).expect("column registered");
        let inset = crate::water::WATER_SURFACE_INSET;
        assert_eq!(column.kind, WaterKind::Ocean);
        assert!((column.surface_y - (5.0 - inset)).abs() < 1e-5);
        assert!((column.depth() - (4.0 - inset)).abs() < 1e-5);
        assert_eq!(world.water_column_count(), 4);
        assert!(world.chunk_has_water(cp));
    }

    #[test]
    fn removing_chunk_clears_water_columns() {
        let world = World::new(42);
        let cp = ChunkPos::new(0, 0, 0);
        world.insert_chunk(cp, chunk_with_water(WaterKind::Lake, 255, 4));
        assert_eq!(world.water_column_count(), 4);
        world.remove_chunk(cp);
        assert_eq!(world.water_column_count(), 0);
        assert!(world.water_column_at(0, 0).is_none());
    }

    #[test]
    fn water_submersion_uses_partial_surface_height() {
        let world = World::new(42);
        let cp = ChunkPos::new(0, 0, 0);
        // Lake water so the surface never moves; top voxel fill = 128/255.
        world.insert_chunk(cp, {
            let mut chunk = chunk_with_water(WaterKind::Lake, 128, 4);
            // Remove the top full voxel so the partial-fill cell is the top.
            let water = world.registry().id_of("water").unwrap();
            chunk.set(0, 4, 0, water);
            chunk
        });
        let column = world.water_column_at(0, 0).unwrap();
        let inset = crate::water::WATER_SURFACE_INSET;
        assert!((column.surface_y - (4.5 - inset)).abs() < 0.01);

        let submerged = world.water_submersion(
            glam::Vec3::new(0.2, 4.0, 0.2),
            glam::Vec3::new(0.8, 5.0, 0.8),
        );
        assert!(
            (submerged - (0.5 - inset)).abs() < 0.02,
            "submersion={submerged}"
        );
    }

    #[test]
    fn deep_water_bed_spans_vertical_chunks() {
        let world = World::new(42);
        let water = world.registry().id_of("water").unwrap();

        // Upper body slice: world y 16..20, one surface column at (0,0).
        let mut upper = Chunk::new(ChunkPos::new(0, 1, 0));
        for y in 0..=3 {
            upper.set(0, y, 0, water);
        }
        upper.set_water_meta(0, 0, WaterColumnMeta::new(WaterKind::Lake, 255, 0, 0, 0));
        world.insert_chunk(ChunkPos::new(0, 1, 0), upper);

        // Lower body slice: world y 1..15. Inserted after the surface chunk so
        // the merge path has to extend the already-known bed.
        let mut lower = Chunk::new(ChunkPos::new(0, 0, 0));
        for y in 1..=15 {
            lower.set(0, y, 0, water);
        }
        lower.set_water_meta(0, 0, WaterColumnMeta::new(WaterKind::Lake, 255, 0, 0, 0));
        world.insert_chunk(ChunkPos::new(0, 0, 0), lower);

        let column = world.water_column_at(0, 0).unwrap();
        let inset = crate::water::WATER_SURFACE_INSET;
        assert!(
            (column.surface_y - (20.0 - inset)).abs() < 1e-4,
            "surface={}",
            column.surface_y
        );
        assert!((column.bed_y - 1.0).abs() < 1e-4, "bed={}", column.bed_y);
        assert!(
            world.water_sample(glam::Vec3::new(0.5, 10.0, 0.5)).is_some(),
            "water below the surface chunk must still be swimmable"
        );

        // Unloading the lower slice must raise the registered bed and stop
        // reporting water in the now-unloaded space.
        world.remove_chunk(ChunkPos::new(0, 0, 0));
        let column = world.water_column_at(0, 0).unwrap();
        assert!((column.bed_y - 16.0).abs() < 1e-4, "bed={}", column.bed_y);
        assert!(world
            .water_sample(glam::Vec3::new(0.5, 10.0, 0.5))
            .is_none());
    }

    #[test]
    fn water_surface_grid_marks_water_and_its_wet_fringe() {
        let world = World::new(42);
        let cp = ChunkPos::new(0, 0, 0);
        world.insert_chunk(cp, chunk_with_water(WaterKind::Lake, 255, 4));

        let mut grid = vec![0.0; 9 * 9 * crate::water::WATER_SURFACE_FLOATS_PER_CELL];
        world.fill_water_surface_grid(-2, -2, 9, &mut grid);
        let cell = |grid: &[f32], x: usize, z: usize, layer: usize| {
            let base = (z * 9 + x) * crate::water::WATER_SURFACE_FLOATS_PER_CELL
                + layer * crate::water::WATER_SURFACE_FLOATS_PER_LAYER;
            (grid[base], grid[base + 1])
        };

        // The 2x2 water columns are positive at the lake surface with their
        // real bed; the second layer is empty.
        let top = 5.0 - crate::water::WATER_SURFACE_INSET;
        for (x, z) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            let (surface, bed) = cell(&grid, x + 2, z + 2, 0);
            assert!((surface - top).abs() < 1e-4, "water cell ({x},{z}) = {surface}");
            assert!((bed - 1.0).abs() < 1e-4, "water bed ({x},{z}) = {bed}");
            assert_eq!(cell(&grid, x + 2, z + 2, 1).0, crate::water::WATER_SURFACE_NONE);
        }
        // The lake layer carries its body kind and zero wave amplitude; the
        // shader needs these to trace refracted light correctly.
        let base = (2 * 9 + 2) * crate::water::WATER_SURFACE_FLOATS_PER_CELL;
        assert!((grid[base + 2] - WaterKind::Lake.as_u8() as f32).abs() < 1e-6);
        assert!(grid[base + 3].abs() < 1e-6, "lake wave amp = {}", grid[base + 3]);
        // The immediately adjacent dry beach is marked for wet edges, but
        // negative so the shader does not draw caustics on it.
        let (shore, fringe) = cell(&grid, 4, 2, 0); // world (2, 0)
        assert!((shore + top).abs() < 1e-4, "shore cell = {shore}");
        assert!((fringe - top).abs() < 1e-4, "fringe height = {fringe}");
        // Further inland is unmarked in every layer.
        for layer in 0..crate::water::WATER_SURFACE_LAYERS {
            assert_eq!(
                cell(&grid, 6, 6, layer).0,
                crate::water::WATER_SURFACE_NONE
            );
        }
    }

    #[test]
    fn overlapping_cave_aquifer_is_visible_to_physics_and_grid() {
        let world = World::new(42);
        let water = world.registry().id_of("water").unwrap();

        // Lake body in the surface chunk: world y 16..20.
        let mut upper = Chunk::new(ChunkPos::new(0, 1, 0));
        for y in 0..=3 {
            upper.set(0, y, 0, water);
        }
        upper.set_water_meta(0, 0, WaterColumnMeta::new(WaterKind::Lake, 255, 0, 0, 0));
        world.insert_chunk(ChunkPos::new(0, 1, 0), upper);

        // Cave aquifer in the lower chunk: world y 1..5, separated from the
        // lake by eleven blocks of rock/air.
        let mut lower = Chunk::new(ChunkPos::new(0, 0, 0));
        for y in 1..=4 {
            lower.set(0, y, 0, water);
        }
        lower.set_water_meta(0, 0, WaterColumnMeta::new(WaterKind::Aquifer, 255, 0, 0, 0));
        world.insert_chunk(ChunkPos::new(0, 0, 0), lower);

        let inset = crate::water::WATER_SURFACE_INSET;
        let bodies = world.water_bodies_at(0, 0);
        assert_eq!(bodies.len(), 2, "top lake + cave aquifer expected: {bodies:?}");
        assert_eq!(bodies[0].kind, WaterKind::Lake);
        assert!((bodies[0].surface_y - (20.0 - inset)).abs() < 1e-4);
        assert_eq!(bodies[1].kind, WaterKind::Aquifer);
        assert!((bodies[1].surface_y - (5.0 - inset)).abs() < 1e-4);
        assert!((bodies[1].bed_y - 1.0).abs() < 1e-4);

        assert_eq!(
            world
                .water_sample(glam::Vec3::new(0.5, 3.0, 0.5))
                .expect("cave water")
                .kind,
            WaterKind::Aquifer
        );
        assert!(world.water_sample(glam::Vec3::new(0.5, 10.0, 0.5)).is_none());
        assert_eq!(
            world
                .water_sample(glam::Vec3::new(0.5, 18.0, 0.5))
                .expect("lake water")
                .kind,
            WaterKind::Lake
        );
        let cave_submersion = world.water_submersion(
            glam::Vec3::new(0.2, 2.0, 0.2),
            glam::Vec3::new(0.8, 4.0, 0.8),
        );
        assert!(cave_submersion > 0.9, "cave submersion = {cave_submersion}");

        let mut grid = vec![
            0.0;
            3 * 3 * crate::water::WATER_SURFACE_FLOATS_PER_CELL
        ];
        world.fill_water_surface_grid(-1, -1, 3, &mut grid);
        let base = (1 * 3 + 1) * crate::water::WATER_SURFACE_FLOATS_PER_CELL;
        assert!(
            (grid[base] - (20.0 - inset)).abs() < 1e-4,
            "lake grid layer: {}",
            grid[base]
        );
        assert!((grid[base + 1] - 16.0).abs() < 1e-4, "lake bed: {}", grid[base + 1]);
        assert!((grid[base + 2] - WaterKind::Lake.as_u8() as f32).abs() < 1e-6);
        let cave = base + crate::water::WATER_SURFACE_FLOATS_PER_LAYER;
        assert!(
            (grid[cave] - (5.0 - inset)).abs() < 1e-4,
            "cave grid layer: {}",
            grid[cave]
        );
        assert!((grid[cave + 1] - 1.0).abs() < 1e-4, "cave bed: {}", grid[cave + 1]);
        assert!((grid[cave + 2] - WaterKind::Aquifer.as_u8() as f32).abs() < 1e-6);
    }

    #[test]
    fn water_surface_grid_carries_river_wave_state() {
        let world = World::new(42);
        let cp = ChunkPos::new(0, 0, 0);
        world.insert_chunk(cp, chunk_with_water(WaterKind::River, 255, 4));

        let mut grid = vec![0.0; 3 * 3 * crate::water::WATER_SURFACE_FLOATS_PER_CELL];
        world.fill_water_surface_grid(-1, -1, 3, &mut grid);
        let base = (1 * 3 + 1) * crate::water::WATER_SURFACE_FLOATS_PER_CELL;
        assert!((grid[base + 2] - WaterKind::River.as_u8() as f32).abs() < 1e-6);
        let column = world.water_column_at(0, 0).expect("river column");
        assert!((grid[base + 3] - column.wave_amplitude()).abs() < 1e-6);
        assert!((grid[base + 4] - column.flow_angle).abs() < 0.02);
        assert!((grid[base + 5] - column.rapids).abs() < 1e-6);
        // The second layer is empty, so its surface must stay the sentinel.
        assert_eq!(
            grid[base + crate::water::WATER_SURFACE_FLOATS_PER_LAYER],
            crate::water::WATER_SURFACE_NONE
        );
    }

    #[test]
    fn one_chunk_can_contain_a_surface_body_and_a_cave_pool() {
        let world = World::new(42);
        let water = world.registry().id_of("water").unwrap();
        let cp = ChunkPos::new(0, 0, 0);
        let mut chunk = Chunk::new(cp);
        for y in 1..=3 {
            chunk.set(0, y, 0, water);
        }
        for y in 10..=12 {
            chunk.set(0, y, 0, water);
        }
        chunk.set_water_meta(0, 0, WaterColumnMeta::new(WaterKind::Lake, 255, 0, 0, 0));
        world.insert_chunk(cp, chunk);

        let inset = crate::water::WATER_SURFACE_INSET;
        let bodies = world.water_bodies_at(0, 0);
        assert_eq!(bodies.len(), 2, "both runs expected: {bodies:?}");
        assert_eq!(bodies[0].kind, WaterKind::Lake);
        assert!((bodies[0].surface_y - (13.0 - inset)).abs() < 1e-4);
        assert_eq!(bodies[1].kind, WaterKind::Aquifer);
        assert!((bodies[1].surface_y - (4.0 - inset)).abs() < 1e-4);
        assert!(world
            .water_sample(glam::Vec3::new(0.5, 11.0, 0.5))
            .is_some());
        assert!(world
            .water_sample(glam::Vec3::new(0.5, 2.0, 0.5))
            .is_some());
        assert!(world.water_sample(glam::Vec3::new(0.5, 7.0, 0.5)).is_none());
    }

    #[test]
    fn water_submersion_counts_wave_crests_above_the_top_voxel() {
        let world = World::new(42);
        let cp = ChunkPos::new(0, 0, 0);
        world.insert_chunk(cp, chunk_with_water(WaterKind::Ocean, 255, 4));
        let column = world.water_column_at(0, 0).unwrap();
        assert!(column.wave_amplitude() > 0.5,
                "test needs a wave large enough to clear the voxel top");

        // The flat top voxel surface sits two texture pixels below y = 5.
        // Advance the clock to a crest above it. Old block-scan submersion
        // reported zero there. The six-swell spectrum has non-commensurate
        // phase speeds, so allow a longer search rather than weakening the
        // crest requirement.
        let flat_top = 5.0 - crate::water::WATER_SURFACE_INSET;
        let mut surface = 0.0;
        for _ in 0..4_000 {
            world.tick_water(0.1);
            surface = world
                .water_column_at(0, 0)
                .unwrap()
                .surface_at(0.5, 0.5, world.water_time());
            if surface > flat_top + 0.5 {
                break;
            }
        }
        assert!(
            surface > flat_top + 0.5,
            "no crest found (surface={surface})"
        );

        let submerged = world.water_submersion(
            glam::Vec3::new(0.2, flat_top + 0.1, 0.2),
            glam::Vec3::new(0.8, flat_top + 0.9, 0.8),
        );
        assert!(submerged > 0.4, "crest must buoy the box (sub={submerged})");
    }

    #[test]
    fn place_water_creates_a_column_and_remove_clears_it() {
        let world = World::new(42);
        let cp = ChunkPos::new(0, 0, 0);
        world.insert_chunk(cp, Chunk::new(cp));

        let stone = world.registry().id_of("stone").unwrap();
        world.set_block(1, 0, 1, stone);
        assert!(world.place_water(1, 1, 1));
        let column = world.water_column_at(1, 1).expect("placed column");
        assert_eq!(column.kind, WaterKind::Pond);
        assert!(
            (column.surface_y - (2.0 - crate::water::WATER_SURFACE_INSET)).abs() < 1e-5
        );
        assert!(world.water_sample(glam::Vec3::new(1.5, 1.5, 1.5)).is_some());

        assert!(world.remove_water(1, 1, 1));
        assert!(world.water_column_at(1, 1).is_none());
    }

    #[test]
    fn water_sample_reports_body_flow_and_wave() {
        let world = World::new(42);
        let cp = ChunkPos::new(0, 0, 0);
        world.insert_chunk(cp, chunk_with_water(WaterKind::River, 255, 4));
        let sample = world
            .water_sample(glam::Vec3::new(0.5, 2.0, 0.5))
            .expect("inside river");
        assert_eq!(sample.kind, WaterKind::River);
        assert!(sample.flow_speed > 0.0);
        assert!(
            (sample.depth - (4.0 - crate::water::WATER_SURFACE_INSET)).abs() < 1e-5
        );
        // A point well above the wave crest is not submerged.
        assert!(world
            .water_sample(glam::Vec3::new(0.5, 8.0, 0.5))
            .is_none());
    }

    #[test]
    fn tick_water_advances_the_wave_clock() {
        let world = World::new(42);
        let before = world.water_time();
        world.tick_water(0.25);
        assert!((world.water_time() - before - 0.25).abs() < 1e-5);
        world.tick_water(-1.0);
        assert!((world.water_time() - before - 0.25).abs() < 1e-5);
    }

    #[test]
    fn block_edits_mark_adjacent_sections_and_chunks() {
        let world = World::new(42);
        let cp = ChunkPos::new(0, 0, 0);
        world.insert_chunk(cp, Chunk::new(cp));
        let stone = world.registry().id_of("stone").unwrap();
        assert!(world.set_block(0, 0, 0, stone));
        assert_eq!(world.take_dirty_sections(cp), Some(1));
        // The -X chunk's local x=15 cell lives in its section 1.
        assert_eq!(
            world.take_dirty_sections(ChunkPos::new(-1, 0, 0)),
            Some(1 << 1)
        );
        // Crossing an internal section boundary dirties both sections.
        assert!(world.set_block(7, 0, 0, stone));
        assert_eq!(world.take_dirty_sections(cp), Some(0b11));
        assert!(world.set_block(8, 0, 0, stone));
        assert_eq!(world.take_dirty_sections(cp), Some(0b11));
    }

    #[test]
    fn water_vertex_info_marks_surface_and_amplitude() {
        let world = World::new(42);
        let cp = ChunkPos::new(0, 0, 0);
        world.insert_chunk(cp, chunk_with_water(WaterKind::Ocean, 255, 4));
        let top = world.water_vertex_info(0, 4, 0);
        assert!(top.surface);
        assert_eq!(top.kind, WaterKind::Ocean.as_u8());
        assert!(top.amplitude > 0);
        // The top face is inset two texture pixels below y = 5.
        assert_eq!(top.fill, 223);
        let under = world.water_vertex_info(0, 3, 0);
        assert!(!under.surface);
        assert_eq!(under.fill, 255);
    }
}

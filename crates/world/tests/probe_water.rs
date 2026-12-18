use voxel_core::ChunkPos;
use voxel_world::gen::TerrainGenerator;
use voxel_world::{Chunk, World};

#[test]
fn probe_water() {
    let seed = 1001175250;
    let world = World::new(seed);
    let gen = TerrainGenerator::new(seed);
    let spots: [(i32, i32); 11] = [
        (2, -20),
        (2, -10),
        (2, 0),
        (2, 3),
        (10, 411),
        (18, 400),
        (18, 411),
        (18, 420),
        (26, 411),
        (30, 411),
        (-736, -252),
    ];
    for &(x, z) in &spots {
        let cx = x.div_euclid(16);
        let cz = z.div_euclid(16);
        for cy in 2..=4 {
            let cp = ChunkPos::new(cx, cy, cz);
            let mut chunk = Chunk::new(cp);
            let columns = gen.column_table(voxel_core::math::chunk_origin(cp));
            {
                let reg = world.registry();
                gen.generate(&mut chunk, &reg, &columns).unwrap();
            }
            world.insert_chunk(cp, chunk);
        }
        match world.water_column_at(x, z) {
            Some(c) => println!(
                "({x},{z}): {:?} surface {:.2} bed {:.2} depth {:.2}",
                c.kind,
                c.surface_y,
                c.bed_y,
                c.surface_y - c.bed_y
            ),
            None => println!("({x},{z}): no water"),
        }
    }
}

//! Criterion scaling benchmarks for `afterpose-motion-matching` (10k -> 200k frames x 27 dims):
//! compares clip-aligned 2-level 64/16 AABB search against exact brute-force oracle,
//! plus spring trajectory prediction.

#![forbid(unsafe_code)]

use core::hint::black_box;
use core::time::Duration;

use afterpose::CoordSystem;
use afterpose_motion_matching::{
    SearchQuery, SearchScratch, TrajectoryPoint, TrajectoryPredictorConfig,
    TrajectoryPredictorState, search_aabb, search_exact_bruteforce,
};
use afterpose_tests::fixtures::{Humanoid64, build_synthetic_locomotion_db_27d};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use glam::{Quat, Vec3};

fn bench_motion_matching_scaling(c: &mut Criterion) {
    let rig = Humanoid64::build();
    let mut group = c.benchmark_group("motion_matching_27d");
    group.sample_size(25);
    group.warm_up_time(Duration::from_millis(700));
    group.measurement_time(Duration::from_secs(3));

    for &num_frames in &[10_000usize, 50_000, 100_000, 200_000] {
        let (db, raw_query) = build_synthetic_locomotion_db_27d(&rig, num_frames);
        let mut scratch = SearchScratch::new(db.schema());
        let cont_frame = (num_frames / 2) as u32;
        let query = SearchQuery {
            continuing_frame: Some(cont_frame),
            continuing_pose_cost_bias: -0.05,
            min_jump_frames: 6,
            ignore_clip_end_frames: 4,
            ..SearchQuery::new(&raw_query)
        };

        // Sanity check exact equivalence before benchmarking.
        let aabb_frame = search_aabb(&db, &query, &mut scratch).unwrap().frame_index;
        let brute_frame = search_exact_bruteforce(&db, &query, &mut scratch)
            .unwrap()
            .frame_index;
        assert_eq!(aabb_frame, brute_frame);

        group.bench_with_input(
            BenchmarkId::new("aabb_exact", num_frames),
            &num_frames,
            |b, _| {
                b.iter(|| {
                    let hit = search_aabb(&db, black_box(&query), &mut scratch).unwrap();
                    black_box((hit.frame_index, hit.total_cost))
                });
            },
        );

        group.bench_with_input(
            BenchmarkId::new("bruteforce", num_frames),
            &num_frames,
            |b, _| {
                b.iter(|| {
                    let hit =
                        search_exact_bruteforce(&db, black_box(&query), &mut scratch).unwrap();
                    black_box((hit.frame_index, hit.total_cost))
                });
            },
        );

        if num_frames == 100_000 {
            let dynamic_weights = [1.0, 1.0, 1.2, 1.2, 0.8, 1.5, 1.5, 1.5, 1.2, 1.2, 1.2];
            let filtered_query = SearchQuery {
                required_tags: 1u64 << 2,
                continuing_frame: Some(cont_frame),
                continuing_pose_cost_bias: -0.05,
                channel_weight_overrides: Some(&dynamic_weights),
                ..SearchQuery::new(&raw_query)
            };
            group.bench_function("aabb_100k_tags_dynamic_weights", |b| {
                b.iter(|| {
                    let hit = search_aabb(&db, black_box(&filtered_query), &mut scratch).unwrap();
                    black_box((hit.frame_index, hit.total_cost))
                });
            });
        }
    }
    group.finish();
}

fn bench_trajectory_predictor(c: &mut Criterion) {
    let cfg = TrajectoryPredictorConfig {
        coord: CoordSystem::RH_Y_UP,
        position_halflife: 0.25,
        rotation_halflife: 0.20,
        horizons_sec: Box::new([0.2, 0.4, 0.6, 1.0]),
    };
    let mut state = TrajectoryPredictorState::default();
    let mut out = [TrajectoryPoint::default(); 4];
    let goal_vel = Vec3::new(1.2, 0.0, -3.4);
    let goal_rot = Quat::from_rotation_y(0.65);

    c.bench_function("trajectory_advance_and_predict_4_horizons", |b| {
        b.iter(|| {
            state.advance(&cfg, black_box(goal_vel), black_box(goal_rot), 1.0 / 60.0);
            state.predict_into(&cfg, goal_vel, goal_rot, &mut out);
            black_box(out[3].root_local(&state, cfg.coord))
        });
    });
}

criterion_group!(
    benches,
    bench_motion_matching_scaling,
    bench_trajectory_predictor
);
criterion_main!(benches);

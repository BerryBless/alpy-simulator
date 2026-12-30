use forge_assets::load_actor_by_id_or_path;
use forge_core::{ForgeDocument, MotionClipId};
use forge_physics::{ActorNetPose, CosmeticCrowdWorld, CosmeticLodConfig, SimulationEngine};
use serde::Serialize;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

#[derive(Serialize)]
struct ScenarioResult {
    name: String,
    total_actors: usize,
    hero_count: usize,
    near_count: usize,
    mid_count: usize,
    culled_count: usize,
    active_engines: usize,
    frames_measured: usize,
    avg_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    min_ms: f64,
    max_ms: f64,
    within_60fps_budget_16_67ms: bool,
    within_cosmetic_budget_6ms: bool,
    total_nan_count: u32,
}

#[derive(Serialize)]
struct BenchmarkReport {
    actor_id: String,
    clip: String,
    dt_sec: f32,
    near_skin_project_interval: u64,
    naive_21_vs_lod_21_speedup: f64,
    naive_21_vs_mmo_120_speedup: f64,
    scenarios: Vec<ScenarioResult>,
}

#[allow(clippy::too_many_arguments)]
fn summarize(
    name: &str,
    total_actors: usize,
    hero_count: usize,
    near_count: usize,
    mid_count: usize,
    culled_count: usize,
    active_engines: usize,
    mut samples_ms: Vec<f64>,
    total_nan_count: u32,
) -> ScenarioResult {
    samples_ms.sort_by(|a, b| a.total_cmp(b));
    let n = samples_ms.len();
    let avg_ms = samples_ms.iter().sum::<f64>() / (n.max(1) as f64);
    let p95_ms = samples_ms[((n as f64 * 0.95).floor() as usize).min(n - 1)];
    let p99_ms = samples_ms[((n as f64 * 0.99).floor() as usize).min(n - 1)];
    let min_ms = samples_ms[0];
    let max_ms = samples_ms[n - 1];
    ScenarioResult {
        name: name.to_string(),
        total_actors,
        hero_count,
        near_count,
        mid_count,
        culled_count,
        active_engines,
        frames_measured: n,
        avg_ms,
        p95_ms,
        p99_ms,
        min_ms,
        max_ms,
        within_60fps_budget_16_67ms: p95_ms < 16.67,
        within_cosmetic_budget_6ms: avg_ms < 6.0,
        total_nan_count,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_crowd_scenario(
    name: &str,
    actor: &Arc<forge_assets::ForgeActor>,
    doc: &ForgeDocument,
    near_count_target: usize,
    mid_count_target: usize,
    culled_count_target: usize,
    warmup: usize,
    measured: usize,
    dt: f32,
) -> ScenarioResult {
    let cfg = CosmeticLodConfig {
        frame_budget_ms: 1000.0,
        ..Default::default()
    };
    let mut world = CosmeticCrowdWorld::new(cfg);
    let mut poses = Vec::new();

    let hero = ActorNetPose::hero(0, [0.0, 0.0, 0.0]);
    world.spawn_actor_shared(0, Arc::clone(actor), doc.clone(), hero);
    poses.push(hero);

    let mut next_id = 1u64;
    for i in 0..near_count_target {
        let angle = (i as f64) * std::f64::consts::TAU / (near_count_target.max(1) as f64);
        let r = 5.0 + (i % 5) as f64 * 2.0;
        let p = ActorNetPose::remote(next_id, [r * angle.cos(), 0.0, r * angle.sin()], true, 1.0);
        world.spawn_actor_shared(next_id, Arc::clone(actor), doc.clone(), p);
        poses.push(p);
        next_id += 1;
    }
    for i in 0..mid_count_target {
        let angle = (i as f64) * std::f64::consts::TAU / (mid_count_target.max(1) as f64);
        let r = 22.0 + (i % 5) as f64 * 2.0;
        let p = ActorNetPose::remote(next_id, [r * angle.cos(), 0.0, r * angle.sin()], true, 0.0);
        world.spawn_actor_shared(next_id, Arc::clone(actor), doc.clone(), p);
        poses.push(p);
        next_id += 1;
    }
    for i in 0..culled_count_target {
        let angle = (i as f64) * std::f64::consts::TAU / (culled_count_target.max(1) as f64);
        let r = 45.0 + (i % 10) as f64 * 5.0;
        let p = ActorNetPose::remote(next_id, [r * angle.cos(), 0.0, r * angle.sin()], true, 0.0);
        world.spawn_actor_shared(next_id, Arc::clone(actor), doc.clone(), p);
        poses.push(p);
        next_id += 1;
    }

    world.update_camera_and_poses([0.0, 0.0, 0.0], &poses);
    for _ in 0..warmup {
        world.step(dt);
    }

    let mut samples = Vec::with_capacity(measured);
    let mut last_t = forge_physics::CosmeticCrowdTelemetry::default();
    let mut max_nans = 0u32;
    for _ in 0..measured {
        let t = world.step(dt);
        samples.push(t.step_time_ms);
        max_nans = max_nans.max(t.total_nan_count);
        last_t = t;
    }

    summarize(
        name,
        last_t.total_actors,
        last_t.hero_count,
        last_t.near_count,
        last_t.mid_count,
        last_t.culled_count,
        last_t.active_engines,
        samples,
        max_nans,
    )
}

fn main() {
    let actor = Arc::new(load_actor_by_id_or_path("alet_default").expect("load alet_default"));
    let mut doc = ForgeDocument::default();
    doc.timeline.clip = MotionClipId::JumpLand;

    let dt = 1.0 / 60.0;

    // 1. Naive Baseline: 21 actors running full Hero sequentially (15 measured frames after 3 warmup)
    let s_naive = {
        let mut naive_engines: Vec<(SimulationEngine, ForgeDocument)> = (0..21)
            .map(|_| (SimulationEngine::new((*actor).clone(), &doc), doc.clone()))
            .collect();
        for _ in 0..3 {
            for (eng, d) in &mut naive_engines {
                eng.step(d, dt);
            }
        }
        let mut naive_samples = Vec::with_capacity(15);
        for _ in 0..15 {
            let t0 = Instant::now();
            for (eng, d) in &mut naive_engines {
                eng.step(d, dt);
            }
            naive_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let mut naive_nans = 0u32;
        for (eng, _) in &naive_engines {
            naive_nans = naive_nans.saturating_add(eng.phase2_nan_count());
        }
        summarize(
            "Naive 21x Full Hero (Sequential)",
            21,
            21,
            0,
            0,
            0,
            21,
            naive_samples,
            naive_nans,
        )
    };

    // 2. Party 11 (1 Hero + 10 Near)
    let s_party11 = run_crowd_scenario(
        "Party 11 (1 Hero + 10 Near, Parallel LOD)",
        &actor,
        &doc,
        10,
        0,
        0,
        6,
        60,
        dt,
    );

    // 3. Crowd 21 (1 Hero + 10 Near + 10 Mid)
    let s_crowd21 = run_crowd_scenario(
        "Crowd 21 (1 Hero + 10 Near + 10 Mid, Parallel LOD)",
        &actor,
        &doc,
        10,
        10,
        0,
        6,
        60,
        dt,
    );

    // 4. MO 32-Player (1 Hero + 10 Near + 10 Mid + 11 Culled)
    let s_mo32 = run_crowd_scenario(
        "MO 32-Player (1 Hero + 10 Near + 10 Mid + 11 Culled)",
        &actor,
        &doc,
        10,
        10,
        11,
        6,
        60,
        dt,
    );

    // 5. MMO 120-Player (1 Hero + 10 Near + 10 Mid + 99 Culled, ONLY 21 Resident Engines!)
    let s_mmo120 = run_crowd_scenario(
        "MMO 120-Player (1 Hero + 10 Near + 10 Mid + 99 Culled)",
        &actor,
        &doc,
        10,
        10,
        99,
        6,
        60,
        dt,
    );

    let speedup_21 = s_naive.avg_ms / s_crowd21.avg_ms.max(1e-6);
    let speedup_120 = s_naive.avg_ms / s_mmo120.avg_ms.max(1e-6);

    let report = BenchmarkReport {
        actor_id: "alet_default".to_string(),
        clip: "JumpLand".to_string(),
        dt_sec: dt,
        near_skin_project_interval: CosmeticLodConfig::default().near_skin_project_interval,
        naive_21_vs_lod_21_speedup: speedup_21,
        naive_21_vs_mmo_120_speedup: speedup_120,
        scenarios: vec![s_naive, s_party11, s_crowd21, s_mo32, s_mmo120],
    };

    println!("=== Hyper-Realistic Cosmetic Physics LOD Benchmark (alet_default, JumpLand) ===");
    println!(
        "{:<55} | {:>4} | {:>7} | {:>7} | {:>7} | {:>3}",
        "Scenario", "Eng", "Avg ms", "P95 ms", "P99 ms", "NaN"
    );
    println!("{}", "-".repeat(98));
    for s in &report.scenarios {
        println!(
            "{:<55} | {:>4} | {:>7.3} | {:>7.3} | {:>7.3} | {:>3}",
            s.name, s.active_engines, s.avg_ms, s.p95_ms, s.p99_ms, s.total_nan_count
        );
    }
    println!("{}", "-".repeat(98));
    println!(
        "Speedup (Naive 21 vs Parallel LOD 21):  {:.2}x",
        report.naive_21_vs_lod_21_speedup
    );
    println!(
        "Speedup (Naive 21 vs Parallel MMO 120): {:.2}x",
        report.naive_21_vs_mmo_120_speedup
    );

    let out_dir = std::env::var("FORGE_BENCH_OUT_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("alpy_hero_crowd_bench"));
    fs::create_dir_all(&out_dir).expect("create report directory");
    let out_file = out_dir.join("bench_results.json");
    let json = serde_json::to_string_pretty(&report).expect("serialize benchmark json");
    fs::write(&out_file, json).expect("write bench_results.json");
    println!("Saved JSON report: {}", out_file.display());
}

use crate::pipeline::SimulationEngine;
use forge_assets::ForgeActor;
use forge_core::ForgeDocument;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

/// Multi-tier Level-of-Detail classification for hyper-realistic cosmetic physics
/// spanning single-hero studio -> nearby 10-20 characters -> MO (8-32) -> MMO (100-500+).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CosmeticLodTier {
    /// Tier 0: Player hero. Full 240Hz SoftTissue + TetFEM + 120Hz Hair/VRM + LBS Skinning
    /// + 120Hz Silk XPBD + 180Hz Nylon/SkinDent + unified 131k-tri Skin Projection + biomech sole scans.
    Hero = 0,
    /// Tier 1: Nearby characters (default up to 10; hysteresis enter `<= 16.5 m`, exit `> 19.5 m`).
    /// Full 240Hz SoftTissue + TetFEM + 120Hz Hair/VRM + live LBS+TetFEM vertex skinning every frame
    /// + active Silk XPBD and Nylon/SkinDent stepping with unified 131k-tri skin projection every
    /// `near_skin_project_interval` frames (default `1`, Principle 3 compliant); skips biomech sole scans.
    Near = 1,
    /// Tier 2: Mid-range characters (default up to 10; hysteresis enter `<= 33.0 m`, exit `> 37.0 m`).
    /// Staggered 30Hz half-rate Motion + SoftTissue/TetFEM + Hair/VRM SpringBone + live LBS+TetFEM
    /// vertex skinning + active Silk XPBD and Nylon/SkinDent stepping and unified 131k-tri skin projection
    /// on active frames (and immediately on wake/teleport resync); skips biomech sole scans.
    Mid = 2,
    /// Tier 3: Far, out-of-frustum, or beyond-budget characters.
    /// Zero cosmetic physics stepping AND zero resident `SimulationEngine` allocation
    /// (recycled into archetype pool); automatically materializes & resyncs on wake.
    Culled = 3,
}

/// Configuration for distance hysteresis, hard tier caps, discontinuity guards,
/// lazy engine pooling, and the adaptive frame-time budget governor.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CosmeticLodConfig {
    /// Distance (meters) below which a Mid/Culled actor may promote into Near.
    pub near_enter_m: f64,
    /// Distance (meters) above which a Near actor demotes out of Near (hysteresis band).
    pub near_exit_m: f64,
    /// Distance (meters) below which a Culled actor may promote into Mid.
    pub mid_enter_m: f64,
    /// Distance (meters) above which a Mid actor demotes into Culled (hysteresis band).
    pub mid_exit_m: f64,
    /// Out-of-frustum actors within this radius around the camera stay eligible to prevent
    /// pop-in during rapid 180-degree camera turns.
    pub behind_camera_keep_m: f64,
    /// Maximum simultaneous Tier 1 (Near) actors.
    pub max_near: usize,
    /// Maximum simultaneous Tier 2 (Mid) actors.
    pub max_mid: usize,
    /// Minimum Tier 1 cap the adaptive budget governor is allowed to throttle down to.
    pub min_near_cap: usize,
    /// Virtual distance reduction (meters) per 1.0 unit of `combat_focus` (Donnybrook attention).
    pub focus_distance_bonus_m: f64,
    /// Frame-to-frame world position delta (meters) that triggers automatic solver resync.
    pub teleport_threshold_m: f64,
    /// Target CPU frame budget (milliseconds) for all cosmetic physics combined.
    pub frame_budget_ms: f64,
    /// Cooldown frames after throttling before the governor begins restoring capacity.
    pub budget_cooldown_frames: u32,
    /// Consecutive over-budget frames required before throttling (prevents single-frame hitch false positives).
    pub budget_overload_frames: u32,
    /// EMA smoothing factor (0..1) for measured cosmetic physics step time.
    pub ema_alpha: f64,
    /// Stagger interval (in frames) for full 131k-tri skin projection on Tier 1 (Near) actors.
    /// `1` (default, Principle 3 compliant) projects every active frame for 0-intersection accuracy.
    /// `0` disables triangle projection (explicit opt-out only).
    pub near_skin_project_interval: u64,
    /// Maximum recycled `SimulationEngine` instances kept warm per archetype in the pool.
    pub max_pooled_engines_per_archetype: usize,
}

impl Default for CosmeticLodConfig {
    fn default() -> Self {
        Self {
            near_enter_m: 16.5,
            near_exit_m: 19.5,
            mid_enter_m: 33.0,
            mid_exit_m: 37.0,
            behind_camera_keep_m: 3.5,
            max_near: 10,
            max_mid: 10,
            min_near_cap: 2,
            focus_distance_bonus_m: 2.5,
            teleport_threshold_m: 1.5,
            frame_budget_ms: 6.0,
            budget_cooldown_frames: 15,
            budget_overload_frames: 3,
            ema_alpha: 0.25,
            near_skin_project_interval: 1,
            max_pooled_engines_per_archetype: 4,
        }
    }
}

/// Network/game-state pose snapshot fed from local gameplay or `network-library` (MO -> MMO).
/// Uses 64-bit world coordinates (Large World Coordinates) to eliminate float32 precision drift.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ActorNetPose {
    pub actor_id: u64,
    pub world_pos: [f64; 3],
    pub yaw_rad: f32,
    pub root_vel: [f32; 3],
    pub is_hero: bool,
    pub in_frustum: bool,
    /// Attention/priority weight (0.0..=10.0), e.g., duel target, party member, boss.
    pub combat_focus: f32,
    /// Monotonic counter incremented on server reconciliation snap, teleport, or zone handoff.
    pub discontinuity_token: u32,
}

impl ActorNetPose {
    pub fn hero(actor_id: u64, world_pos: [f64; 3]) -> Self {
        Self {
            actor_id,
            world_pos,
            yaw_rad: 0.0,
            root_vel: [0.0; 3],
            is_hero: true,
            in_frustum: true,
            combat_focus: 10.0,
            discontinuity_token: 0,
        }
    }

    pub fn remote(actor_id: u64, world_pos: [f64; 3], in_frustum: bool, combat_focus: f32) -> Self {
        Self {
            actor_id,
            world_pos,
            yaw_rad: 0.0,
            root_vel: [0.0; 3],
            is_hero: false,
            in_frustum,
            combat_focus,
            discontinuity_token: 0,
        }
    }
}

/// Per-frame telemetry emitted by `CosmeticCrowdWorld::step`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CosmeticCrowdTelemetry {
    pub frame_index: u64,
    pub total_actors: usize,
    pub hero_count: usize,
    pub near_count: usize,
    pub mid_count: usize,
    pub culled_count: usize,
    /// Number of resident `SimulationEngine` instances currently attached to active slots (bounded by active caps!).
    pub active_engines: usize,
    /// Number of warm recycled engines held in the archetype pool.
    pub pooled_engines: usize,
    pub effective_max_near: usize,
    pub effective_max_mid: usize,
    pub step_time_ms: f64,
    pub ema_step_time_ms: f64,
    pub budget_throttled_count: u64,
    pub teleport_resync_count: u64,
    pub wake_resync_count: u64,
    pub pool_reuse_count: u64,
    pub tier_transitions: u64,
    pub total_nan_count: u32,
}

/// One character slot inside `CosmeticCrowdWorld`.
/// Shares immutable mesh/morph data via `Arc<ForgeActor>` and materializes a `SimulationEngine`
/// lazily ONLY while active (`Hero | Near | Mid`), keeping Culled MMO actors near zero RAM!
pub struct CrowdActorSlot {
    pub actor_id: u64,
    pub template: Arc<ForgeActor>,
    pub engine: Option<SimulationEngine>,
    pub doc: ForgeDocument,
    pub tier: CosmeticLodTier,
    pub net_pose: ActorNetPose,
    pub last_distance_m: f64,
    archetype_key: usize,
    prev_world_pos: Option<[f64; 3]>,
    prev_discontinuity_token: u32,
    pending_teleport_resync: bool,
    pending_wake_resync: bool,
}

/// High 2: Archetype pool bucket guarded by a `Weak<ForgeActor>` reference.
/// Holding `Weak<ForgeActor>` guarantees Rust's allocator CANNOT free or reuse the `ArcInner`
/// heap address while this bucket exists (eliminating ABA pointer-reuse across different models!),
/// and lets `prune_dead_pools()` drop stale engines as soon as the last strong `Arc` disappears.
struct PooledArchetypeBucket {
    owner: std::sync::Weak<ForgeActor>,
    engines: Vec<SimulationEngine>,
}

/// Multi-character cosmetic physics runtime with:
/// - 4-tier LOD (`Hero / Near / Mid / Culled`) + distance hysteresis + frustum & Donnybrook combat-focus priority,
/// - Lazy engine materialization + archetype solver pooling (keeps 120-500+ MMO actors bounded to <=21 resident engines!),
/// - Teleport/discontinuity & wake-from-Culled zero-explosion resync guards,
/// - Sustained-overload adaptive frame-budget governor, and lock-free `rayon` parallel stepping.
pub struct CosmeticCrowdWorld {
    pub config: CosmeticLodConfig,
    pub camera_pos: [f64; 3],
    pub frame_index: u64,
    pub actors: Vec<CrowdActorSlot>,
    id_to_index: HashMap<u64, usize>,
    engine_pool: HashMap<usize, PooledArchetypeBucket>,
    effective_max_near: usize,
    effective_max_mid: usize,
    cooldown_remaining: u32,
    overload_streak: u32,
    ema_step_time_ms: f64,
    ema_initialized: bool,
    budget_throttled_count: u64,
    teleport_resync_count: u64,
    wake_resync_count: u64,
    pool_reuse_count: u64,
    tier_transitions: u64,
}

impl CosmeticCrowdWorld {
    pub fn new(config: CosmeticLodConfig) -> Self {
        let max_near = config.max_near;
        let max_mid = config.max_mid;
        Self {
            config,
            camera_pos: [0.0; 3],
            frame_index: 0,
            actors: Vec::new(),
            id_to_index: HashMap::new(),
            engine_pool: HashMap::new(),
            effective_max_near: max_near,
            effective_max_mid: max_mid,
            cooldown_remaining: 0,
            overload_streak: 0,
            ema_step_time_ms: 0.0,
            ema_initialized: false,
            budget_throttled_count: 0,
            teleport_resync_count: 0,
            wake_resync_count: 0,
            pool_reuse_count: 0,
            tier_transitions: 0,
        }
    }

    /// Spawns a new actor using a shared `Arc<ForgeActor>` archetype template.
    /// Only Hero actors materialize an engine immediately; remote actors start `Culled`
    /// with zero solver memory until `update_camera_and_poses` promotes them into `Near`/`Mid`!
    pub fn spawn_actor_shared(
        &mut self,
        actor_id: u64,
        template: Arc<ForgeActor>,
        doc: ForgeDocument,
        initial_pose: ActorNetPose,
    ) -> usize {
        let archetype_key = Arc::as_ptr(&template) as usize;
        let (initial_tier, engine) = if initial_pose.is_hero {
            let mut eng = self.acquire_engine(archetype_key, &template, &doc);
            eng.resync_cosmetic_solvers(&doc);
            (CosmeticLodTier::Hero, Some(eng))
        } else {
            (CosmeticLodTier::Culled, None)
        };

        let slot = CrowdActorSlot {
            actor_id,
            template,
            engine,
            doc,
            tier: initial_tier,
            net_pose: initial_pose,
            last_distance_m: distance_f64(self.camera_pos, initial_pose.world_pos),
            archetype_key,
            prev_world_pos: Some(initial_pose.world_pos),
            prev_discontinuity_token: initial_pose.discontinuity_token,
            pending_teleport_resync: false,
            pending_wake_resync: false,
        };

        if let Some(&idx) = self.id_to_index.get(&actor_id) {
            let mut old = std::mem::replace(&mut self.actors[idx], slot);
            if let Some(old_eng) = old.engine.take()
                && Arc::strong_count(&old.template) > 1
            {
                self.release_engine(old.archetype_key, &old.template, old_eng);
            }
            drop(old);
            self.prune_dead_pools();
            idx
        } else {
            let idx = self.actors.len();
            self.actors.push(slot);
            self.id_to_index.insert(actor_id, idx);
            idx
        }
    }

    /// Convenience wrapper accepting an owned `ForgeActor` (wraps in `Arc`).
    /// For MO/MMO crowds sharing archetypes, prefer `spawn_actor_shared` to reuse the same `Arc`.
    pub fn spawn_actor(
        &mut self,
        actor_id: u64,
        actor: ForgeActor,
        doc: ForgeDocument,
        initial_pose: ActorNetPose,
    ) -> usize {
        self.spawn_actor_shared(actor_id, Arc::new(actor), doc, initial_pose)
    }

    /// Removes an actor by `actor_id`, recycling its `SimulationEngine` into the archetype pool
    /// ONLY if another live strong reference to the same `Arc<ForgeActor>` archetype still exists.
    pub fn remove_actor(&mut self, actor_id: u64) -> bool {
        let Some(idx) = self.id_to_index.remove(&actor_id) else {
            return false;
        };
        let mut removed = self.actors.swap_remove(idx);
        if let Some(eng) = removed.engine.take()
            && Arc::strong_count(&removed.template) > 1
        {
            self.release_engine(removed.archetype_key, &removed.template, eng);
        }
        drop(removed);
        self.prune_dead_pools();
        if let Some(swapped) = self.actors.get(idx) {
            self.id_to_index.insert(swapped.actor_id, idx);
        }
        true
    }

    pub fn get_actor(&self, actor_id: u64) -> Option<&CrowdActorSlot> {
        self.id_to_index
            .get(&actor_id)
            .and_then(|&idx| self.actors.get(idx))
    }

    pub fn get_actor_mut(&mut self, actor_id: u64) -> Option<&mut CrowdActorSlot> {
        self.id_to_index
            .get(&actor_id)
            .copied()
            .and_then(move |idx| self.actors.get_mut(idx))
    }

    pub fn effective_caps(&self) -> (usize, usize) {
        (self.effective_max_near, self.effective_max_mid)
    }

    pub fn active_engine_count(&self) -> usize {
        self.actors.iter().filter(|s| s.engine.is_some()).count()
    }

    pub fn pooled_engine_count(&self) -> usize {
        self.engine_pool
            .values()
            .filter(|b| b.owner.strong_count() > 0)
            .map(|b| b.engines.len())
            .sum()
    }

    pub fn pool_reuse_count(&self) -> u64 {
        self.pool_reuse_count
    }

    pub fn frame_index(&self) -> u64 {
        self.frame_index
    }

    fn prune_dead_pools(&mut self) {
        self.engine_pool
            .retain(|_, bucket| bucket.owner.strong_count() > 0 && !bucket.engines.is_empty());
    }

    fn acquire_engine(
        &mut self,
        archetype_key: usize,
        template: &Arc<ForgeActor>,
        doc: &ForgeDocument,
    ) -> SimulationEngine {
        self.prune_dead_pools();
        let mut drop_stale_bucket = false;
        if let Some(bucket) = self.engine_pool.get_mut(&archetype_key) {
            let same_archetype = bucket
                .owner
                .upgrade()
                .is_some_and(|live| Arc::ptr_eq(&live, template));
            if same_archetype {
                if let Some(mut eng) = bucket.engines.pop() {
                    self.pool_reuse_count = self.pool_reuse_count.saturating_add(1);
                    eng.reset_for_pool_reuse(doc);
                    return eng;
                }
            } else {
                drop_stale_bucket = true;
            }
        }
        if drop_stale_bucket {
            self.engine_pool.remove(&archetype_key);
        }
        SimulationEngine::new((**template).clone(), doc)
    }

    fn release_engine(
        &mut self,
        archetype_key: usize,
        template: &Arc<ForgeActor>,
        mut engine: SimulationEngine,
    ) {
        // H2-02: Immediately clear any previous actor's external motion clip before pooling.
        engine.set_external_motion(None);
        self.prune_dead_pools();
        let max_keep = self.config.max_pooled_engines_per_archetype;
        if max_keep == 0 {
            return;
        }
        let bucket = self
            .engine_pool
            .entry(archetype_key)
            .or_insert_with(|| PooledArchetypeBucket {
                owner: Arc::downgrade(template),
                engines: Vec::new(),
            });
        if !bucket
            .owner
            .upgrade()
            .is_some_and(|live| Arc::ptr_eq(&live, template))
        {
            bucket.owner = Arc::downgrade(template);
            bucket.engines.clear();
        }
        if bucket.engines.len() < max_keep {
            bucket.engines.push(engine);
        }
    }

    /// Updates camera position and incoming actor network/game poses, flags teleport or
    /// discontinuity resyncs, and recomputes all LOD tiers with hysteresis + priority caps.
    pub fn update_camera_and_poses(&mut self, camera_pos: [f64; 3], updates: &[ActorNetPose]) {
        self.camera_pos = camera_pos;
        let teleport_thresh = self.config.teleport_threshold_m.max(0.05);

        for &upd in updates {
            if let Some(&idx) = self.id_to_index.get(&upd.actor_id) {
                let slot = &mut self.actors[idx];
                let jumped = slot
                    .prev_world_pos
                    .is_some_and(|prev| distance_f64(prev, upd.world_pos) > teleport_thresh);
                let token_changed = upd.discontinuity_token != slot.prev_discontinuity_token;
                if jumped || token_changed {
                    slot.pending_teleport_resync = true;
                }
                slot.net_pose = upd;
                slot.prev_world_pos = Some(upd.world_pos);
                slot.prev_discontinuity_token = upd.discontinuity_token;
            }
        }

        self.reclassify_tiers();
    }

    /// Recomputes `CosmeticLodTier` for every actor using hysteresis bands, frustum culling,
    /// Donnybrook combat-focus priority, effective capacity caps, and lazy engine pooling.
    pub fn reclassify_tiers(&mut self) {
        let cam = self.camera_pos;
        let cfg = &self.config;
        let n = self.actors.len();

        let mut desired = vec![CosmeticLodTier::Culled; n];
        let mut near_candidates: Vec<(f64, u64, usize)> = Vec::new();
        let mut mid_candidates: Vec<(f64, u64, usize)> = Vec::new();

        for (idx, slot) in self.actors.iter_mut().enumerate() {
            let dist = distance_f64(cam, slot.net_pose.world_pos);
            slot.last_distance_m = dist;

            if slot.net_pose.is_hero {
                desired[idx] = CosmeticLodTier::Hero;
                continue;
            }

            if !slot.net_pose.in_frustum && dist > cfg.behind_camera_keep_m {
                desired[idx] = CosmeticLodTier::Culled;
                continue;
            }

            let focus = slot.net_pose.combat_focus.clamp(0.0, 10.0) as f64;
            let priority_score = (dist - focus * cfg.focus_distance_bonus_m).max(0.0);

            let candidate = match slot.tier {
                CosmeticLodTier::Near => {
                    if dist <= cfg.near_exit_m {
                        CosmeticLodTier::Near
                    } else if dist <= cfg.mid_exit_m {
                        CosmeticLodTier::Mid
                    } else {
                        CosmeticLodTier::Culled
                    }
                }
                CosmeticLodTier::Mid => {
                    if dist <= cfg.near_enter_m {
                        CosmeticLodTier::Near
                    } else if dist <= cfg.mid_exit_m {
                        CosmeticLodTier::Mid
                    } else {
                        CosmeticLodTier::Culled
                    }
                }
                CosmeticLodTier::Culled | CosmeticLodTier::Hero => {
                    if dist <= cfg.near_enter_m {
                        CosmeticLodTier::Near
                    } else if dist <= cfg.mid_enter_m {
                        CosmeticLodTier::Mid
                    } else {
                        CosmeticLodTier::Culled
                    }
                }
            };

            match candidate {
                CosmeticLodTier::Near => near_candidates.push((priority_score, slot.actor_id, idx)),
                CosmeticLodTier::Mid => mid_candidates.push((priority_score, slot.actor_id, idx)),
                CosmeticLodTier::Culled | CosmeticLodTier::Hero => {}
            }
        }

        let cmp_cand = |a: &(f64, u64, usize), b: &(f64, u64, usize)| {
            a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
        };
        near_candidates.sort_by(cmp_cand);

        let max_near = self.effective_max_near.min(cfg.max_near);
        let max_mid = self.effective_max_mid.min(cfg.max_mid);

        for (rank, &cand) in near_candidates.iter().enumerate() {
            if rank < max_near {
                desired[cand.2] = CosmeticLodTier::Near;
            } else {
                mid_candidates.push(cand);
            }
        }

        mid_candidates.sort_by(cmp_cand);
        for (rank, &cand) in mid_candidates.iter().enumerate() {
            if rank < max_mid {
                desired[cand.2] = CosmeticLodTier::Mid;
            } else {
                desired[cand.2] = CosmeticLodTier::Culled;
            }
        }

        // Phase 1: Demote to Culled FIRST so recycled engines return to the pool immediately
        // and can be reused zero-allocation by newly promoted actors in Phase 2!
        let mut released: Vec<(usize, Arc<ForgeActor>, SimulationEngine)> = Vec::new();
        for (idx, &new_tier) in desired.iter().enumerate() {
            let slot = &mut self.actors[idx];
            if new_tier == CosmeticLodTier::Culled {
                if slot.tier != CosmeticLodTier::Culled {
                    self.tier_transitions = self.tier_transitions.saturating_add(1);
                    slot.tier = CosmeticLodTier::Culled;
                }
                if let Some(eng) = slot.engine.take() {
                    released.push((slot.archetype_key, Arc::clone(&slot.template), eng));
                }
            }
        }
        for (key, tmpl, eng) in released {
            self.release_engine(key, &tmpl, eng);
        }

        // Phase 2: Promote active actors and lazily materialize / reuse pooled engines.
        for (idx, &new_tier) in desired.iter().enumerate() {
            if new_tier == CosmeticLodTier::Culled {
                continue;
            }
            let old_tier = self.actors[idx].tier;
            if old_tier != new_tier {
                self.tier_transitions = self.tier_transitions.saturating_add(1);
                if old_tier == CosmeticLodTier::Culled {
                    self.actors[idx].pending_wake_resync = true;
                }
                self.actors[idx].tier = new_tier;
            }
            if self.actors[idx].engine.is_none() {
                let key = self.actors[idx].archetype_key;
                let tmpl = Arc::clone(&self.actors[idx].template);
                let doc_ref = self.actors[idx].doc.clone();
                let eng = self.acquire_engine(key, &tmpl, &doc_ref);
                self.actors[idx].engine = Some(eng);
                self.actors[idx].pending_wake_resync = true;
            }
        }
    }

    /// Steps all active actors in parallel using `rayon` according to their assigned `CosmeticLodTier`,
    /// applies teleport/wake resync guards, and updates the adaptive frame-budget governor.
    pub fn step(&mut self, dt: f32) -> CosmeticCrowdTelemetry {
        self.step_internal(dt, None)
    }

    /// Deterministic hook allowing tests to feed synthetic frame durations into the budget governor.
    pub fn step_with_budget_sample(&mut self, dt: f32, synthetic_ms: f64) -> CosmeticCrowdTelemetry {
        self.step_internal(dt, Some(synthetic_ms))
    }

    fn step_internal(&mut self, dt: f32, synthetic_ms: Option<f64>) -> CosmeticCrowdTelemetry {
        let frame_idx = self.frame_index;
        let near_interval = self.config.near_skin_project_interval;
        let t0 = Instant::now();

        let (teleports, wakes, nans) = self
            .actors
            .par_iter_mut()
            .enumerate()
            .map(|(slot_idx, slot)| {
                if slot.tier == CosmeticLodTier::Culled {
                    return (0u64, 0u64, 0u32);
                }
                let Some(engine) = slot.engine.as_mut() else {
                    return (0u64, 0u64, 0u32);
                };

                let mut tp_cnt = 0u64;
                let mut wake_cnt = 0u64;
                if slot.pending_teleport_resync || slot.pending_wake_resync {
                    if slot.pending_teleport_resync {
                        tp_cnt = 1;
                    }
                    if slot.pending_wake_resync {
                        wake_cnt = 1;
                    }
                    engine.resync_cosmetic_solvers(&slot.doc);
                    slot.pending_teleport_resync = false;
                    slot.pending_wake_resync = false;
                }

                engine.step_with_lod(
                    &mut slot.doc,
                    dt,
                    slot.tier,
                    frame_idx,
                    slot_idx,
                    near_interval,
                );

                let slot_nans = engine
                    .soft_tissue
                    .telemetry
                    .nan_count
                    .saturating_add(engine.tet_fem.telemetry.nan_count)
                    .saturating_add(engine.phase2_nan_count());
                (tp_cnt, wake_cnt, slot_nans)
            })
            .reduce(
                || (0u64, 0u64, 0u32),
                |a, b| {
                    (
                        a.0.saturating_add(b.0),
                        a.1.saturating_add(b.1),
                        a.2.saturating_add(b.2),
                    )
                },
            );

        let measured_ms = synthetic_ms.unwrap_or_else(|| t0.elapsed().as_secs_f64() * 1000.0);
        self.teleport_resync_count = self.teleport_resync_count.saturating_add(teleports);
        self.wake_resync_count = self.wake_resync_count.saturating_add(wakes);
        self.update_budget_governor(measured_ms);
        self.frame_index = self.frame_index.saturating_add(1);

        let mut hero_count = 0usize;
        let mut near_count = 0usize;
        let mut mid_count = 0usize;
        let mut culled_count = 0usize;
        let mut active_engines = 0usize;
        for slot in &self.actors {
            if slot.engine.is_some() {
                active_engines += 1;
            }
            match slot.tier {
                CosmeticLodTier::Hero => hero_count += 1,
                CosmeticLodTier::Near => near_count += 1,
                CosmeticLodTier::Mid => mid_count += 1,
                CosmeticLodTier::Culled => culled_count += 1,
            }
        }

        CosmeticCrowdTelemetry {
            frame_index: self.frame_index,
            total_actors: self.actors.len(),
            hero_count,
            near_count,
            mid_count,
            culled_count,
            active_engines,
            pooled_engines: self.pooled_engine_count(),
            effective_max_near: self.effective_max_near,
            effective_max_mid: self.effective_max_mid,
            step_time_ms: measured_ms,
            ema_step_time_ms: self.ema_step_time_ms,
            budget_throttled_count: self.budget_throttled_count,
            teleport_resync_count: self.teleport_resync_count,
            wake_resync_count: self.wake_resync_count,
            pool_reuse_count: self.pool_reuse_count,
            tier_transitions: self.tier_transitions,
            total_nan_count: nans,
        }
    }

    fn update_budget_governor(&mut self, measured_ms: f64) {
        let alpha = self.config.ema_alpha.clamp(0.05, 1.0);
        if !self.ema_initialized {
            self.ema_step_time_ms = measured_ms;
            self.ema_initialized = true;
        } else {
            self.ema_step_time_ms = alpha * measured_ms + (1.0 - alpha) * self.ema_step_time_ms;
        }

        let budget = self.config.frame_budget_ms.max(0.25);
        let needed_streak = self.config.budget_overload_frames.max(1);
        if self.ema_step_time_ms > budget {
            self.overload_streak = self.overload_streak.saturating_add(1);
            if self.overload_streak >= needed_streak {
                let min_near = self.config.min_near_cap.min(self.config.max_near);
                let mut throttled = false;
                if self.effective_max_near > min_near {
                    self.effective_max_near -= 1;
                    throttled = true;
                } else if self.effective_max_mid > 0 {
                    self.effective_max_mid -= 1;
                    throttled = true;
                }
                if throttled {
                    self.budget_throttled_count = self.budget_throttled_count.saturating_add(1);
                    self.cooldown_remaining = self.config.budget_cooldown_frames;
                    self.overload_streak = 0;
                    self.reclassify_tiers();
                }
            }
        } else {
            self.overload_streak = 0;
            if self.cooldown_remaining > 0 {
                self.cooldown_remaining -= 1;
            } else if self.ema_step_time_ms < budget * 0.72 {
                let mut recovered = false;
                if self.effective_max_mid < self.config.max_mid {
                    self.effective_max_mid += 1;
                    recovered = true;
                } else if self.effective_max_near < self.config.max_near {
                    self.effective_max_near += 1;
                    recovered = true;
                }
                if recovered {
                    self.cooldown_remaining = (self.config.budget_cooldown_frames / 2).max(1);
                    self.reclassify_tiers();
                }
            }
        }
    }
}

#[inline]
fn distance_f64(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_actor_cache::load_actor_by_id_or_path;
    use forge_core::MotionClipId;
    use std::sync::OnceLock;

    fn shared_alet_arc() -> Arc<ForgeActor> {
        static ACTOR: OnceLock<Arc<ForgeActor>> = OnceLock::new();
        Arc::clone(
            ACTOR.get_or_init(|| {
                Arc::new(load_actor_by_id_or_path("alet_default").expect("load alet_default"))
            }),
        )
    }

    #[test]
    fn hysteresis_prevents_boundary_oscillation() {
        let actor = shared_alet_arc();
        let mut world = CosmeticCrowdWorld::new(CosmeticLodConfig::default());
        world.spawn_actor_shared(
            1,
            actor,
            ForgeDocument::default(),
            ActorNetPose::remote(1, [15.0, 0.0, 0.0], true, 0.0),
        );

        world.update_camera_and_poses(
            [0.0, 0.0, 0.0],
            &[ActorNetPose::remote(1, [15.0, 0.0, 0.0], true, 0.0)],
        );
        assert_eq!(world.get_actor(1).unwrap().tier, CosmeticLodTier::Near);
        let transitions_after_enter = world.tier_transitions;

        for &x in &[17.8, 18.2, 19.4, 17.0, 19.49, 16.6] {
            world.update_camera_and_poses(
                [0.0, 0.0, 0.0],
                &[ActorNetPose::remote(1, [x, 0.0, 0.0], true, 0.0)],
            );
            assert_eq!(
                world.get_actor(1).unwrap().tier,
                CosmeticLodTier::Near,
                "unexpected flip at x={x}"
            );
        }
        assert_eq!(world.tier_transitions, transitions_after_enter);

        world.update_camera_and_poses(
            [0.0, 0.0, 0.0],
            &[ActorNetPose::remote(1, [19.6, 0.0, 0.0], true, 0.0)],
        );
        assert_eq!(world.get_actor(1).unwrap().tier, CosmeticLodTier::Mid);

        world.update_camera_and_poses(
            [0.0, 0.0, 0.0],
            &[ActorNetPose::remote(1, [17.5, 0.0, 0.0], true, 0.0)],
        );
        assert_eq!(world.get_actor(1).unwrap().tier, CosmeticLodTier::Mid);

        world.update_camera_and_poses(
            [0.0, 0.0, 0.0],
            &[ActorNetPose::remote(1, [16.4, 0.0, 0.0], true, 0.0)],
        );
        assert_eq!(world.get_actor(1).unwrap().tier, CosmeticLodTier::Near);
    }

    #[test]
    fn capacity_caps_and_donnybrook_focus_priority() {
        let actor = shared_alet_arc();
        let cfg = CosmeticLodConfig {
            frame_budget_ms: 1000.0,
            ..Default::default()
        };
        let mut world = CosmeticCrowdWorld::new(cfg);

        let mut poses = Vec::with_capacity(26);
        let hero_pose = ActorNetPose::hero(0, [0.0, 0.0, 0.0]);
        world.spawn_actor_shared(0, Arc::clone(&actor), ForgeDocument::default(), hero_pose);
        poses.push(hero_pose);

        for i in 1..=25u64 {
            let (dist, focus) = if i == 25 {
                (14.5, 8.0)
            } else {
                (2.0 + i as f64 * 0.45, 0.0)
            };
            let p = ActorNetPose::remote(i, [dist, 0.0, 0.0], true, focus);
            world.spawn_actor_shared(i, Arc::clone(&actor), ForgeDocument::default(), p);
            poses.push(p);
        }

        world.update_camera_and_poses([0.0, 0.0, 0.0], &poses);
        let t = world.step(1.0 / 60.0);
        assert_eq!(t.hero_count, 1);
        assert_eq!(t.near_count, 10);
        assert_eq!(t.mid_count, 10);
        assert_eq!(t.culled_count, 5);
        assert_eq!(t.active_engines, 21);
        assert_eq!(t.total_nan_count, 0);

        assert_eq!(
            world.get_actor(25).unwrap().tier,
            CosmeticLodTier::Near,
            "high combat_focus target must be prioritized into Near"
        );
    }

    #[test]
    fn teleport_and_discontinuity_token_guard_zero_nan() {
        let actor = shared_alet_arc();
        let mut world = CosmeticCrowdWorld::new(CosmeticLodConfig::default());
        let mut doc = ForgeDocument::default();
        doc.timeline.clip = MotionClipId::JumpLand;
        doc.timeline.time_scale = 2.0;

        let p0 = ActorNetPose::hero(0, [0.0, 0.0, 0.0]);
        let p1 = ActorNetPose::remote(1, [4.0, 0.0, 0.0], true, 1.0);
        let p2 = ActorNetPose::remote(2, [6.0, 0.0, 0.0], true, 1.0);
        world.spawn_actor_shared(0, Arc::clone(&actor), doc.clone(), p0);
        world.spawn_actor_shared(1, Arc::clone(&actor), doc.clone(), p1);
        world.spawn_actor_shared(2, actor, doc, p2);
        world.update_camera_and_poses([0.0, 0.0, 0.0], &[p0, p1, p2]);

        for _ in 0..10 {
            let t = world.step(1.0 / 60.0);
            assert_eq!(t.total_nan_count, 0);
        }

        let p0_b = ActorNetPose::hero(0, [100.0, 0.0, 0.0]);
        let p1_b = ActorNetPose::remote(1, [104.0, 0.0, 0.0], true, 1.0);
        let mut p2_b = ActorNetPose::remote(2, [106.0, 0.0, 0.0], true, 1.0);
        p2_b.discontinuity_token = 1;
        world.update_camera_and_poses([100.0, 0.0, 0.0], &[p0_b, p1_b, p2_b]);
        let t = world.step(1.0 / 60.0);
        assert!(
            t.teleport_resync_count >= 3,
            "expected all 3 actors to trigger teleport/discontinuity resync, got {}",
            t.teleport_resync_count
        );
        assert_eq!(t.total_nan_count, 0);
        for slot in &world.actors {
            if let Some(eng) = slot.engine.as_ref() {
                for n in &eng.soft_tissue.nodes {
                    assert!(n.sim_pos.is_finite());
                    assert!(n.sim_vel.is_finite());
                    assert!(n.sim_vel.length() < 20.0);
                }
            }
        }
    }

    #[test]
    fn wake_from_culled_resyncs_cleanly_and_reuses_pool() {
        let actor = shared_alet_arc();
        let mut world = CosmeticCrowdWorld::new(CosmeticLodConfig::default());
        let p_far = ActorNetPose::remote(10, [60.0, 0.0, 0.0], true, 0.0);
        let p_other = ActorNetPose::remote(11, [60.0, 0.0, 0.0], true, 0.0);
        world.spawn_actor_shared(10, Arc::clone(&actor), ForgeDocument::default(), p_far);
        world.spawn_actor_shared(11, actor, ForgeDocument::default(), p_other);
        world.update_camera_and_poses([0.0, 0.0, 0.0], &[p_far, p_other]);
        assert_eq!(world.get_actor(10).unwrap().tier, CosmeticLodTier::Culled);
        assert_eq!(world.active_engine_count(), 0);

        // Actor 10 wakes -> materializes 1 engine
        let p10_near = ActorNetPose::remote(10, [6.0, 0.0, 0.0], true, 0.0);
        world.update_camera_and_poses([0.0, 0.0, 0.0], &[p10_near, p_other]);
        assert_eq!(world.get_actor(10).unwrap().tier, CosmeticLodTier::Near);
        assert_eq!(world.active_engine_count(), 1);
        let t1 = world.step(1.0 / 60.0);
        assert_eq!(t1.wake_resync_count, 1);
        assert_eq!(t1.total_nan_count, 0);

        // Actor 10 leaves & Actor 11 enters -> engine recycles from pool (zero reallocation!)
        let p10_far = ActorNetPose::remote(10, [60.0, 0.0, 0.0], true, 0.0);
        let p11_near = ActorNetPose::remote(11, [6.0, 0.0, 0.0], true, 0.0);
        world.update_camera_and_poses([0.0, 0.0, 0.0], &[p10_far, p11_near]);
        let t2 = world.step(1.0 / 60.0);
        assert_eq!(t2.active_engines, 1);
        assert_eq!(t2.pool_reuse_count, 1);
        assert_eq!(t2.wake_resync_count, 2);
        assert_eq!(t2.total_nan_count, 0);
    }

    #[test]
    fn adaptive_budget_governor_throttles_and_recovers_preserving_hero() {
        let actor = shared_alet_arc();
        let cfg = CosmeticLodConfig {
            max_near: 6,
            max_mid: 4,
            min_near_cap: 2,
            frame_budget_ms: 4.0,
            budget_cooldown_frames: 2,
            budget_overload_frames: 1,
            ema_alpha: 1.0,
            ..Default::default()
        };
        let mut world = CosmeticCrowdWorld::new(cfg);

        let mut poses = vec![ActorNetPose::hero(0, [0.0, 0.0, 0.0])];
        world.spawn_actor_shared(0, Arc::clone(&actor), ForgeDocument::default(), poses[0]);
        for i in 1..=10u64 {
            let p = ActorNetPose::remote(i, [3.0 + i as f64 * 0.5, 0.0, 0.0], true, 0.0);
            world.spawn_actor_shared(i, Arc::clone(&actor), ForgeDocument::default(), p);
            poses.push(p);
        }
        world.update_camera_and_poses([0.0, 0.0, 0.0], &poses);

        let mut last = CosmeticCrowdTelemetry::default();
        for _ in 0..5 {
            last = world.step_with_budget_sample(1.0 / 60.0, 8.0);
            assert_eq!(last.hero_count, 1, "Hero must NEVER be throttled");
        }
        assert!(last.budget_throttled_count >= 4);
        assert_eq!(last.effective_max_near, 2);

        for _ in 0..16 {
            last = world.step_with_budget_sample(1.0 / 60.0, 1.5);
        }
        assert_eq!(last.effective_max_near, 6);
        assert_eq!(last.effective_max_mid, 4);
        assert_eq!(last.hero_count, 1);
    }

    #[test]
    fn mmo_120_actor_lazy_pool_bounds_active_engines_to_cap() {
        let actor = shared_alet_arc();
        let cfg = CosmeticLodConfig {
            frame_budget_ms: 1000.0,
            ..Default::default()
        };
        let mut world = CosmeticCrowdWorld::new(cfg);
        let mut doc = ForgeDocument::default();
        doc.timeline.clip = MotionClipId::JumpLand;

        let mut poses = Vec::with_capacity(120);
        let hero = ActorNetPose::hero(0, [0.0, 0.0, 0.0]);
        world.spawn_actor_shared(0, Arc::clone(&actor), doc.clone(), hero);
        poses.push(hero);

        for i in 1..=10u64 {
            let p = ActorNetPose::remote(i, [4.0 + i as f64, 0.0, 0.0], true, 0.5);
            world.spawn_actor_shared(i, Arc::clone(&actor), doc.clone(), p);
            poses.push(p);
        }
        for i in 11..=20u64 {
            let p = ActorNetPose::remote(i, [10.0 + i as f64, 0.0, 0.0], true, 0.0);
            world.spawn_actor_shared(i, Arc::clone(&actor), doc.clone(), p);
            poses.push(p);
        }
        for i in 21..120u64 {
            let p = ActorNetPose::remote(i, [50.0 + i as f64, 0.0, 0.0], true, 0.0);
            world.spawn_actor_shared(i, Arc::clone(&actor), doc.clone(), p);
            poses.push(p);
        }

        world.update_camera_and_poses([0.0, 0.0, 0.0], &poses);
        for _ in 0..10 {
            let t = world.step_with_budget_sample(1.0 / 60.0, 2.0);
            assert_eq!(t.total_actors, 120);
            assert_eq!(t.hero_count, 1);
            assert_eq!(t.near_count, 10);
            assert_eq!(t.mid_count, 10);
            assert_eq!(t.culled_count, 99);
            assert_eq!(
                t.active_engines, 21,
                "120 MMO actors must materialize ONLY 21 active engines!"
            );
            assert_eq!(t.total_nan_count, 0);
        }
    }
}

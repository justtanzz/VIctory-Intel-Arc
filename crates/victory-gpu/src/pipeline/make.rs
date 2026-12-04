//! Host pipelines are made by workers, not by the title thread that first
//! records a draw with them. Translating a shader and the host driver's
//! compile take from milliseconds to seconds each (structurisation of the
//! biggest compute programs ~0.4 s, some driver compiles 3.4 s), and
//! the title's first world frame wants over 1,200 new pipelines: made
//! on its recording threads, that frame took more than 30 s and the
//! title's GPU watchdog ended the run (decision 0007, "Pipelines made off
//! the title's threads").
//!
//! A first use queues the pipeline and waits for it within a budget per
//! frame, so the cheap ones (menus, one-off passes such as a colour-grading
//! bake) are there at once as before; past the budget a draw or dispatch
//! whose pipeline is not ready is dropped, as an untranslated one is.
//!
//! The default budget is half a second per title frame. A pass the title
//! runs only once and whose pipeline takes longer is lost.

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Shader;
use super::host::{GraphicsState, HostPipeline};

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Box<GraphicsState>>,
    pub(crate) origin: Option<Box<super::Origin>>,
    pub(crate) trace: OnceLock<Option<Arc<super::precompiled::PsoTrace>>>,
    queue_state: AtomicU8,
    made: OnceLock<Option<HostPipeline>>,
    /// A thread is making it ([`Pending::make_with`]); others wait for `made`
    /// or `failed` instead of making it too.
    building: AtomicBool,
    /// Set if its maker failed without populating `made`.
    failed: AtomicBool,
    /// What identifies it across runs (shader containers and state), and
    /// whether a draw or dispatch has requested it yet.
    pub(crate) key: String,
    used: AtomicBool,
    /// When a worker began it ([`slow`]).
    begun: OnceLock<Instant>,
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

/// What identifies a title pipeline across runs (and the pre-build).
pub(crate) fn key(shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) -> String {
    let mut key = blake3::Hasher::new();
    for s in shaders {
        key.update(s.stage.as_bytes());
        key.update(s.hash.as_bytes());
    }
    key.update(graphics.map(|g| g.describe()).unwrap_or_default().as_bytes());
    key.finalize().to_hex()[..32].to_owned()
}

/// Non-blocking result of [`try_igc_lock`] for background Stage-2 blob
/// harvesting so it never stalls urgent pipeline loads/compiles.
pub(crate) enum IgcTryGuard {
    NotNeeded,
    Acquired(#[allow(dead_code)] IgcHeld),
    Busy,
}

pub(crate) struct IgcHeld(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

impl Drop for IgcHeld {
    fn drop(&mut self) {
        HOLDS_IGC.with(|c| c.set(false));
    }
}

thread_local! {
    static HOLDS_IGC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

static IGC_LOCK: Mutex<()> = Mutex::new(());
static BLOB_LOAD_LOCK: Mutex<()> = Mutex::new(());
static SKIPPED_TILED_SHADOWS: AtomicU64 = AtomicU64::new(0);
static SKIPPED_RT_NO_BVH: AtomicU64 = AtomicU64::new(0);

fn named_compute(shaders: &[Arc<Shader>], needle: &[u8]) -> bool {
    shaders
        .iter()
        .any(|s| s.stage == "compute" && s.container.windows(needle.len()).any(|w| w == needle))
}

fn env_flag_override(name: &str) -> Option<bool> {
    std::env::var(name).ok().map(|v| {
        !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false"
        )
    })
}

fn eval_bool_policy(override_val: Option<bool>, default_val: bool) -> bool {
    override_val.unwrap_or(default_val)
}

fn igc_lock_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let is_intel = crate::host::host().is_some_and(|h| h.is_intel());
        eval_bool_policy(env_flag_override("VICTORY_IGC_LOCK"), is_intel)
    })
}

/// Guard holding `IGC_LOCK` with priority inheritance so a `BELOW_NORMAL`
/// worker holding the single global IGC mutex is not CPU-starved for 4x longer
/// while blocking urgent UI/menu pipelines.
pub(crate) struct IgcGuard {
    _guard: std::sync::MutexGuard<'static, ()>,
    prev_priority: Option<i32>,
}

impl Drop for IgcGuard {
    fn drop(&mut self) {
        HOLDS_IGC.with(|c| c.set(false));
        if let Some(prev) = self.prev_priority {
            // SAFETY: restores the priority of our own thread.
            unsafe {
                use windows::Win32::System::Threading::*;
                let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY(prev));
            }
        }
    }
}

/// Serializes in-process D3D12 cold PSO compilation on Intel GPUs so concurrent
/// worker threads do not contend or crash inside `igc-default64.dll`.
/// Re-entrant on the same thread (e.g. `try_pso_for_d32` -> `pipeline_cached`).
pub(crate) fn igc_lock() -> Option<IgcGuard> {
    if !igc_lock_enabled() || HOLDS_IGC.with(|c| c.get()) {
        return None;
    }
    let guard = IGC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    HOLDS_IGC.with(|c| c.set(true));
    let prev_priority = {
        // SAFETY: queries and elevates only our own thread while holding `IGC_LOCK`.
        unsafe {
            use windows::Win32::System::Threading::*;
            let cur = GetCurrentThread();
            let prev = GetThreadPriority(cur);
            if (THREAD_PRIORITY_IDLE.0..THREAD_PRIORITY_NORMAL.0).contains(&prev)
                && SetThreadPriority(cur, THREAD_PRIORITY_NORMAL).is_ok()
            {
                Some(prev)
            } else {
                None
            }
        }
    };
    Some(IgcGuard {
        _guard: guard,
        prev_priority,
    })
}

/// Lightweight lock for fast `CachedPSO` blob loads (~0.3 ms each) so Intel UMD
/// never runs concurrent loads while staying decoupled from slow cold IGC compiles.
pub(crate) fn blob_load_lock() -> Option<std::sync::MutexGuard<'static, ()>> {
    if !igc_lock_enabled() {
        return None;
    }
    Some(BLOB_LOAD_LOCK.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Non-blocking variant of [`igc_lock`] for low-priority Stage-2 blob
/// harvesting (`VICTORY_INTEL_BLOB_STAGE2=async`): returns [`IgcTryGuard::Busy`]
/// immediately whenever a pipeline worker holds the IGC lock.
pub(crate) fn try_igc_lock() -> IgcTryGuard {
    if !igc_lock_enabled() || HOLDS_IGC.with(|c| c.get()) {
        return IgcTryGuard::NotNeeded;
    }
    match IGC_LOCK.try_lock() {
        Ok(guard) => {
            HOLDS_IGC.with(|c| c.set(true));
            IgcTryGuard::Acquired(IgcHeld(guard))
        }
        Err(std::sync::TryLockError::Poisoned(e)) => {
            HOLDS_IGC.with(|c| c.set(true));
            IgcTryGuard::Acquired(IgcHeld(e.into_inner()))
        }
        Err(std::sync::TryLockError::WouldBlock) => IgcTryGuard::Busy,
    }
}

fn skip_tiled_shadows_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        // Skipping tiled shadows left blocky light squares and black characters.
        let on = eval_bool_policy(env_flag_override("VICTORY_SKIP_TILED_SHADOWS"), false);
        if on {
            tracing::info!(
                "heavy CS_ShadowRenderTiled (>24 KB compute) skipped (VICTORY_SKIP_TILED_SHADOWS=1)"
            );
        }
        on
    })
}

/// Separate policy for skipping RT shaders when BVH building is inactive
/// (`VICTORY_SKIP_RT_WITHOUT_BVH`, default ON on Intel unless `VICTORY_BVH_BUILDER=1`).
/// Also honors `_ref_cgbj`-compatible opt-ins (`VICTORY_RT_RESOLVE=1`,
/// `VICTORY_ACTIVATE_RAYS=1`, `VICTORY_RT_SHADERS=1`).
fn skip_rt_without_bvh_policy() -> (bool, bool, bool) {
    static POLICY: OnceLock<(bool, bool, bool)> = OnceLock::new();
    *POLICY.get_or_init(|| {
        let bvh_builder = env_flag_override("VICTORY_BVH_BUILDER").unwrap_or(false);
        let is_intel = crate::host::host().is_some_and(|h| h.is_intel());
        let base_skip = if bvh_builder {
            env_flag_override("VICTORY_SKIP_RT_WITHOUT_BVH").unwrap_or(false)
        } else {
            eval_bool_policy(env_flag_override("VICTORY_SKIP_RT_WITHOUT_BVH"), is_intel)
        };
        let skip_resolve = base_skip && !env_flag_override("VICTORY_RT_RESOLVE").unwrap_or(false);
        let skip_activate = base_skip && !env_flag_override("VICTORY_ACTIVATE_RAYS").unwrap_or(false);
        let skip_other_rt =
            skip_resolve && !env_flag_override("VICTORY_RT_SHADERS").unwrap_or(false);
        if skip_resolve || skip_activate || skip_other_rt {
            tracing::info!(
                is_intel,
                skip_resolve,
                skip_activate,
                skip_other_rt,
                "RT compute shaders without BVH skipped (VICTORY_SKIP_RT_WITHOUT_BVH=1)"
            );
        }
        (skip_resolve, skip_activate, skip_other_rt)
    })
}

fn match_left_out(
    shaders: &[Arc<Shader>],
    skip_tiled: bool,
    (skip_resolve, skip_activate, skip_other_rt): (bool, bool, bool),
) -> Option<(&'static str, bool)> {
    if skip_tiled
        && shaders.iter().any(|s| {
            s.stage == "compute"
                && s.container.len() > 24_000
                && s.container
                    .windows(20)
                    .any(|w| w == b"CS_ShadowRenderTiled")
        })
    {
        return Some(("heavy CS_ShadowRenderTiled skipped on Intel IGC", true));
    }
    if skip_resolve && named_compute(shaders, b"CS_RaytracingResolve") {
        return Some(("shades ray-tracing hits without BVH, left out", false));
    }
    if skip_activate && named_compute(shaders, b"CS_ScreenProbes_ActivateRays") {
        return Some(("ray activation shader without BVH, left out", false));
    }
    if skip_other_rt
        && (named_compute(shaders, b"CS_IrradianceCache_")
            || named_compute(shaders, b"CS_ScreenProbe_RayMiss")
            || named_compute(shaders, b"CS_Primary_ShadeVerify")
            || named_compute(shaders, b"CS_Raytrace")
            || named_compute(shaders, b"CS_RayMiss")
            || named_compute(shaders, b"CS_RayPrePass")
            || named_compute(shaders, b"CS_CollisionRaytraced")
            || named_compute(shaders, b"CS_Primary_GatherVBuffer")
            || named_compute(shaders, b"CS_GatherAlphaVBuffer")
            || named_compute(shaders, b"CS_ScreenProbes_TraceRays")
            || named_compute(shaders, b"CS_DeferredGather")
            || named_compute(shaders, b"CS_PPR_Raytrace"))
    {
        return Some(("BVH/irradiance ray shader without BVH, left out", false));
    }
    None
}

/// Reason to skip compiling `shaders` under the active Intel IGC / no-BVH policy.
pub(crate) fn left_out_reason(shaders: &[Arc<Shader>]) -> Option<&'static str> {
    match_left_out(shaders, skip_tiled_shadows_enabled(), skip_rt_without_bvh_policy()).map(|(reason, _)| reason)
}

impl Pending {
    /// Whether it is a compute pipeline.
    fn computes(&self) -> bool {
        matches!(self.shaders.as_slice(), [only] if only.stage == "compute")
    }

    #[cfg(test)]
    pub(crate) fn new(shaders: Vec<Arc<Shader>>, graphics: Option<Box<GraphicsState>>) -> Pending {
        Self::new_traced(shaders, graphics, None, None)
    }

    pub(crate) fn new_traced(
        shaders: Vec<Arc<Shader>>,
        graphics: Option<Box<GraphicsState>>,
        origin: Option<Box<super::Origin>>,
        eager_trace: Option<Arc<super::precompiled::PsoTrace>>,
    ) -> Pending {
        let trace = OnceLock::new();
        if eager_trace.is_some() {
            let _ = trace.set(eager_trace);
        }
        Pending {
            key: key(&shaders, graphics.as_deref()),
            shaders,
            graphics,
            origin,
            trace,
            queue_state: AtomicU8::new(NOT_QUEUED),
            made: OnceLock::new(),
            building: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            used: AtomicBool::new(false),
            begun: OnceLock::new(),
        }
    }

    pub(crate) fn trace_entry(&self) -> Option<&Arc<super::precompiled::PsoTrace>> {
        if !super::precompiled::trace_enabled() {
            return None;
        }
        self.trace
            .get_or_init(|| {
                self.origin.as_ref().and_then(|o| {
                    super::precompiled::trace_register(
                        o.slot,
                        &self.key,
                        &o.detail,
                        &o.state_note,
                        o.sample_fallback,
                        o.console_topo,
                    )
                })
            })
            .as_ref()
    }

    fn make(&self) {
        let _ = self.begun.set(Instant::now());
        self.make_with(|| {
            if crate::descriptor::host::device_removed().is_some() {
                if let Some(t) = self.trace_entry() {
                    t.note_build(super::precompiled::BUILD_DEVICE_REMOVED, None);
                }
                return None;
            }
            if super::library::bad(&self.key) {
                tracing::warn!(
                    key = %self.key,
                    shaders = ?self.shaders,
                    "pipeline listed in warm-bad.txt skipped at runtime"
                );
                if let Some(t) = self.trace_entry() {
                    t.note_build(super::precompiled::BUILD_WARM_BAD, None);
                }
                return None;
            }
            if let Some((reason, is_tiled)) = match_left_out(
                &self.shaders,
                skip_tiled_shadows_enabled(),
                skip_rt_without_bvh_policy(),
            ) {
                let count = if is_tiled {
                    SKIPPED_TILED_SHADOWS.fetch_add(1, Ordering::Relaxed) + 1
                } else {
                    SKIPPED_RT_NO_BVH.fetch_add(1, Ordering::Relaxed) + 1
                };
                if count <= 4 {
                    tracing::info!(
                        shaders = ?self.shaders,
                        reason,
                        skipped = count,
                        "pipeline skipped by Intel IGC / no-BVH guard"
                    );
                }
                if let Some(t) = self.trace_entry() {
                    t.note_build(super::precompiled::BUILD_LEFT_OUT, None);
                }
                return None;
            }
            // Translate shaders in parallel; `pipeline_cached` acquires `igc_lock`
            // only on cold compiles so cached blob loads never starve behind IGC.
            for s in &self.shaders {
                let _ = s.translated();
            }
            let mut outcome = super::host::BuildOutcome::default();
            let built = HostPipeline::new_traced(&self.shaders, self.graphics.as_deref(), &mut outcome);
            if let Some(t) = self.trace_entry() {
                t.note_build(outcome.status, outcome.hr);
            }
            built
        });
    }

    /// Makes it with `build` unless made, or waits for the thread making it
    /// until `made` is populated or `failed` is set. Catching panics ensures a
    /// panic on one shader/pipeline never leaves waiting threads hung.
    fn make_with(&self, build: impl FnOnce() -> Option<HostPipeline>) {
        if self.made.get().is_none() {
            if self.building.swap(true, Ordering::AcqRel) {
                let (lock, done) = &DONE;
                while self.made.get().is_none() && !self.failed.load(Ordering::Acquire) {
                    let held = lock.lock().unwrap_or_else(|e| e.into_inner());
                    if self.made.get().is_some() || self.failed.load(Ordering::Acquire) {
                        break;
                    }
                    let _ = done.wait_timeout(held, Duration::from_millis(50));
                }
                return;
            }
            let made = match catch_unwind(AssertUnwindSafe(build)) {
                Ok(pipeline) => pipeline,
                Err(_) => {
                    tracing::warn!(key = %self.key, shaders = ?self.shaders, "host pipeline build panicked");
                    if let Some(t) = self.trace_entry() {
                        t.note_build(super::precompiled::BUILD_PANIC, None);
                    }
                    None
                }
            };
            let _ = self.made.set(made);
        }
        let (lock, done) = &DONE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) fn missing(p: &Pending) -> Option<(&'static str, String)> {
    let made = p.made.get();
    if matches!(made, Some(Some(_))) {
        return None;
    }
    let failed: Vec<_> = p.shaders.iter()
        .filter(|s| matches!(s.translated.get(), Some(None)))
        .map(|s| format!("{} {}", s.stage, s.hash))
        .collect();
    if !failed.is_empty() {
        Some(("translation_failed", failed.join(" + ")))
    } else if matches!(made, Some(None)) || p.failed.load(Ordering::Acquire) {
        Some(("driver_refused", format!("{:?}", p.shaders)))
    } else {
        Some(("pending", "being made".to_owned()))
    }
}

/// Signalled whenever a worker has made a pipeline.
static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// Waiting allowed per title frame, over all threads, and whether it was
/// explicitly configured (`VICTORY_PIPELINE_WAIT_MS`).
fn parse_wait_budget(raw: Option<&str>) -> (Duration, bool) {
    match raw.and_then(|value| value.trim().parse::<u64>().ok()) {
        Some(millis) => (Duration::from_millis(millis), true),
        None => (Duration::from_millis(500), false),
    }
}

fn wait_budget_config() -> (Duration, bool) {
    static BUDGET: OnceLock<(Duration, bool)> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let cfg = parse_wait_budget(std::env::var("VICTORY_PIPELINE_WAIT_MS").ok().as_deref());
        tracing::info!(millis = cfg.0.as_millis() as u64, explicit = cfg.1, "host pipeline wait budget per frame");
        cfg
    })
}

fn wait_budget() -> Duration {
    wait_budget_config().0
}

/// Whether the host's driver has been at `p` for longer than most take
/// (one of the title's takes 85 s): no frame waits for it.
fn slow(p: &Pending) -> bool {
    // A pass a title runs once (it unpacks a model, say) is lost if its
    // pipeline is not there; a draw comes again in the next frame.
    let most = if p.computes() { 10 } else { 3 };
    p.begun.get().is_some_and(|at| at.elapsed() > Duration::from_secs(most))
}

/// What a frame may wait while a world loads: pipelines are asked for by
/// the hundred then, and a pass the title runs once is lost if its
/// pipeline is not there. All such waits of a run together are bounded;
/// the title's GPU watchdog bounds one frame's (30 s).
const LOADING_FRAME: Duration = Duration::from_secs(4);
/// The same for compute pipelines, waited for apart: the passes that unpack
/// a world's models are dispatched once, and in a run whose pipelines were
/// all still to be loaded 130 of them were dropped, and with them walls,
/// floor, ceiling and faces (they never came back).
const LOADING_FRAME_COMPUTE: Duration = Duration::from_secs(12);

/// `VICTORY_PIPELINE_GATE_S`: the bound on all of them (0: none of them).
fn loading_left(spent: Duration) -> Duration {
    static TOTAL: OnceLock<Duration> = OnceLock::new();
    let total = *TOTAL.get_or_init(|| {
        let seconds = std::env::var("VICTORY_PIPELINE_GATE_S")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(120);
        Duration::from_secs(seconds)
    });
    total.saturating_sub(spent)
}

/// Pipelines queued and not made yet.
static WAITING: AtomicU64 = AtomicU64::new(0);
/// Timestamp (`crate::host::now_ms`) of the most recent driver PSO compilation.
static LAST_COMPILED_MS: AtomicU64 = AtomicU64::new(0);

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

/// Records that a host PSO was freshly compiled by the driver (used by the
/// world-entry single-submit guard to detect shader warm bursts).
pub(crate) fn note_pso_compiled() {
    LAST_COMPILED_MS.store(crate::host::now_ms(), Ordering::Relaxed);
}

/// True when workers are actively compiling PSOs or compiled one within `cooldown_ms`.
pub(crate) fn warming_recently(cooldown_ms: u64) -> bool {
    if WAITING.load(Ordering::Relaxed) > 0 {
        return true;
    }
    let last = LAST_COMPILED_MS.load(Ordering::Relaxed);
    last != 0 && crate::host::now_ms().saturating_sub(last) <= cooldown_ms
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    if p.failed.load(Ordering::Relaxed) {
        return None;
    }
    // A still-pending pipeline was requested by the title too. Prewarm it
    // on the next launch, even if this run never got to use it.
    if !p.used.load(Ordering::Relaxed) && !p.used.swap(true, Ordering::Relaxed) {
        super::library::note_used(&p.key);
    }
    if p.made.get().is_none() {
        start(p, REQUESTED);
        wait(p, crate::frame::current());
    }
    p.made.get()?.as_ref()
}

/// Makes `p` on this thread if it is not made yet (waiting for a worker
/// that is making it); whether it has a host pipeline.
pub(crate) fn now(p: &Arc<Pending>) -> bool {
    if p.failed.load(Ordering::Relaxed) {
        return false;
    }
    p.make();
    p.made.get().is_some_and(|made| made.is_some())
}

/// At the title's creation of a pipeline: starts it at once if an earlier
/// run drew with it (during loading, so the world's first frames find it).
pub(crate) fn early(p: &Arc<Pending>) {
    if !p.shaders.is_empty() && super::library::wanted_early(&p.key) {
        super::library::EARLY.fetch_add(1, Ordering::Relaxed);
        start(p, EARLY);
    }
}

/// Whether the frame's budget is one for all threads together: a thread
/// that waits takes what is left of it and gives back what it did not
/// use. Counted only when a wait had ended, the budget was one per thread:
/// each of the title's five recording threads began its first wait of a
/// frame with nothing counted yet and waited the whole half second, 2.5 s
/// of waiting in every frame in which pipelines were being made (runs
/// 34-49: "2504 ms waiting for pipelines" in each such frame).
/// On by default; `VICTORY_PIPELINE_WAIT_SHARED=0` counts as before.
fn shared_budget() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_WAIT_SHARED").is_none_or(|v| v != "0"))
}

fn effective_wait_budget(base: Duration, explicit: bool, compute: bool, loading: Duration) -> Duration {
    if explicit {
        base
    } else {
        base.max((if compute { LOADING_FRAME_COMPUTE } else { LOADING_FRAME }).min(loading))
    }
}

/// Waits for `p` while frame `frame` has budget left.
fn wait(p: &Pending, frame: u64) {
    let (base_budget, explicit) = wait_budget_config();
    if base_budget.is_zero() || slow(p) {
        return;
    }
    // What was waited past the budget since the start, in milliseconds; the
    // second of each is the compute pipelines'.
    static LOADINGS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    let compute = p.computes();
    let past_total = &LOADINGS[usize::from(compute)];
    let loading = loading_left(Duration::from_millis(past_total.load(Ordering::Relaxed)));
    let budget = effective_wait_budget(base_budget, explicit, compute, loading);
    // The frame the budget belongs to, and what was waited of it (or is
    // taken by a thread waiting now).
    static SPENTS: [Mutex<(u64, Duration)>; 2] = [const { Mutex::new((u64::MAX, Duration::ZERO)) }; 2];
    let frame_spent = &SPENTS[usize::from(compute)];
    let shared = shared_budget();
    let left = {
        let mut spent = frame_spent.lock().unwrap_or_else(|e| e.into_inner());
        if spent.0 != frame {
            *spent = (frame, Duration::ZERO);
        }
        let left = budget.saturating_sub(spent.1);
        if shared {
            spent.1 += left;
        }
        left
    };
    if left.is_zero() {
        return;
    }
    let started = Instant::now();
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while p.made.get().is_none() && !p.failed.load(Ordering::Relaxed) && !slow(p) {
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        // Woken now and then to see whether it has become a slow one.
        let rest = rest.min(Duration::from_millis(250));
        held = done.wait_timeout(held, rest).unwrap_or_else(|e| e.into_inner()).0;
    }
    drop(held);
    let wait_us = started.elapsed().as_micros() as u64;
    crate::profiler::add(crate::profiler::Metric::PsoWaitUs, wait_us);
    let waited = started.elapsed().min(left);
    let past = waited.saturating_sub(wait_budget());
    past_total.fetch_add(past.as_millis() as u64, Ordering::Relaxed);
    {
        let mut spent = frame_spent.lock().unwrap_or_else(|e| e.into_inner());
        // A frame that began meanwhile has its own budget.
        if spent.0 == frame {
            if shared {
                spent.1 = spent.1.saturating_sub(left - waited);
            } else {
                spent.1 += waited;
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::PipelineWaitUs, wait_us);
}

const NOT_QUEUED: u8 = 0;
const EARLY: u8 = 1;
const REQUESTED: u8 = 2;
const MAKING: u8 = 3;

const EARLY_HEAVY_COMPUTE_BYTES: usize = 8_192;

fn is_heavy_early(p: &Pending) -> bool {
    p.computes() && p.shaders.iter().any(|s| s.container.len() >= EARLY_HEAVY_COMPUTE_BYTES)
}

struct Queue {
    early_fast: VecDeque<Arc<Pending>>,
    early_heavy: VecDeque<Arc<Pending>>,
    requested: VecDeque<Arc<Pending>>,
    heavy_active: usize,
}

impl Queue {
    const fn new() -> Self {
        Self {
            early_fast: VecDeque::new(),
            early_heavy: VecDeque::new(),
            requested: VecDeque::new(),
            heavy_active: 0,
        }
    }

    /// Queues an unrequested pipeline or promotes one queued at creation.
    /// Returns whether it is new to the queue, or `None` if nothing changed.
    fn push(&mut self, p: &Arc<Pending>, priority: u8) -> Option<bool> {
        let prev = p.queue_state.load(Ordering::Relaxed);
        if prev >= priority {
            return None;
        }
        p.queue_state.store(priority, Ordering::Relaxed);
        if priority == REQUESTED {
            self.requested.push_back(p.clone());
        } else if is_heavy_early(p) {
            self.early_heavy.push_back(p.clone());
        } else {
            self.early_fast.push_back(p.clone());
        }
        Some(prev == NOT_QUEUED)
    }

    fn pop(&mut self) -> Option<(Arc<Pending>, bool)> {
        let pop_early = |q: &mut VecDeque<Arc<Pending>>| {
            std::iter::from_fn(|| q.pop_front())
                .find(|p| p.queue_state.load(Ordering::Relaxed) == EARLY)
        };
        let (p, heavy) = if let Some(p) = self.requested.pop_front() {
            (p, false)
        } else if let Some(p) = pop_early(&mut self.early_fast) {
            (p, false)
        } else if self.heavy_active == 0
            && let Some(p) = pop_early(&mut self.early_heavy)
        {
            self.heavy_active += 1;
            (p, true)
        } else {
            return None;
        };
        p.queue_state.store(MAKING, Ordering::Relaxed);
        Some((p, heavy))
    }

    fn finish_heavy(&mut self) {
        self.heavy_active = self.heavy_active.saturating_sub(1);
    }
}

struct HeavySlot;

impl Drop for HeavySlot {
    fn drop(&mut self) {
        let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        queue.finish_heavy();
        AVAILABLE.notify_one();
    }
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());
static AVAILABLE: Condvar = Condvar::new();

/// Start or promote work for a draw without waiting behind the entire early
/// list. Queue changes and worker claims happen under the same lock.
fn start(p: &Arc<Pending>, priority: u8) {
    if p.queue_state.load(Ordering::Relaxed) >= priority {
        return;
    }
    if let Some(t) = p.trace_entry() {
        t.note_queued();
    }
    if !workers() {
        if p.queue_state.swap(MAKING, Ordering::Relaxed) == NOT_QUEUED {
            p.make();
        }
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(new) = queue.push(p, priority) {
        if new {
            PEAK.fetch_max(WAITING.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
        }
        AVAILABLE.notify_one();
    }
}

fn next() -> (Arc<Pending>, Option<HeavySlot>) {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if let Some((p, heavy)) = queue.pop() {
            drop(queue);
            return (p, heavy.then(|| HeavySlot));
        }
        queue = AVAILABLE.wait(queue).unwrap_or_else(|e| e.into_inner());
    }
}

/// Starts the workers (half the logical processors, 2 to 8) on first use.
fn workers() -> bool {
    static RUNNING: OnceLock<bool> = OnceLock::new();
    *RUNNING.get_or_init(|| {
        let mut running = false;
        let workers = std::thread::available_parallelism().map_or(2, |n| (n.get() / 2).clamp(2, 8));
        for i in 0..workers {
            let spawned = std::thread::Builder::new()
                .name(format!("victory-pipelines-{i}"))
                .spawn(|| {
                    // Below the title's own threads (loading, recording).
                    // SAFETY: a plain call on our own thread.
                    unsafe {
                        use windows::Win32::System::Threading::*;
                        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                    }
                    loop {
                        let started = Instant::now();
                        let (job, _heavy_slot) = next();
                        job.make();
                        drop(_heavy_slot);
                        crate::profiler::add(
                            crate::profiler::Metric::PsoBuildUs,
                            started.elapsed().as_micros() as u64,
                        );
                        if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
                            drained();
                        } else {
                            super::library::save(false);
                        }
                    }
                });
            if let Err(e) = spawned {
                tracing::warn!(error = %e, "no pipeline worker");
            } else {
                running = true;
            }
        }
        running
    })
}

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: logged after a batch of 10 or more, and
/// the cache saved (at most every 20 s).
fn drained() {
    use super::library::{EARLY, LOADED, MADE};
    if PEAK.swap(0, Ordering::Relaxed) >= 10 {
        let [hits, misses, s1, s2, rej, bytes] = super::blob_cache::stats();
        tracing::info!(
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            started_early = EARLY.load(Ordering::Relaxed),
            skipped_tiled_shadows = SKIPPED_TILED_SHADOWS.load(Ordering::Relaxed),
            skipped_rt_no_bvh = SKIPPED_RT_NO_BVH.load(Ordering::Relaxed),
            intel_blob_hits = hits,
            intel_blob_misses = misses,
            intel_blob_s1 = s1,
            intel_blob_s2 = s2,
            intel_blob_rejected = rej,
            intel_blob_mb = bytes >> 20,
            "host pipelines all made"
        );
    }
    super::library::save(false);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A first use queues the pipeline and, within the budget, gets the
    /// worker's answer (here: no host pipeline for no shaders).
    #[test]
    fn first_use_is_made_by_a_worker() {
        let p = Arc::new(Pending::new(Vec::new(), None));
        assert!(ready(&p).is_none());
        assert_ne!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        let started = Instant::now();
        while p.made.get().is_none() && started.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        assert!(matches!(p.made.get(), Some(None)));
    }

    #[test]
    fn pending_pipeline_is_recorded_for_the_next_launch() {
        let mut p = Pending::new(Vec::new(), None);
        p.key = "pending-pipeline-test".to_owned();
        // Simulate a worker that has taken the job but cannot finish it yet.
        p.queue_state.store(MAKING, Ordering::Relaxed);
        let p = Arc::new(p);

        assert!(!super::super::library::wanted_early(&p.key));
        assert!(ready(&p).is_none());
        assert!(p.made.get().is_none());
        assert!(super::super::library::wanted_early(&p.key));
    }

    #[test]
    fn draws_promote_early_pipelines_without_claiming_them_twice() {
        let earlier = Arc::new(Pending::new(Vec::new(), None));
        let promoted = Arc::new(Pending::new(Vec::new(), None));
        let requested = Arc::new(Pending::new(Vec::new(), None));
        let mut queue = Queue::new();

        assert_eq!(queue.push(&earlier, EARLY), Some(true));
        assert_eq!(queue.push(&promoted, EARLY), Some(true));
        assert_eq!(queue.push(&requested, REQUESTED), Some(true));
        assert_eq!(queue.push(&promoted, REQUESTED), Some(false));
        assert_eq!(queue.push(&promoted, REQUESTED), None);

        assert!(Arc::ptr_eq(&queue.pop().unwrap().0, &requested));
        assert!(Arc::ptr_eq(&queue.pop().unwrap().0, &promoted));
        assert_eq!(queue.push(&promoted, REQUESTED), None);
        assert!(Arc::ptr_eq(&queue.pop().unwrap().0, &earlier));
        assert!(queue.pop().is_none());
    }

    #[test]
    fn early_heavy_compute_yields_to_early_fast_pipelines_and_caps_at_one() {
        let heavy_a = Arc::new(Pending::new(
            vec![Arc::new(Shader::new("compute", &vec![0u8; EARLY_HEAVY_COMPUTE_BYTES]))],
            None,
        ));
        let heavy_b = Arc::new(Pending::new(
            vec![Arc::new(Shader::new("compute", &vec![1u8; EARLY_HEAVY_COMPUTE_BYTES]))],
            None,
        ));
        let fast_gfx = Arc::new(Pending::new(
            vec![Arc::new(Shader::new("vertex", &[0u8; 512]))],
            None,
        ));
        let mut queue = Queue::new();
        assert_eq!(queue.push(&heavy_a, EARLY), Some(true));
        assert_eq!(queue.push(&heavy_b, EARLY), Some(true));
        assert_eq!(queue.push(&fast_gfx, EARLY), Some(true));
        assert_eq!(queue.pop().map(|(p, h)| (Arc::ptr_eq(&p, &fast_gfx), h)), Some((true, false)));
        assert_eq!(queue.pop().map(|(p, h)| (Arc::ptr_eq(&p, &heavy_a), h)), Some((true, true)));
        assert!(queue.pop().is_none(), "second heavy early compute must wait for the first");
        queue.finish_heavy();
        assert_eq!(queue.pop().map(|(p, h)| (Arc::ptr_eq(&p, &heavy_b), h)), Some((true, true)));
    }

    #[test]
    fn intel_skip_policies_match_tiled_shadows_and_rt_without_bvh() {
        let make_cs = |payload: Vec<u8>| vec![Arc::new(Shader::new("compute", &payload))];
        let mut big_tiled = vec![0u8; 25_000];
        big_tiled[128..148].copy_from_slice(b"CS_ShadowRenderTiled");
        let small_tiled = b"CS_ShadowRenderTiled".to_vec();
        let rt_resolve = b"prefix_CS_RaytracingResolve_suffix".to_vec();
        let rt_activate = b"CS_ScreenProbes_ActivateRays".to_vec();
        let rt_trace = b"CS_RaytraceDirect".to_vec();
        let rt_collision = b"GpuParticleCollision:CS_CollisionRaytraced_2776e795_Wrapped".to_vec();
        let rt_distant_shadow = b"rtdirectionalshadows:CS_RTDistantShadowTrace32_Tiled".to_vec();
        let normal = b"CS_Tonemap".to_vec();

        let big_cs = make_cs(big_tiled);
        let small_cs = make_cs(small_tiled);
        let resolve_cs = make_cs(rt_resolve);
        let activate_cs = make_cs(rt_activate);
        let trace_cs = make_cs(rt_trace);
        let collision_cs = make_cs(rt_collision);
        let distant_shadow_cs = make_cs(rt_distant_shadow);
        let normal_cs = make_cs(normal);

        assert!(match_left_out(&big_cs, true, (true, true, true)).is_some());
        assert!(match_left_out(&big_cs, false, (true, true, true)).is_none());
        assert!(match_left_out(&small_cs, true, (true, true, true)).is_none());
        assert!(match_left_out(&resolve_cs, false, (true, false, false)).is_some());
        assert!(match_left_out(&activate_cs, false, (false, true, false)).is_some());
        assert!(match_left_out(&trace_cs, false, (false, false, true)).is_some());
        assert!(match_left_out(&trace_cs, false, (true, true, false)).is_none());
        assert!(match_left_out(&collision_cs, false, (false, false, true)).is_some());
        assert!(match_left_out(&distant_shadow_cs, true, (true, true, true)).is_none());
        assert!(match_left_out(&normal_cs, true, (true, true, true)).is_none());
    }

    #[test]
    fn igc_try_lock_is_non_blocking_when_mutex_is_held() {
        let held = IGC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert!(matches!(IGC_LOCK.try_lock(), Err(std::sync::TryLockError::WouldBlock)));
        // Cached blob loads use their own lock and must never block behind a cold IGC compile.
        assert!(BLOB_LOAD_LOCK.try_lock().is_ok());
        drop(held);
        assert!(IGC_LOCK.try_lock().is_ok());
    }

    #[test]
    fn igc_lock_is_reentrant_on_same_thread() {
        let _outer = igc_lock();
        assert!(igc_lock().is_none(), "same thread must not deadlock re-entering igc_lock");
        assert!(matches!(try_igc_lock(), IgcTryGuard::NotNeeded));
    }

    #[test]
    fn a_panicking_pipeline_is_refused_and_the_worker_continues() {
        let bad = Arc::new(Pending::new(Vec::new(), None));
        let good = Arc::new(Pending::new(Vec::new(), None));
        let failed = bad.clone();
        let next = good.clone();
        let worker = std::thread::spawn(move || {
            failed.make_with(|| panic!("synthetic pipeline build panic"));
            next.make_with(|| None);
        });

        worker.join().expect("the pipeline worker should survive");
        assert!(matches!(bad.made.get(), Some(None)));
        assert!(matches!(good.made.get(), Some(None)));

        bad.make_with(|| panic!("the refused pipeline should stay complete"));
    }

    #[test]
    fn explicit_wait_budget_is_not_inflated_by_loading_gate() {
        assert_eq!(parse_wait_budget(Some("0")), (Duration::ZERO, true));
        assert_eq!(parse_wait_budget(Some("25")), (Duration::from_millis(25), true));
        assert_eq!(parse_wait_budget(None), (Duration::from_millis(500), false));
        assert_eq!(
            effective_wait_budget(Duration::from_millis(25), true, true, Duration::from_secs(12)),
            Duration::from_millis(25)
        );
        assert_eq!(
            effective_wait_budget(Duration::from_millis(500), false, true, Duration::from_secs(12)),
            Duration::from_secs(12)
        );
    }
}

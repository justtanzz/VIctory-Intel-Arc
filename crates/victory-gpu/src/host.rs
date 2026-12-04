//! The host GPU: one D3D12 device and direct queue (decision 0007), and a
//! window to present on.
//!
//! shortcut: every submission is waited for, so CPU and GPU never overlap
//! (unless `VICTORY_LATE_WAIT=1`, see [`late`]);
//! overlap them with per-submission fences once more than clears run.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock};

use windows::Win32::Foundation::{
    HANDLE, HWND, LPARAM, LRESULT, RECT, WAIT_EVENT, WAIT_FAILED, WAIT_OBJECT_0, WAIT_TIMEOUT, WPARAM,
};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{Interface, PCWSTR, w};

pub(crate) mod aside;
mod card_steps;
mod place;
mod render_pass;
mod send;

/// Resource states without the console's own bits (compression hints from
/// bit 25 up), which the host rejects.
pub(crate) fn pc_state(state: u32) -> u32 {
    state & 0x01ff_ffff
}

/// A console state as a host texture state: PC bits only, and none of the
/// buffer-only ones the console allows on textures (vertex, constant and
/// index buffer, stream out, indirect arguments, as in "generic read").
pub(crate) fn texture_state(state: u32) -> u32 {
    const BUFFER_ONLY: u32 = 0x1 | 0x2 | 0x100 | 0x200;
    pc_state(state) & !BUFFER_ONLY
}

/// Render target views live only until their command is recorded, so a
/// ring of host descriptors is enough.
const RTV_RING: u32 = 1024;

pub(crate) struct Host {
    pub(crate) device: ID3D12Device,
    /// Keeps the Agility SDK `D3D12Core.dll` loaded for the lifetime of `device`.
    _factory: Option<ID3D12DeviceFactory>,
    queue: ID3D12CommandQueue,
    /// Dedicated DMA copy queue (`D3D12_COMMAND_LIST_TYPE_COPY`) shared by
    /// `texture::ahead` first uploads and [`Host::relay_card_back`] readbacks
    /// (`VICTORY_RELAY_COPY_QUEUE` toggles only relay readback routing).
    copy_queue: Option<ID3D12CommandQueue>,
    /// Serializes `ExecuteCommandLists` + `Signal` on `copy_queue` without
    /// being held during list recording or fence waits.
    copy_submit_lock: Mutex<()>,
    fence: ID3D12Fence,
    /// The last value signalled on `fence`, behind the submission lock.
    submitted: Mutex<u64>,
    event: HANDLE,
    rtvs: ID3D12DescriptorHeap,
    rtv_size: u32,
    /// A ring of depth views, used as `rtvs`.
    dsvs: ID3D12DescriptorHeap,
    dsv_size: u32,
    next_dsv: AtomicU32,
    /// With `VICTORY_D3D12_DEBUG` set (diagnostics builds): the debug
    /// layer's messages.
    messages: Option<ID3D12InfoQueue>,
    next_rtv: AtomicU32,
    presenter: Mutex<Option<Presenter>>,
    /// The adapter the device is on, for its memory budget
    /// ([`Host::video_memory`]); `None` if the system does not name it.
    adapter: Option<IDXGIAdapter3>,
    /// Dynamically loaded Intel `igdext64.dll` extension context for
    /// CPU-Visible VRAM (ReBAR), Get Cached Blob, Breadcrumbs, and Command Throttle Policy.
    intel_ext: Option<crate::igdext::IntelExtContext>,
    vendor_id: u32,
    device_id: u32,
    /// True only if the OS kernel + driver expose native `D3D12_HEAP_TYPE_GPU_UPLOAD`
    /// (`OPTIONS16::GPUUploadHeapSupported`, typically false on Windows 10).
    gpu_upload_native: bool,
    /// True when running on the software WARP adapter (`VICTORY_D3D12_WARP`).
    warp: bool,
    /// D3D12 render pass tier (`D3D12_FEATURE_DATA_D3D12_OPTIONS5.RenderPassesTier`).
    pub(crate) render_pass_tier: i32,
}

// SAFETY: D3D12 devices, queues, fences and descriptor heaps are
// free-threaded; the event handle is only waited on under `submitted`.
unsafe impl Send for Host {}
// SAFETY: as above.
unsafe impl Sync for Host {}

/// Host objects the title let go of while a submission may still use them
/// (a texture its descriptors name, a descriptor slot's old resource), by
/// the submission count they wait for. The title's descriptor writes and
/// releases reach the host at once, from its own threads, while the host
/// runs a submission: freeing there is a GPU page fault on the freed
/// texture (a device hang).
const RETIRED_SHARDS: usize = 16;

static RETIRED: [Mutex<std::collections::VecDeque<(u64, Retired)>>; RETIRED_SHARDS] =
    [const { Mutex::new(std::collections::VecDeque::new()) }; RETIRED_SHARDS];
/// Submissions started and finished (waited for).
static STARTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FINISHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A bindless texture SRV publication deferred until the submission uploading
/// its mips (`CopyTextureRegion` / `alias`) has completed on the host GPU.
pub(crate) struct PendingTextureMirror {
    heap: std::sync::Arc<crate::descriptor::HeapBacking>,
    index: u32,
    handle: u64,
    words: [u32; 3],
    copy: std::sync::Arc<crate::resource::HostTexture>,
}

impl PendingTextureMirror {
    #[inline]
    fn key(&self) -> u64 {
        u64::from(self.words[2]) << 32 | u64::from(self.words[1])
    }

    fn cancel(&self) {
        if let Some(host) = self.heap.host() {
            host.cancel_pending_publish(self.index, self.key());
        }
    }

    fn publish(&self) {
        if let Some(host) = self.heap.host() {
            let _ = host.publish_uploaded_words(self.index, self.handle, self.words);
        }
    }
}

struct InFlightTextures {
    submission: u64,
    tiled_commits: Vec<(std::sync::Arc<crate::resource::HostTexture>, u32, u64)>,
    uploaded_mips: Vec<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
    pending_mirrors: Vec<PendingTextureMirror>,
}

static IN_FLIGHT_TEXTURES: Mutex<std::collections::VecDeque<InFlightTextures>> =
    Mutex::new(std::collections::VecDeque::new());

fn track_in_flight_textures(
    submission: u64,
    tiled_commits: Vec<(std::sync::Arc<crate::resource::HostTexture>, u32, u64)>,
    uploaded_mips: Vec<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
    pending_mirrors: Vec<PendingTextureMirror>,
) {
    if tiled_commits.is_empty() && uploaded_mips.is_empty() && pending_mirrors.is_empty() {
        return;
    }
    IN_FLIGHT_TEXTURES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push_back(InFlightTextures {
            submission,
            tiled_commits,
            uploaded_mips,
            pending_mirrors,
        });
}

fn finish_textures(finished: u64) {
    let done: Vec<InFlightTextures> = {
        let mut queue = IN_FLIGHT_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        while queue.front().is_some_and(|item| item.submission <= finished) {
            if let Some(item) = queue.pop_front() {
                out.push(item);
            }
        }
        out
    };
    for item in done {
        for (copy, shown, memory) in item.tiled_commits {
            if let Some(tiled) = copy.tiled.as_ref()
                && tiled.commit_shown(shown)
            {
                crate::descriptor::host::levels_changed(memory);
                if copy.title_resource != 0 {
                    crate::descriptor::texture_made(copy.title_resource, Some(&copy));
                }
            }
        }
        for (copy, first) in item.uploaded_mips {
            let prev = copy.note_gpu_uploaded(first);
            if first < prev && copy.title_resource != 0 {
                crate::descriptor::texture_made(copy.title_resource, Some(&copy));
            }
        }
        for mirror in item.pending_mirrors {
            if mirror
                .copy
                .tiled
                .as_ref()
                .is_some_and(|t| t.first_shown().is_none())
            {
                mirror.cancel();
            } else {
                mirror.publish();
            }
        }
    }
}

#[inline]
pub(crate) fn started_count() -> u64 {
    STARTED.load(Ordering::Acquire)
}

#[inline]
pub(crate) fn finished_count() -> u64 {
    FINISHED.load(Ordering::Acquire)
}

fn retired_shard() -> std::sync::MutexGuard<'static, std::collections::VecDeque<(u64, Retired)>> {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    thread_local! {
        static SHARD: usize = NEXT.fetch_add(1, Ordering::Relaxed) % RETIRED_SHARDS;
    }
    let idx = SHARD.with(|&i| i);
    RETIRED[idx].lock().unwrap_or_else(|e| e.into_inner())
}

/// A retired object, dropped once its submission + [`bury_lag`] finish.
struct Retired(#[allow(dead_code)] Box<dyn std::any::Any + Send>);

static RETIRED_PENDING: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

struct PendingDrop<T> {
    _inner: T,
    resources: u64,
    bytes: u64,
}

impl<T> Drop for PendingDrop<T> {
    fn drop(&mut self) {
        RETIRED_PENDING[0].fetch_sub(self.resources, Ordering::Relaxed);
        RETIRED_PENDING[1].fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

/// `(resources, bytes)` currently waiting in `RETIRED` / `reaper` to be dropped.
pub(crate) fn retired_pending_stats() -> (u64, u64) {
    (
        RETIRED_PENDING[0].load(Ordering::Relaxed),
        RETIRED_PENDING[1].load(Ordering::Relaxed),
    )
}

/// Milliseconds since the first call.
pub(crate) fn now_ms() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// This moment, for telling later how long ago it was ([`long_ago`]): the
/// frames begun so far (high half, `crate::frame::current`) and tenths of a
/// second since the start. Host copies of title memory, staging buffers and
/// host textures note when they were last used with it.
pub(crate) fn moment() -> u64 {
    (crate::frame::current() << 32) | ((now_ms() / 100) & 0xffff_ffff)
}

/// Whether `moment` lies at least `ms` milliseconds and `frames` frames
/// back. Both: at seconds per frame, what every frame uses is not touched
/// for seconds, and at many frames per second not for many frames. (A title
/// that never waits for frames has no frame count: nothing is then idle.)
pub(crate) fn long_ago(moment: u64, ms: u64, frames: u64) -> bool {
    let now = self::moment();
    let tenths = (now & 0xffff_ffff).saturating_sub(moment & 0xffff_ffff);
    (now >> 32).saturating_sub(moment >> 32) >= frames && tenths * 100 >= ms
}

/// Available physical RAM on the host in bytes, from `GlobalMemoryStatusEx`.
pub(crate) fn available_physical_ram() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    ok.then_some(m.ullAvailPhys)
}

/// Fast monotonic millisecond clock used by `residency` and `pool`.
pub(crate) fn coarse_ms() -> u64 {
    now_ms()
}

/// Whether `pool.rs` retains empty 16 MiB pool blocks when VRAM/RAM is unpressured
/// (`VICTORY_KEEP_FREED=0` returns empty blocks to Windows immediately).
pub(crate) fn keep_freed() -> bool {
    static KEEP: OnceLock<bool> = OnceLock::new();
    *KEEP.get_or_init(|| std::env::var_os("VICTORY_KEEP_FREED").is_none_or(|v| v != "0"))
}

/// Effective idle timeout (in milliseconds) for VRAM-backed host textures,
/// scaled down under VRAM pressure. Never returns less than 1,000 ms so
/// handles not yet recorded into a list or slot remain protected.
pub(crate) fn vram_idle_ms(video_memory: Option<[u64; 4]>) -> u64 {
    const NORMAL_MS: u64 = 5_000;
    const MODERATE_MS: u64 = 2_500;
    const HIGH_MS: u64 = 1_000;
    let Some([budget, used, ..]) = video_memory else {
        return NORMAL_MS;
    };
    if budget == 0 {
        return NORMAL_MS;
    }
    let used_pct = (u128::from(used) * 100) / u128::from(budget);
    if used_pct >= 85 {
        HIGH_MS
    } else if used_pct >= 75 {
        MODERATE_MS
    } else {
        NORMAL_MS
    }
}

/// Effective idle timeout (in milliseconds) for system-RAM caches (staging
/// buffers, loose shadows, and the mapped pipeline library), scaled down
/// when free physical RAM is low. Never returns less than 2,000 ms.
pub(crate) fn ram_idle_ms(avail_phys: Option<u64>) -> u64 {
    const GIB: u64 = 1024 * 1024 * 1024;
    const NORMAL_MS: u64 = 10_000;
    const MODERATE_MS: u64 = 5_000;
    const HIGH_MS: u64 = 2_000;
    let Some(avail) = avail_phys else {
        return NORMAL_MS;
    };
    if avail < 2 * GIB {
        HIGH_MS
    } else if avail < 4 * GIB {
        MODERATE_MS
    } else {
        NORMAL_MS
    }
}

/// How many references are held on a host object (its COM count): ours
/// all, since the host's views and commands hold none. A buffer or texture
/// with one is held by its owner alone: no descriptor slot keeps it
/// (`HostHeap::kept`) and no list (`HostList::keep`).
pub(crate) fn references(object: &impl Interface) -> u32 {
    type Method = unsafe extern "system" fn(*mut std::ffi::c_void) -> u32;
    let raw = object.as_raw();
    // SAFETY: a live COM object, whose first three methods are those of
    // `IUnknown` (query, add a reference, release one); the pair leaves the
    // count as it was, and the release returns it. The first is not called.
    unsafe {
        let methods = *raw.cast::<*const [Method; 3]>();
        ((*methods)[1])(raw);
        ((*methods)[2])(raw)
    }
}

/// Once a second, before a submission starts: refreshes RAM/commit + local VRAM
/// residency pressure and reclaims idle upload chunks, pool blocks, stale view
/// records, shadow windows, staging buffers, and host texture copies.
/// `VICTORY_SWEEP=0` keeps everything, as before.
fn sweep() {
    // The in-place probe and census, if asked for (`VICTORY_INPLACE_PROBE`).
    crate::inplace::tick();
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_SWEEP").is_none_or(|v| v != "0")) {
        return;
    }
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 1000
        || LAST
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    let video_memory = host().and_then(|h| h.video_memory());
    crate::residency::refresh(video_memory);
    emergency_reclaim(video_memory);
    enqueue_sweep_work(video_memory);
}

fn enqueue_sweep_work(video_memory: Option<[u64; 4]>) {
    use std::sync::mpsc;
    static BUSY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    static TX: OnceLock<mpsc::Sender<Option<[u64; 4]>>> = OnceLock::new();
    let tx = TX.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<Option<[u64; 4]>>();
        let _ = std::thread::Builder::new()
            .name("victory-sweep".into())
            .spawn(move || {
                while let Ok(vmem) = rx.recv() {
                    run_sweep_work(vmem);
                    BUSY.store(false, Ordering::Release);
                }
            });
        tx
    });
    if BUSY
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
        .is_ok()
        && tx.send(video_memory).is_err()
    {
        BUSY.store(false, Ordering::Release);
    }
}

fn run_sweep_work(video_memory: Option<[u64; 4]>) {
    trim_spare_chunks();
    trim_upload_pool(upload_pool_budget());
    if crate::residency::critical_commit() {
        crate::list::trim_idle(64, 32 << 20);
    } else if crate::residency::vram_critical() {
        // Command allocators/lists live in host/system ring memory, not
        // dedicated texture VRAM: retain 256 idle lists so 220 lists/frame do
        // not churn `CreateCommandAllocator`/`CreateCommandList`.
        crate::list::trim_idle(256, 64 << 20);
    } else if crate::residency::vram_pressured() {
        crate::list::trim_idle(256, 128 << 20);
    }
    send::trim(None);
    card_steps::trim();
    place::prune_dead();
    crate::pool::room(video_memory);
    crate::descriptor::purge_stale_views();
    crate::pipeline::trim_library();
    crate::shadow::let_go_idle();
    crate::texture::let_go_idle();
    crate::resource::let_go_idle();
}

/// Opt-in (`KLBF_EMERGENCY_RECLAIM=1`, off by default): under emergency commit
/// or shared GPU memory pressure, immediately purges idle preludes, spare
/// scratch chunks, pooled upload buffers, and idle snapshot buffers before the
/// next allocation OOMs.
fn emergency_reclaim(video_memory: Option<[u64; 4]>) {
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("KLBF_EMERGENCY_RECLAIM").is_some_and(|v| v == "1")) {
        return;
    }
    let shared = video_memory.map(|[_, _, budget, used]| (budget, used));
    if !crate::residency::emergency_pressure(shared) {
        return;
    }
    trim_preludes_to(0);
    trim_spare_chunks_to(0);
    trim_upload_pool(0);
    crate::list::trim_idle(0, 0);
    send::trim(Some(0));
    card_steps::trim();
    crate::shadow::trim_snapshot_pool_to(0);
    tracing::warn!(?shared, "emergency reclaim: low commit or shared GPU memory");
}

/// Extra submissions to wait after a submission completes before dropping
/// retired objects (`VICTORY_BURY_LAG=<N>`, default `0` for immediate VRAM
/// reclaim on 8 GB GPUs; set e.g. `16` or `64` to hold retired objects across
/// extra submissions while `recycle_landed` still resets host lists at once).
fn parse_bury_lag(raw: Option<&str>) -> u64 {
    raw.and_then(|v| v.trim().parse().ok()).unwrap_or(0)
}

fn bury_lag() -> u64 {
    static LAG: OnceLock<u64> = OnceLock::new();
    *LAG.get_or_init(|| parse_bury_lag(std::env::var("VICTORY_BURY_LAG").ok().as_deref()))
}

/// Whether `VICTORY_BURY_LAG > 0` requires holding landed host-list resources
/// across additional submissions before dropping them.
pub(crate) fn bury_lag_active() -> bool {
    bury_lag() > 0
}

thread_local! {
    /// Scoped collector active only while releasing dynamic descriptor tables
    /// of flights whose GPU fence has already completed (and `bury_lag == 0`).
    /// Prevents thousands of already-landed COM refs per frame from entering
    /// `RETIRED` behind `STARTED + QUEUED` (~17k pending backlog).
    static LANDED_RETIRE: std::cell::RefCell<Option<Vec<Retired>>> =
        const { std::cell::RefCell::new(None) };
}

fn with_landed_retire(f: impl FnOnce()) {
    if bury_lag_active() {
        f();
        return;
    }
    struct Guard(Option<Vec<Retired>>);
    impl Drop for Guard {
        fn drop(&mut self) {
            let collected = LANDED_RETIRE.with(|cell| {
                std::mem::replace(&mut *cell.borrow_mut(), self.0.take())
            });
            if let Some(items) = collected
                && !items.is_empty()
            {
                crate::reaper::dispose_vec(items);
            }
        }
    }
    let prev = LANDED_RETIRE.with(|cell| cell.borrow_mut().replace(Vec::new()));
    let _guard = Guard(prev);
    f();
}

/// Drops `object` once every submission running now (plus [`bury_lag`]) has
/// finished: at once if `bury_lag() == 0` and none is running.
pub(crate) fn retire<T: Send + 'static>(object: T) {
    retire_counted(1, 0, object);
}

/// Like [`retire`], attributing `resources` and `bytes` to pending reaper stats
/// until the deferred drop actually executes.
pub(crate) fn retire_counted<T: Send + 'static>(resources: u64, bytes: u64, object: T) {
    let mut obj = Some(object);
    let handled_landed = LANDED_RETIRE.with(|cell| {
        let mut guard = cell.borrow_mut();
        let Some(batch) = guard.as_mut() else {
            return false;
        };
        // For `ID3D12Resource` with refcount > 1, releasing this already-landed
        // reference is a lock-free atomic decrement with zero D3D12 destruction.
        // Only the final ref (refcount <= 1) or non-resource drops go to reaper.
        let defer_drop = obj
            .as_ref()
            .and_then(|o| (o as &dyn std::any::Any).downcast_ref::<ID3D12Resource>())
            .is_none_or(|res| references(res) <= 1);
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        if defer_drop && let Some(item) = obj.take() {
            batch.push(Retired(Box::new(item)));
        }
        true
    });
    if handled_landed {
        drop(obj);
        return;
    }
    let object = obj.expect("object still present outside landed retire scope");
    // Read queued async submissions BEFORE `STARTED` (both Acquire, paired with
    // `STARTED.fetch_add(AcqRel)` before `QUEUED.fetch_sub(Release)`) so an
    // object retired while a submission sits in `queue/behind` never drops early.
    let queued = crate::queue::queued();
    let started = STARTED.load(Ordering::Acquire).saturating_add(queued);
    if bury_lag() == 0 && started <= FINISHED.load(Ordering::Acquire) {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
        return;
    }
    RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
    RETIRED_PENDING[0].fetch_add(resources, Ordering::Relaxed);
    RETIRED_PENDING[1].fetch_add(bytes, Ordering::Relaxed);
    retired_shard().push_back((
        started,
        Retired(Box::new(PendingDrop {
            _inner: object,
            resources,
            bytes,
        })),
    ));
}

/// Drains retired objects due up to `finished` (minus [`bury_lag`]) across all
/// shards and hands them to the unified [`crate::reaper::dispose_vec`] contour.
fn bury(finished: u64) {
    let cutoff = finished.saturating_sub(bury_lag());
    let mut done: Vec<(u64, Retired)> = Vec::new();
    for shard in &RETIRED {
        let mut retired = shard.lock().unwrap_or_else(|e| e.into_inner());
        while retired.front().is_some_and(|(at, _)| *at <= cutoff) {
            if let Some(item) = retired.pop_front() {
                done.push(item);
            }
        }
        if !retired.iter().any(|(at, _)| *at <= cutoff) {
            continue;
        }
        let mut kept = std::collections::VecDeque::with_capacity(retired.len());
        for item in retired.drain(..) {
            if item.0 <= cutoff {
                done.push(item);
            } else {
                kept.push_back(item);
            }
        }
        *retired = kept;
    }
    if !done.is_empty() {
        crate::reaper::dispose_vec(done);
    }
}

/// `KLBF_REFRESH_COALESCE=1` (off by default): merges touching or overlapping
/// consecutive `Step::Refresh` ranges on the same `Shadow` in `defer_refresh`.
fn refresh_coalesce() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("KLBF_REFRESH_COALESCE").is_some_and(|v| v == "1"))
}

/// Range `(address, bytes)` covering `last` and `new` if they touch or overlap.
fn coalesced(last: (usize, usize), new: (usize, usize)) -> Option<(usize, usize)> {
    let (last_end, new_end) = (last.0.checked_add(last.1)?, new.0.checked_add(new.1)?);
    (new.0 <= last_end && last.0 <= new_end).then(|| {
        let from = last.0.min(new.0);
        (from, last_end.max(new_end) - from)
    })
}

fn epoch_at(deferred: &Deferred, key: usize, at: usize) -> usize {
    if deferred.refresh_epoch.get(&key).copied().unwrap_or(0) == 0 {
        return 0;
    }
    if at >= deferred.copies.len() {
        return deferred.refresh_epoch.get(&key).copied().unwrap_or(0);
    }
    deferred.copies[..at]
        .iter()
        .filter(|step| {
            matches!(step, Step::GpuWrite(s, ..) if std::sync::Arc::as_ptr(s) as usize == key)
        })
        .count()
}

/// Splices `found` as `Step::Refresh` entries into `deferred.copies` at `at`,
/// respecting `deferred.refreshed` and `KLBF_REFRESH_COALESCE=1`, and shifts
/// `placed_writes` `after_step >= at` indices by the number of inserted steps.
fn put_among(deferred: &mut Deferred, at: usize, found: &[aside::Refresh]) {
    if found.is_empty() {
        return;
    }
    let at = at.min(deferred.copies.len());
    let coalesce = refresh_coalesce();
    let mut steps: Vec<Step> = Vec::with_capacity(found.len());
    for (shadow, from, to) in found {
        if to <= from {
            continue;
        }
        let address = *from as usize;
        let len = (to - from) as usize;
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        let epoch = epoch_at(deferred, key, at);
        if !deferred.refreshed.insert((key, address, len, epoch)) {
            continue;
        }
        if coalesce {
            if steps.is_empty()
                && at > 0
                && let Some(Step::Refresh(last, last_addr, last_bytes)) =
                    deferred.copies.get_mut(at - 1)
                && std::sync::Arc::ptr_eq(last, shadow)
                && let Some((c_from, c_len)) = coalesced((*last_addr, *last_bytes), (address, len))
            {
                (*last_addr, *last_bytes) = (c_from, c_len);
                continue;
            }
            if let Some(Step::Refresh(last, last_addr, last_bytes)) = steps.last_mut()
                && std::sync::Arc::ptr_eq(last, shadow)
                && let Some((c_from, c_len)) = coalesced((*last_addr, *last_bytes), (address, len))
            {
                (*last_addr, *last_bytes) = (c_from, c_len);
                continue;
            }
        }
        steps.push(Step::Refresh(shadow.clone(), address, len));
    }
    let inserted = steps.len();
    if inserted > 0 {
        deferred.copies.splice(at..at, steps);
        for (_, _, _, after_step) in &mut deferred.placed_writes {
            if *after_step >= at {
                *after_step += inserted;
            }
        }
    }
}

/// `KLBF_REBAR_UPLOAD=1` (off by default): when the OS/driver expose native
/// `D3D12_HEAP_TYPE_GPU_UPLOAD` (`OPTIONS16::GPUUploadHeapSupported`) and VRAM
/// stays within 80 % of budget (`<= 32 MiB`), allocates short upload buffers in
/// GPU-upload memory, falling back cleanly to `D3D12_HEAP_TYPE_UPLOAD` (always
/// falls back on Windows 10 where `gpu_upload_native == false`).
fn rebar_upload() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("KLBF_REBAR_UPLOAD").is_some_and(|v| v == "1"))
}

fn card_upload_fits(size: u64, video: Option<[u64; 4]>) -> bool {
    size <= 32 << 20
        && video.is_some_and(|[budget, used, ..]| used.saturating_add(size) <= budget / 10 * 8)
}

#[cfg(test)]
mod klbf_opt_tests {
    use super::{card_upload_fits, coalesced, parse_bury_lag};

    #[test]
    fn bury_lag_defaults_to_zero_and_parses_explicit_values() {
        assert_eq!(parse_bury_lag(None), 0);
        assert_eq!(parse_bury_lag(Some("0")), 0);
        assert_eq!(parse_bury_lag(Some(" 16 ")), 16);
        assert_eq!(parse_bury_lag(Some("64")), 64);
        assert_eq!(parse_bury_lag(Some("bad")), 0);
    }

    #[test]
    fn refreshes_coalesce_only_when_they_touch() {
        assert_eq!(coalesced((100, 50), (150, 10)), Some((100, 60)));
        assert_eq!(coalesced((100, 50), (80, 20)), Some((80, 70)));
        assert_eq!(coalesced((100, 50), (120, 10)), Some((100, 50)));
        assert_eq!(coalesced((100, 50), (90, 100)), Some((90, 100)));
        assert_eq!(coalesced((100, 50), (151, 10)), None);
        assert_eq!(coalesced((100, 50), (0, 99)), None);
    }

    #[test]
    fn card_uploads_are_small_and_leave_room() {
        let gib = 1u64 << 30;
        assert!(card_upload_fits(1 << 20, Some([8 * gib, 4 * gib, 0, 0])));
        assert!(!card_upload_fits((32 << 20) + 1, Some([8 * gib, 0, 0, 0])));
        assert!(!card_upload_fits(1 << 20, Some([10 * gib, 8 * gib, 0, 0])));
        assert!(!card_upload_fits(1 << 20, None));
    }
}

/// Objects [`retire`] dropped at once (no submission was running) and
/// kept until a running submission finished, since the start.
static RETIREMENTS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// What the layer did to the host's objects lately, newest last (sweeps
/// that let host copies go, pipeline library calls, saves and trims): said
/// once when the host device is removed ([`log_removal_context`]), with
/// what the submitting thread and the pipeline workers were doing at that
/// moment. A device the driver removes "internally" names no command, and
/// the pass that happens to notice first names only the view it was at:
/// the three such losses of runs 72, 73 and 82 each came within 5 ms of a
/// pipeline library call that no line of the log tied to them.
/// `VICTORY_TRAIL=0`: nothing is kept and nothing is said.
static TRAIL: Mutex<std::collections::VecDeque<(u64, u32, String)>> = Mutex::new(std::collections::VecDeque::new());
/// The entries kept.
const TRAIL_MOST: usize = 96;

fn trail_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TRAIL").is_none_or(|v| v != "0"))
}

/// Microseconds since the first call.
pub(crate) fn now_us() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

/// The calling thread, as the log's other lines name threads.
pub(crate) fn thread_id() -> u32 {
    // SAFETY: a plain query.
    unsafe { windows::Win32::System::Threading::GetCurrentThreadId() }
}

/// Notes something done to the host's objects ([`TRAIL`]); `what` is only
/// run when the trail is kept.
pub(crate) fn trail(what: impl FnOnce() -> String) {
    if !trail_on() {
        return;
    }
    let entry = (now_us(), thread_id(), what());
    let mut trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    if trail.len() >= TRAIL_MOST {
        trail.pop_front();
    }
    trail.push_back(entry);
}

/// What the submitting thread is doing (0 nothing: between submissions,
/// 1 preparing one, 2 waiting for the card to run it, 3 copying back what
/// it wrote), the lists of that submission, and since when ([`now_us`]).
static SUBMITTING: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

fn submitting(phase: u64, lists: usize) {
    SUBMITTING[1].store(lists as u64, Ordering::Relaxed);
    SUBMITTING[2].store(now_us(), Ordering::Relaxed);
    SUBMITTING[0].store(phase, Ordering::Relaxed);
}

/// What was going on when the host device went: whether a submission was
/// on the card, the pipeline library's state and the calls running in it,
/// and the trail.
pub(crate) fn removal_context() -> String {
    use std::fmt::Write;
    let now = now_us();
    let ms = |at: u64| now.saturating_sub(at) as f64 / 1000.0;
    let phase = match SUBMITTING[0].load(Ordering::Relaxed) {
        0 => "between submissions (nothing of ours was running on the card)",
        1 => "preparing a submission (nothing of ours was running on the card)",
        2 => "waiting for the card to run a submission",
        _ => "copying back what a submission wrote (nothing of ours was running on the card)",
    };
    let mut text = format!(
        "the submitting thread was {phase}, of {} lists, for {:.1} ms; {}; objects let go at once {} and after a running submission {}; submissions started {} finished {}",
        SUBMITTING[1].load(Ordering::Relaxed),
        ms(SUBMITTING[2].load(Ordering::Relaxed)),
        crate::pipeline::library_removal_note(),
        RETIREMENTS[0].load(Ordering::Relaxed),
        RETIREMENTS[1].load(Ordering::Relaxed),
        STARTED.load(Ordering::Relaxed),
        FINISHED.load(Ordering::Relaxed),
    );
    let trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    let _ = write!(text, "; the last {} things done, newest last:", trail.len());
    for (at, thread, what) in trail.iter() {
        let _ = write!(text, "\n  {:.1} ms before, thread {thread}: {what}", ms(*at));
    }
    text
}

/// Says [`removal_context`] in the log, once: called by whoever finds the
/// host device removed.
pub(crate) fn log_removal_context() {
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !trail_on() || SAID.swap(true, Ordering::Relaxed) {
        return;
    }
    tracing::error!("when the host device went: {}", removal_context());
}

/// Time spent in submissions since the last frame-rate line, in
/// microseconds: preparing them on the CPU (title memory copies, texture
/// detiling), then waiting for the GPU.
static SUBMISSION_US: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// After submissions: shader-written ranges compared and copied back into
/// title memory (microseconds, bytes that differed), since the last
/// frame-rate line.
static COPY_BACK: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// The card's clock, for the frame line of every run, in microseconds since
/// the last one: how long the card had nothing of ours queued; how much of
/// that while the thread that holds the submission lock was working (the
/// card idle behind us: preparing and copying back are done with the card
/// standing); and how long that thread stood waiting for the card.
///
/// Every send of lists to the queue is followed by a signal on a fence of
/// the clock's own ([`Host::card_sent`]). A thread of the clock waits for
/// the newest signal and notes the moment the card reached it with nothing
/// newer sent; the next send ends that idle stretch.
static CARD_CLOCK_US: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Of the thread that holds the submission lock: the microseconds it has
/// worked so far (preparing, copying back; not its waits for the card), and
/// since when it works now ([`now_us`] plus one; 0: it does not).
static WORKING: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The thread that holds the submission lock starts (`on`) or stops
/// working; whether it worked until now.
fn working(on: bool) -> bool {
    let now = now_us() + 1;
    let since = WORKING[1].swap(if on { now } else { 0 }, Ordering::Relaxed);
    if since != 0 {
        WORKING[0].fetch_add(now.saturating_sub(since), Ordering::Relaxed);
    }
    since != 0
}

/// [`WORKING`] as of now: microseconds worked so far.
fn worked() -> u64 {
    let since = WORKING[1].load(Ordering::Relaxed);
    let now = if since != 0 { (now_us() + 1).saturating_sub(since) } else { 0 };
    WORKING[0].load(Ordering::Relaxed) + now
}

/// The thread that holds the submission lock stood waiting for the card
/// from `since` until now ([`CARD_CLOCK_US`]).
fn stood(since: std::time::Instant) {
    let us = since.elapsed().as_micros() as u64;
    CARD_CLOCK_US[2].fetch_add(us, Ordering::Relaxed);
    crate::profiler::add(crate::profiler::Metric::CardStoodUs, us);
}

#[inline]
fn add_copy_back_bytes(bytes: u64) {
    COPY_BACK[1].fetch_add(bytes, Ordering::Relaxed);
    crate::profiler::add(crate::profiler::Metric::CopyBackBytes, bytes);
}

#[inline]
fn add_settle_wait(why: usize, us: u64) {
    LATE_STATS[12].fetch_add(us, Ordering::Relaxed);
    LATE_WAITED[why.min(10)].fetch_add(us, Ordering::Relaxed);
    SUBMISSION_US[1].fetch_add(us, Ordering::Relaxed);
    crate::profiler::add(crate::profiler::Metric::GpuWaitUs, us);
    if why == WHY_STALE {
        crate::profiler::add(crate::profiler::Metric::SettleStaleUs, us);
    } else if why == WHY_SYNC {
        crate::profiler::add(crate::profiler::Metric::SettleSyncUs, us);
    }
}

#[inline]
fn add_settle_count(why: usize) {
    LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
    LATE_STATS[why].fetch_add(1, Ordering::Relaxed);
    crate::profiler::add(crate::profiler::Metric::SettleCount, 1);
}

/// What [`CARD_CLOCK_US`] is measured with.
struct CardClock {
    fence: ID3D12Fence,
    /// Signals sent so far; and, while the card has reached the last of
    /// them, since when and what [`worked`] said then.
    state: Mutex<(u64, Option<(std::time::Instant, u64)>)>,
    sent: std::sync::Condvar,
}

// SAFETY: a fence (free-threaded) behind a lock.
unsafe impl Send for CardClock {}
// SAFETY: as above.
unsafe impl Sync for CardClock {}

/// The clock's thread: waits for the newest signal sent and notes when the
/// card got there with nothing newer behind it.
fn card_clock_watch(clock: &'static CardClock) {
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        return;
    };
    let mut seen = 0;
    loop {
        let target = {
            let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
            while state.0 == seen {
                state = clock.sent.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            state.0
        };
        // SAFETY: the clock's fence and this thread's event.
        unsafe {
            if clock.fence.SetEventOnCompletion(target, event).is_ok() {
                WaitForSingleObject(event, INFINITE);
            }
        }
        seen = target;
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.0 == target && state.1.is_none() {
            state.1 = Some((std::time::Instant::now(), worked()));
        }
    }
}

/// For the frame-rate line: [`CARD_CLOCK_US`] per frame, `ms` being the
/// frame's time.
fn card_clock_line(frames: f64, ms: f64) {
    let [idle, behind, stood] = [0, 1, 2].map(|i| CARD_CLOCK_US[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames);
    tracing::info!(
        "the card's clock per frame: nothing of ours queued {idle:.1} ms (the card about {:.0}% busy by this count), \
         {behind:.1} ms of that while the submitting thread was working (the card idle behind us), the rest while the title \
         had not submitted; the submitting thread stood waiting for the card {stood:.1} ms",
        if ms > 0.0 { (100.0 * (1.0 - idle / ms)).clamp(0.0, 100.0) } else { 0.0 }
    );
}

/// Of the preparing: title memory copies (microseconds, bytes) and texture
/// refreshes (microseconds, bytes hashed), since the last frame-rate line.
pub(crate) static PREPARING: [std::sync::atomic::AtomicU64; 4] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// Host buffers made since the start, as (count, bytes): in the upload heap
/// (staging, list scratch), shared with the processor (host copies of title
/// memory) and the graphics card's own (indirect arguments, twins' copies).
/// For the memory line: against what is alive, they show what was let go.
pub(crate) static MADE: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// What of that is alive now, for the memory line (`MADE` counts what was
/// ever made: 42,607 upload buffers, 77.9 GB, in five minutes of run 60,
/// and nothing said how many were alive): host lists; the lists' scratch
/// chunks and their bytes; of those, the chunks no list holds (kept for the
/// next list, [`Spare`]) and their bytes; chunks taken from those kept
/// instead of made, since the start; and the lists' other upload buffers
/// (texture data copied from buffers, scratch too big for a chunk) and
/// their bytes.
pub(crate) static ALIVE: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// About host lists, for the memory line: lists made by the host since the
/// start; preludes made (a list's second allocator and list, made when it
/// first needs one); and, in diagnostics builds, the
/// bytes the process's private memory grew by while lists were being made
/// (what a list costs: host objects with the driver's command memory; 631
/// lists were alive in run 65, each with a prelude it may never use).
/// Then the lists alive that were never reset since they were made: the
/// host sides of title lists the title made and has not used (a host list
/// cost 0.68 MB of private memory in run 69: 431 MB for the 632 the title
/// makes at its start).
pub(crate) static LISTS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The process's private bytes (diagnostics: around the making of lists).
#[cfg(feature = "diagnostics")]
fn private_bytes() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    c.PagefileUsage as u64
}

/// What the runtime does when the host GPU fails for good: report it like a
/// crash and end the run. The console has no such state, and carrying on
/// draws nothing at seconds per frame.
static ON_FAILURE: OnceLock<fn(&str) -> !> = OnceLock::new();

/// Sets what a host GPU failure does (the runtime's crash report).
pub fn on_failure(report: fn(&str) -> !) {
    let _ = ON_FAILURE.set(report);
}

/// Ends the run on a host GPU failure: what failed, the removal reason and
/// the debug layer's first error, if any (`VICTORY_D3D12_DEBUG=1` in a
/// diagnostics build names the command).
pub(crate) fn fail(what: std::fmt::Arguments) -> ! {
    struct AbortOnUnwind;
    impl Drop for AbortOnUnwind {
        fn drop(&mut self) {
            std::process::abort();
        }
    }
    let _abort_on_unwind = AbortOnUnwind;
    let mut text = what.to_string();
    if let Some(host) = host() {
        // SAFETY: a plain query.
        if let Err(e) = unsafe { host.device.GetDeviceRemovedReason() } {
            text.push_str(&format!("; device removed: {e}"));
            log_removal_context();
        }
        match host.log_messages() {
            Some(first) => text.push_str(&format!("; debug layer: {first}")),
            None if host.messages.is_none() => text.push_str(
                "; a diagnostics build with VICTORY_D3D12_DEBUG=1 names the command",
            ),
            None => {}
        }
    }
    tracing::error!("{text}");
    // Tests have no log: the reason goes to their output.
    #[cfg(test)]
    eprintln!("host GPU failure: {text}");
    match ON_FAILURE.get() {
        Some(report) => report(&text),
        None => std::process::abort(),
    }
}

/// The host GPU, created on first use; `None` without one (a run then
/// behaves as before: nothing executes).
pub(crate) fn host() -> Option<&'static Host> {
    static HOST: OnceLock<Option<Host>> = OnceLock::new();
    HOST.get_or_init(|| match create() {
        Ok(host) => Some(host),
        Err(e) => {
            tracing::warn!(error = %e, "no host D3D12 device; command lists will not run");
            None
        }
    })
    .as_ref()
}

fn create() -> windows::core::Result<Host> {
    crate::tdr::log();
    let requested = std::env::var_os("VICTORY_SHADER_OPT");
    let effective = victory_shader::emit::shader_opt();
    tracing::info!(
        requested = ?requested,
        effective,
        "VICTORY_SHADER_OPT runtime masks"
    );
    const WIDE: u32 = 1 << 6;
    if effective & WIDE == 0 {
        tracing::info!("VICTORY_WIDE_CS_ONLY inactive because the effective WIDE bit is clear");
    }
    // SAFETY: plain D3D12 object creation with valid descriptions.
    unsafe {
        // The debug layer only in builds with diagnostics.
        let debug =
            cfg!(feature = "diagnostics") && std::env::var_os("VICTORY_D3D12_DEBUG").is_some();
        let gbv = debug && std::env::var_os("VICTORY_D3D12_GBV").is_some();
        // Diagnostics: the software adapter, on which a shader's wild access
        // is an access violation in this process (a crash report with the
        // address and instruction) instead of a GPU fault and driver reset.
        let warp = if cfg!(feature = "diagnostics") && std::env::var_os("VICTORY_D3D12_WARP").is_some() {
            let adapter = warp_adapter()?;
            tracing::info!("host device on the software adapter (WARP)");
            Some(adapter)
        } else {
            None
        };
        // Per `igdext.h`, Intel Breadcrumbs GPU crash dumps MUST be enabled BEFORE `CreateDevice`.
        // Always pair Intel Breadcrumbs with D3D12 DRED for unified TDR diagnostics.
        let intel_breadcrumbs =
            warp.is_none() && crate::igdext::enable_breadcrumbs_before_device();
        let dred = dred_on() || intel_breadcrumbs;
        let created = crate::agility::create_device(warp.as_ref(), debug, gbv, dred)?;
        let device = created.device;
        let _factory = created.factory;
        // Probe host WaveLaneCountMin/Max (e.g. 8..32 on Intel Arc A580, 32..32 on NVIDIA,
        // 32..64 on AMD RDNA). Storing WaveLaneCountMin lets the shader emitter omit
        // `[WaveSize(32)]` on lane-independent and small-group shaders so IGC picks SIMD16/8.
        let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        if device
            .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut o1).cast(), size_of_val(&o1) as u32)
            .is_ok()
        {
            // `VICTORY_HOST_WAVE=32`: compute programs translated as for a 32-lane host on a
            // 64-lane GPU; reject values above hardware `WaveLaneCountMax` or non-powers-of-two.
            let lanes = match std::env::var("VICTORY_HOST_WAVE").ok() {
                Some(raw) => match raw.trim().parse::<u32>() {
                    Ok(v) if v.is_power_of_two() && v <= o1.WaveLaneCountMax => v,
                    _ => {
                        tracing::warn!(
                            value = %raw,
                            min = o1.WaveLaneCountMin,
                            max = o1.WaveLaneCountMax,
                            "ignoring invalid VICTORY_HOST_WAVE override"
                        );
                        o1.WaveLaneCountMax
                    }
                },
                None => o1.WaveLaneCountMax,
            };
            let mode = victory_shader::emit::wave_size_mode();
            tracing::info!(
                min = o1.WaveLaneCountMin,
                max = o1.WaveLaneCountMax,
                compute = lanes,
                wave_size_mode = ?mode,
                "host wave lanes"
            );
            victory_shader::emit::set_host_min_wave(o1.WaveLaneCountMin);
            victory_shader::emit::set_host_max_wave(lanes);
            victory_shader::emit::set_host_pixel_wave(o1.WaveLaneCountMax);
        }
        let mut o0 = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        if device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                (&raw mut o0).cast(),
                size_of_val(&o0) as u32,
            )
            .is_ok()
        {
            let doubles = o0.DoublePrecisionFloatShaderOps.as_bool();
            tracing::info!(doubles, "host double-precision f64 support");
            victory_shader::emit::set_host_doubles(doubles);
        }
        let mut o3 = D3D12_FEATURE_DATA_D3D12_OPTIONS3::default();
        if device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS3,
                (&raw mut o3).cast(),
                size_of_val(&o3) as u32,
            )
            .is_ok()
        {
            let bary = o3.BarycentricsSupported.as_bool();
            tracing::info!(barycentrics = bary, "host barycentrics support");
            victory_shader::emit::set_host_barycentrics(bary);
        }
        let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
        let render_pass_tier = if device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS5,
                (&raw mut o5).cast(),
                size_of_val(&o5) as u32,
            )
            .is_ok()
        {
            o5.RenderPassesTier.0
        } else {
            0
        };
        tracing::info!(
            render_pass_tier,
            mode = ?render_pass::mode(),
            "host render pass tier (OPTIONS5)"
        );
        let messages = debug
            .then(|| device.cast::<ID3D12InfoQueue>().ok())
            .flatten();
        // Resolve DXGI adapter and initialize Intel `igdext64.dll` context BEFORE
        // creating command queues so `_INTC_D3D12_CreateCommandQueue` can apply the
        // Command Throttle Policy (`MAX_PERFORMANCE = 255`) to the Direct queue.
        let adapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|factory| factory.EnumAdapterByLuid::<IDXGIAdapter3>(device.GetAdapterLuid()))
            .ok();
        let mut vendor_id = 0u32;
        let mut device_id = 0u32;
        if let Some(a) = &adapter
            && let Ok(desc) = a.GetDesc1()
        {
            vendor_id = desc.VendorId;
            device_id = desc.DeviceId;
            crate::residency::set_adapter_details(
                desc.VendorId,
                desc.DeviceId,
                desc.DedicatedVideoMemory as u64,
                desc.SharedSystemMemory as u64,
            );
            let name = String::from_utf16_lossy(
                &desc.Description[..desc
                    .Description
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(desc.Description.len())],
            );
            let (soft, hard) = crate::residency::vram_ceilings(desc.DedicatedVideoMemory as u64);
            tracing::info!(
                adapter = %name,
                vendor = format_args!("{:#06x}", desc.VendorId),
                device = format_args!("{:#06x}", desc.DeviceId),
                intel_family = crate::residency::active_intel_family().as_str(),
                vram_tier = crate::residency::active_vram_tier().as_str(),
                vram_mb = desc.DedicatedVideoMemory >> 20,
                shared_mb = desc.SharedSystemMemory >> 20,
                is_8gb_class = crate::residency::is_8gb_class(),
                residency_soft_mib = soft >> 20,
                residency_hard_mib = hard >> 20,
                cpu_visible_vram_quota_mib = crate::residency::cpu_visible_vram_quota() >> 20,
                agility_sdk = ?created.sdk_version,
                agility_path = ?created.sdk_path,
                "host D3D12 adapter"
            );
        }
        // `VICTORY_D3D12_BACKGROUND=0` (default on Intel GPUs): disables D3D12's
        // "D3D Background Thread" shader recompilation threads inside `igc-default64.dll`,
        // which otherwise contend with live world-entry compiles and WDDM paging on Arc.
        // Set `VICTORY_D3D12_BACKGROUND=1` to re-enable explicitly.
        let bg_env = std::env::var_os("VICTORY_D3D12_BACKGROUND");
        let disable_bg = match bg_env.as_deref() {
            Some(v) => v == "0",
            None => vendor_id == 0x8086 && warp.is_none(),
        };
        if disable_bg && let Ok(device6) = device.cast::<ID3D12Device6>() {
            let set = device6.SetBackgroundProcessingMode(
                D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_BACKGROUND_WORK,
                D3D12_MEASUREMENTS_ACTION_KEEP_ALL,
                None,
                None,
            );
            tracing::info!(
                ok = set.is_ok(),
                auto_intel = bg_env.is_none(),
                "the host's background shader work is switched off (VICTORY_D3D12_BACKGROUND=0)"
            );
        }
        // Defensively probe native `D3D12_HEAP_TYPE_GPU_UPLOAD` (OPTIONS16):
        // unsupported on Windows 10 WDDM kernel, where Intel Arc uses `igdext64.dll`.
        let mut o16 = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
        let gpu_upload_native = device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS16,
                (&raw mut o16).cast(),
                size_of_val(&o16) as u32,
            )
            .is_ok()
            && o16.GPUUploadHeapSupported.as_bool();
        crate::cores::apply_process_priority();
        tracing::info!(
            gpu_upload_native,
            "probed native D3D12_HEAP_TYPE_GPU_UPLOAD (OPTIONS16)"
        );
        // Dynamically load Intel `igdext64.dll` on Intel adapters (Vendor 0x8086)
        // for Get Cached Blob, Breadcrumbs, Command Throttle Policy, and (when
        // native GPU_UPLOAD is absent) CPU-Visible VRAM.
        let intel_ext = if vendor_id == 0x8086 && warp.is_none() && crate::igdext::igdext_enabled()
        {
            crate::igdext::IntelExtContext::new(&device, vendor_id)
        } else {
            None
        };
        let direct_desc = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        };
        let (queue, throttle_label): (ID3D12CommandQueue, String) = if let Some(ext) = &intel_ext
            && let Some(policy) = crate::igdext::configured_throttle_policy()
        {
            match ext.create_command_queue(&direct_desc, policy) {
                Ok(q) => (q, format!("{policy:?} ({})", policy as u32)),
                Err(e) => {
                    tracing::warn!(
                        error = %e,
                        ?policy,
                        "Intel _INTC_D3D12_CreateCommandQueue declined; using standard Direct queue"
                    );
                    (
                        device.CreateCommandQueue(&direct_desc)?,
                        "default (fallback)".to_owned(),
                    )
                }
            }
        } else {
            (device.CreateCommandQueue(&direct_desc)?, "default".to_owned())
        };
        tracing::info!(
            throttle_policy = %throttle_label,
            dred,
            intel_breadcrumbs = intel_ext.as_ref().is_some_and(|e| e.breadcrumbs_enabled()),
            "host Direct command queue created"
        );
        let copy_queue = device
            .CreateCommandQueue::<ID3D12CommandQueue>(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COPY,
                ..Default::default()
            })
            .ok();
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let event = CreateEventW(None, false, false, None)?;
        let rtvs: ID3D12DescriptorHeap =
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: RTV_RING,
                ..Default::default()
            })?;
        let rtv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
        let dsvs: ID3D12DescriptorHeap =
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                NumDescriptors: RTV_RING,
                ..Default::default()
            })?;
        let dsv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
        if let Some(dxc) = victory_shader::emit::validator::Validator::default_path() {
            let bundle = victory_shader::emit::validator::probe_dxc_bundle(Some(&dxc));
            if let Some((maj, min)) = bundle.dxil_version
                && !victory_shader::emit::validator::is_modern_dxc(maj, min)
            {
                tracing::warn!(
                    dxil = %dxc.display(),
                    dxil_version = format_args!("{maj}.{min}"),
                    dxcompiler_version = ?bundle.dxcompiler_version,
                    "DXC validator is below 1.8 (Windows 10 SDK DXC 1.7); bundle DXC 1.8/1.9 dxil.dll + dxcompiler.dll"
                );
            } else {
                tracing::info!(
                    dxil = %dxc.display(),
                    dxil_version = ?bundle.dxil_version,
                    dxcompiler_version = ?bundle.dxcompiler_version,
                    "DXC bundle detected"
                );
            }
        }
        if crate::inplace::probe_level() > 0 {
            let _ = crate::inplace::startup_private_heap_probe(&device);
        }
        tracing::info!("host D3D12 device ready");
        Ok(Host {
            device,
            _factory,
            queue,
            copy_queue,
            copy_submit_lock: Mutex::new(()),
            fence,
            submitted: Mutex::new(0),
            event,
            rtvs,
            rtv_size,
            dsvs,
            dsv_size,
            next_dsv: AtomicU32::new(0),
            messages,
            next_rtv: AtomicU32::new(0),
            presenter: Mutex::new(None),
            adapter,
            intel_ext,
            vendor_id,
            device_id,
            gpu_upload_native,
            warp: warp.is_some(),
            render_pass_tier,
        })
    }
}

/// DXGI may return hardware for `EnumWarpAdapter` (notably under Proton).
/// Reject it before creating a device in diagnostics' software-only mode.
pub(crate) fn warp_adapter() -> windows::core::Result<IDXGIAdapter> {
    // SAFETY: plain DXGI adapter queries.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
        let adapter: IDXGIAdapter = factory.EnumWarpAdapter()?;
        let desc = adapter.cast::<IDXGIAdapter1>()?.GetDesc1()?;
        if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
            tracing::warn!(
                vendor = format_args!("{:#x}", desc.VendorId),
                flags = format_args!("{:#x}", desc.Flags),
                "DXGI did not identify the WARP adapter as software; refusing device"
            );
            return Err(windows::core::Error::from_hresult(
                windows::Win32::Foundation::E_FAIL,
            ));
        }
        Ok(adapter)
    }
}

fn fence_wait_outcome(
    status: WAIT_EVENT,
    target: u64,
    progress: impl FnOnce() -> windows::core::Result<u64>,
) -> windows::core::Result<Option<u64>> {
    let wait_error = (status == WAIT_FAILED).then(windows::core::Error::from_thread);
    let completed = progress()?;
    if completed == u64::MAX {
        return Err(windows::core::Error::from_hresult(DXGI_ERROR_DEVICE_REMOVED));
    }
    match status {
        WAIT_OBJECT_0 if completed >= target => Ok(None),
        WAIT_TIMEOUT => Ok(Some(completed)),
        WAIT_FAILED => Err(wait_error.unwrap()),
        _ => Err(windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL)),
    }
}

#[cfg(test)]
mod tests {
    use super::{BUFFER_READ, BUFFER_WRITE, BufferStates};

    #[test]
    fn fence_wait_requires_a_confirmed_target() {
        use super::*;
        use windows::Win32::Foundation::E_HANDLE;

        // SAFETY: deliberately pass an invalid handle to exercise WAIT_FAILED.
        let failed = unsafe { WaitForSingleObject(HANDLE::default(), 0) };
        assert_eq!(
            fence_wait_outcome(failed, 7, || Ok(7)).unwrap_err().code(),
            E_HANDLE
        );
        assert_eq!(fence_wait_outcome(WAIT_TIMEOUT, 7, || Ok(6)).unwrap(), Some(6));
        assert!(fence_wait_outcome(WAIT_OBJECT_0, 7, || Ok(6)).is_err());
        assert_eq!(fence_wait_outcome(WAIT_OBJECT_0, 7, || Ok(7)).unwrap(), None);
        assert_eq!(
            fence_wait_outcome(WAIT_OBJECT_0, 7, || Ok(u64::MAX)).unwrap_err().code(),
            DXGI_ERROR_DEVICE_REMOVED
        );
    }

    #[test]
    fn buffer_states_transition_between_writes_and_reads() {
        let mut s = BufferStates::default();
        // First uses: the prelude's.
        assert_eq!(s.update(1, 'a', BUFFER_WRITE), None);
        assert_eq!(s.update(2, 'b', BUFFER_READ), None);
        assert_eq!(s.update(1, 'a', BUFFER_WRITE), None);
        s.next_command();
        assert_eq!(s.update(1, 'a', BUFFER_READ), Some(BUFFER_WRITE));
        assert_eq!(s.update(1, 'a', BUFFER_READ), None);
        s.next_command();
        assert_eq!(s.update(1, 'a', BUFFER_WRITE), Some(BUFFER_READ));
        let sorted = |mut v: Vec<(char, u32)>| {
            v.sort_unstable();
            v
        };
        let firsts = sorted(s.firsts().map(|(r, f)| (*r, f)).collect());
        assert_eq!(firsts, [('a', BUFFER_WRITE), ('b', BUFFER_READ)]);
        let lasts = sorted(s.lasts().map(|(r, l)| (*r, l)).collect());
        assert_eq!(lasts, [('a', BUFFER_WRITE), ('b', BUFFER_READ)]);
        s.clear();
        assert_eq!(s.firsts().count(), 0);
    }

    /// One command that writes a copy and reads it: the write state wins
    /// whichever is bound first; the next command reads again.
    #[test]
    fn buffer_states_keep_a_command_writing() {
        let mut s = BufferStates::default();
        s.next_command();
        assert_eq!(s.update(1, 'a', BUFFER_WRITE), None);
        assert_eq!(s.update(1, 'a', BUFFER_READ), None);
        s.next_command();
        assert_eq!(s.update(1, 'a', BUFFER_READ), Some(BUFFER_WRITE));
        assert_eq!(s.update(1, 'a', BUFFER_WRITE), Some(BUFFER_READ));
        assert_eq!(s.update(1, 'a', BUFFER_READ), None);
        s.next_command();
        assert_eq!(s.update(1, 'a', BUFFER_READ), Some(BUFFER_WRITE));
        let lasts: Vec<_> = s.lasts().map(|(r, l)| (*r, l)).collect();
        assert_eq!(lasts, [('a', BUFFER_READ)]);
    }

    #[test]
    fn buffer_states_pending_barrier_batching_and_coalescing() {
        const COPY_DEST: u32 = 0x400;
        let mut s = BufferStates::default();
        // First uses belong to prelude (no pending barrier queued).
        assert!(s.queue_transition(1, 'a', BUFFER_READ).is_none());
        assert!(s.queue_transition(2, 'b', BUFFER_WRITE).is_none());
        assert!(s.take_pending_barriers().is_empty());

        // Same command `A -> B` + `B -> C` coalesces to `A -> C`.
        s.next_command();
        assert!(s.queue_transition(1, 'a', COPY_DEST).is_none());
        assert!(s.queue_transition(1, 'a', BUFFER_WRITE).is_none());
        assert_eq!(
            s.take_pending_barriers(),
            vec![('a', BUFFER_READ, BUFFER_WRITE)]
        );

        // Same command `A -> B` + `B -> A` drops the no-op transition completely.
        s.next_command();
        assert!(s.queue_transition(1, 'a', COPY_DEST).is_none());
        assert!(s.queue_transition(1, 'a', BUFFER_WRITE).is_none());
        assert!(s.take_pending_barriers().is_empty());

        // Cross-command transitions for the SAME buffer flush the earlier command's pending batch!
        s.next_command();
        assert!(s.queue_transition(1, 'a', BUFFER_READ).is_none());
        assert!(s.queue_transition(2, 'b', BUFFER_READ).is_none());
        s.next_command();
        let flushed = s.queue_transition(1, 'a', BUFFER_WRITE);
        assert_eq!(
            flushed,
            Some(vec![
                ('a', BUFFER_WRITE, BUFFER_READ),
                ('b', BUFFER_WRITE, BUFFER_READ),
            ])
        );
        assert_eq!(
            s.take_pending_barriers(),
            vec![('a', BUFFER_READ, BUFFER_WRITE)]
        );
    }

    #[test]
    fn sparse_copies_preserve_islands_and_observe_remaps() {
        use windows_sys::Win32::System::Memory::*;
        const N: usize = 5 << 16;
        // SAFETY: we reserve a private region, commit selected pages inside it,
        // and only directly access the pages while they are writable.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), N, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            let mut expected = vec![0; N];
            for (offset, value) in [(0, 9), (2 << 16, 37), (N - 4096, 85)] {
                let at = base.add(offset);
                assert_eq!(VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE), at.cast());
                at.write_bytes(value, 4096);
                expected[offset..offset + 4096].fill(value);
            }
            for remap in [false, true] {
                if remap {
                    let mut old = 0;
                    assert_ne!(VirtualProtect(base.cast(), 4096, PAGE_NOACCESS, &mut old), 0);
                    expected[..4096].fill(0);
                    let at = base.add(1 << 16);
                    assert_eq!(VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE), at.cast());
                    at.write_bytes(0xc7, 4096);
                    expected[1 << 16..(1 << 16) + 4096].fill(0xc7);
                }
                let mut out = vec![0xee; N];
                super::copy_mapped(out.as_mut_ptr().add(27), base.add(27), N - 54, false);
                assert_eq!(out[27..N - 27], expected[27..N - 27]);
                assert!(out[..27].iter().chain(&out[N - 27..]).all(|&v| v == 0xee));
            }
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    use super::*;

    #[test]
    fn warp_adapter_accepts_only_software() {
        // This probes DXGI without creating a D3D12 device or running a title.
        // SAFETY: plain DXGI adapter queries.
        let raw = unsafe {
            let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            else {
                return;
            };
            factory.EnumWarpAdapter::<IDXGIAdapter>()
        };
        let Ok(raw) = raw else { return };
        // SAFETY: EnumWarpAdapter returns a DXGI adapter, which implements
        // IDXGIAdapter1; `raw` owns that interface.
        let desc = unsafe { raw.cast::<IDXGIAdapter1>().unwrap().GetDesc1().unwrap() };
        eprintln!(
            "EnumWarpAdapter: vendor={:#x}, flags={:#x}",
            desc.VendorId, desc.Flags
        );
        assert_eq!(
            warp_adapter().is_ok(),
            desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0,
        );
    }
}

/// A host command list and its allocator, always used together.
pub(crate) struct HostList {
    allocator: ID3D12CommandAllocator,
    pub(crate) list: ID3D12GraphicsCommandList,
    pub(crate) list4: Option<ID3D12GraphicsCommandList4>,
    render_pass: Mutex<render_pass::PassState>,
    render_pass_open: AtomicBool,
    has_pending_buffer_barriers: AtomicBool,
    has_pending_clears: AtomicBool,
    /// Work for submission time, in recorded order.
    deferred: Mutex<Deferred>,
    /// Refreshes of host copies still being found by `victory-aside`, and
    /// `(host_id, at)` where among the list's steps they belong ([`aside`]).
    coming: Mutex<Option<(u64, usize, std::sync::Arc<aside::Coming>)>>,
    /// The monotonic `HostHeap::id()` whose views shaders of this list pick,
    /// and the step index where the first submission of a frame receives them.
    picks: Mutex<Option<(u64, usize)>>,
    /// Upload memory for data the list's draws make (expanded vertices),
    /// reused after a reset.
    scratch: Mutex<Scratch>,
    /// Host texture states the list assumes, by host copy: at its start and
    /// at its end. Lists are recorded on many threads and run in submission
    /// order, so the transitions from a texture's real state are made at
    /// submission, in `prelude`. Holding the copies keeps every texture the
    /// list names alive until it is reset, even if the title releases the
    /// resource first.
    states: Mutex<States>,
    /// The states of the host copies of title memory the list uses.
    buffers: Mutex<BufferStates<ID3D12Resource>>,
    /// What the list does with depth textures that have a colour twin, by
    /// twin ([`TwinUse`]).
    twins: Mutex<crate::turbo::FastMap<usize, TwinUse>>,
    plane_bindings_dirty: AtomicBool,
    /// The pipelines the list binds, for reports of slow submissions.
    pipelines: Mutex<std::collections::BTreeSet<String>>,
    /// Allocation-free ring buffer of the last 32 high-level GPU commands
    /// recorded on this list; formatted only on 18 s hang / device removal.
    ops: Mutex<OpRing>,
    /// The work its indirect executions may still do (`indirect`): a
    /// shader-writable word, zeroed when the list is submitted.
    budget: OnceLock<Option<IndirectBudget>>,
    /// Device-local scratch buffer for legacy uncompacted indirect arguments (`indirect`),
    /// grown to the largest indirect execution recorded on the list.
    indirect_args: Mutex<Option<(ID3D12Resource, u64)>>,
    /// Device-local scratch buffers for ordered indirect stream compaction & batching.
    pub(crate) compaction: Mutex<crate::indirect::CompactionScratch>,
    /// Reusable intermediate `DEFAULT` buffer for same-resource GPU `place_copy`
    /// self-copies: `(buffer, capacity, used_in_current_recording)`.
    place_between: Mutex<Option<(ID3D12Resource, u64, bool)>>,
    /// Fast atomic guard for `HostList::place_cbv`: true once a `place_copy`
    /// has recorded a GPU buffer copy on this list.
    has_placed_writes: AtomicBool,
    /// Fast atomic guard for `HostList::twins_written`: true once any depth
    /// twin entry has been recorded on this list.
    has_twins: AtomicBool,
    /// Monotonic counter bumped whenever any texture state changes on this list
    /// (`HostList::transition` / `HostList::settle` / `reset`), so `draw::State`
    /// never skips render-target transitions after a mid-bind texture transition.
    texture_state_epoch: std::sync::atomic::AtomicU64,
    /// Counts the list in [`ALIVE`] while it lives.
    _alive: Counted,
    /// The texts of the markers `note_op` set, in order (for device-removed
    /// data without marker texts), with the host GPU range a copy reads.
    #[cfg(feature = "diagnostics")]
    notes: Mutex<Vec<Note>>,
    /// Lightweight command markers in release builds (`VICTORY_DRED_MARKERS`),
    /// paired with `D3D12_AUTO_BREADCRUMB_OP_SETMARKER` when DRED reports a TDR.
    #[cfg(not(feature = "diagnostics"))]
    dred_markers: Mutex<Vec<String>>,
    /// Live GPU progress breadcrumb via `ID3D12GraphicsCommandList2::WriteBufferImmediate`
    /// into a persistently mapped `READBACK` buffer: lets the 18 s pre-watchdog dump identify
    /// the exact hanging shader/command even when the title's watchdog fires before Windows TDR
    /// (where DRED returns `0x887A0022`).
    #[cfg(not(feature = "diagnostics"))]
    live_bc: OnceLock<Option<LiveBreadcrumb>>,
    /// Monotonic generation stamped into `live_bc` on marker #1 of each reset cycle.
    #[cfg(not(feature = "diagnostics"))]
    bc_gen: AtomicU32,
    /// Texture `(host_copy_key, real_before_prelude, first_in_list, last_in_list)`
    /// captured in `prelude()` when `VICTORY_DRED_MARKERS` is on, formatted only
    /// on 18 s hang / device removal.
    #[cfg(not(feature = "diagnostics"))]
    prelude_moves: Mutex<Vec<(usize, u32, u32, u32)>>,
    /// With `VICTORY_GPU_TIMING`: a GPU timestamp before each noted command
    /// and at the end, and where they are read back.
    #[cfg(feature = "diagnostics")]
    stamps: OnceLock<Option<(ID3D12QueryHeap, ID3D12Resource)>>,
    /// Lightweight per-command GPU timestamps for sampled/continuous `[GPU]` Top-10 profiling.
    prof_stamps: OnceLock<Option<(ID3D12QueryHeap, ID3D12Resource)>>,
    prof_events: Mutex<ProfEvents>,
    #[cfg(test)]
    reset_count: AtomicU32,
}

const PROF_STAMPS: u16 = 8192;

#[derive(Default)]
struct ProfEvents {
    frame: u64,
    next_slot: u16,
    entries: Vec<(u16, u16, crate::profiler::GpuOpKey)>,
}

struct IndirectBudget {
    _buffer: ID3D12Resource,
    data: usize,
    gpu: u64,
}

static IDLE_BUDGETS: Mutex<Vec<IndirectBudget>> = Mutex::new(Vec::new());

impl Drop for HostList {
    fn drop(&mut self) {
        self.harvest_prof_stamps();
    }
}

/// Persistently mapped 16-byte `READBACK` buffer written directly by the GPU via
/// `WriteBufferImmediate` (`[0]=started_seq`, `[1]=finished_seq`, `[2]=list_gen`).
#[cfg(not(feature = "diagnostics"))]
struct LiveBreadcrumb {
    buf: ID3D12Resource,
    gpu_va: u64,
    mapped: *const u32,
    list2: ID3D12GraphicsCommandList2,
}

// SAFETY: `mapped` points into `buf` (persistently mapped D3D12 `READBACK` heap kept alive
// until `Drop`), and CPU accesses are volatile 32-bit reads during hang dumps.
#[cfg(not(feature = "diagnostics"))]
unsafe impl Send for LiveBreadcrumb {}
#[cfg(not(feature = "diagnostics"))]
unsafe impl Sync for LiveBreadcrumb {}

#[cfg(not(feature = "diagnostics"))]
impl Drop for LiveBreadcrumb {
    fn drop(&mut self) {
        // SAFETY: `buf` was mapped with subresource 0 and `None` range on creation.
        unsafe { self.buf.Unmap(0, None) };
    }
}

#[cfg(not(feature = "diagnostics"))]
impl LiveBreadcrumb {
    fn create(device: &ID3D12Device, list: &ID3D12GraphicsCommandList) -> Option<Self> {
        let list2: ID3D12GraphicsCommandList2 = list.cast().ok()?;
        let readback = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 256,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buf: Option<ID3D12Resource> = None;
        // SAFETY: creating a 256-byte READBACK buffer in permanent COPY_DEST state and mapping it.
        unsafe {
            device
                .CreateCommittedResource(
                    &readback,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut buf,
                )
                .ok()?;
            let buf = buf?;
            let gpu_va = buf.GetGPUVirtualAddress();
            let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
            buf.Map(0, None, Some(&mut ptr)).ok()?;
            if ptr.is_null() {
                buf.Unmap(0, None);
                return None;
            }
            Some(Self {
                buf,
                gpu_va,
                mapped: ptr.cast::<u32>(),
                list2,
            })
        }
    }

    fn write(&self, params: &[D3D12_WRITEBUFFERIMMEDIATE_PARAMETER], modes: &[D3D12_WRITEBUFFERIMMEDIATE_MODE]) {
        debug_assert_eq!(params.len(), modes.len());
        // SAFETY: open command list (`list2`) and valid `COPY_DEST` READBACK buffer virtual addresses.
        unsafe {
            self.list2
                .WriteBufferImmediate(params.len() as u32, params.as_ptr(), Some(modes.as_ptr()));
        }
    }

    /// Reads `(started_seq, finished_seq, gpu_gen)` directly from the persistently mapped buffer.
    fn read(&self) -> (u32, u32, u32) {
        // SAFETY: 256-byte persistently mapped READBACK buffer holds at least 64 u32 slots.
        unsafe {
            (
                std::ptr::read_volatile(self.mapped),
                std::ptr::read_volatile(self.mapped.add(1)),
                std::ptr::read_volatile(self.mapped.add(2)),
            )
        }
    }
}

/// Compact, allocation-free GPU command record stored per [`HostList`] and
/// formatted only if a submission stalls for 18 s or removes the device.
#[derive(Clone, Copy)]
pub(crate) enum ListOp {
    Pipeline {
        len: u8,
        name: [u8; 56],
    },
    CopyTex {
        dst_fmt: u32,
        src_fmt: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        buffered: bool,
        footprint: bool,
    },
    CopyRes {
        dst_fmt: u32,
        src_fmt: u32,
        w: u32,
        h: u32,
    },
    Resolve {
        dst_fmt: u32,
        src_fmt: u32,
        fmt: u32,
        w: u32,
        h: u32,
    },
    ClearRtv {
        rects: u32,
    },
    ClearDsv {
        flags: u32,
        rects: u32,
    },
    ExecuteIndirect {
        kind: u32,
        max: u32,
        compacted: bool,
        split: bool,
    },
    Dispatch {
        x: u32,
        y: u32,
        z: u32,
    },
}

impl ListOp {
    fn pipeline(s: &str) -> Self {
        let mut name = [0u8; 56];
        let bytes = s.as_bytes();
        let len = bytes.len().min(name.len());
        name[..len].copy_from_slice(&bytes[..len]);
        Self::Pipeline {
            len: len as u8,
            name,
        }
    }

    fn format(&self) -> String {
        match *self {
            Self::Pipeline { len, name } => {
                let s = std::str::from_utf8(&name[..usize::from(len)]).unwrap_or("?");
                format!("pso:{s}")
            }
            Self::CopyTex {
                dst_fmt,
                src_fmt,
                x,
                y,
                w,
                h,
                buffered,
                footprint,
            } => format!(
                "copy_tex(f{src_fmt}->f{dst_fmt} {w}x{h}@{x},{y}{}{})",
                if footprint { " fp" } else { "" },
                if buffered { " buf" } else { "" },
            ),
            Self::CopyRes {
                dst_fmt,
                src_fmt,
                w,
                h,
            } => format!("copy_res(f{src_fmt}->f{dst_fmt} {w}x{h})"),
            Self::Resolve {
                dst_fmt,
                src_fmt,
                fmt,
                w,
                h,
            } => format!("resolve(f{src_fmt}->f{dst_fmt} as f{fmt} {w}x{h})"),
            Self::ClearRtv { rects } => format!("clear_rtv(rects={rects})"),
            Self::ClearDsv { flags, rects } => format!("clear_dsv(flags={flags} rects={rects})"),
            Self::ExecuteIndirect {
                kind,
                max,
                compacted,
                split,
            } => format!(
                "exec_ind(k={kind} max={max}{}{})",
                if compacted { " cmp" } else { "" },
                if split { " split" } else { "" },
            ),
            Self::Dispatch { x, y, z } => format!("dispatch({x}x{y}x{z})"),
        }
    }
}

const OP_RING_CAP: usize = 32;

struct OpRing {
    ring: [Option<ListOp>; OP_RING_CAP],
    next: usize,
    total: u64,
}

impl Default for OpRing {
    fn default() -> Self {
        Self {
            ring: [None; OP_RING_CAP],
            next: 0,
            total: 0,
        }
    }
}

impl OpRing {
    fn push(&mut self, op: ListOp) {
        self.ring[self.next] = Some(op);
        self.next = (self.next + 1) % OP_RING_CAP;
        self.total = self.total.saturating_add(1);
    }

    fn clear(&mut self) {
        self.ring = [None; OP_RING_CAP];
        self.next = 0;
        self.total = 0;
    }

    fn dump(&self) -> Vec<String> {
        let mut out = Vec::new();
        for offset in 0..OP_RING_CAP {
            let idx = (self.next + offset) % OP_RING_CAP;
            if let Some(op) = self.ring[idx] {
                out.push(op.format());
            }
        }
        out
    }
}

/// A list's prelude: an allocator and a closed list.
type Prelude = (ID3D12CommandAllocator, ID3D12GraphicsCommandList);

struct IdlePrelude(Prelude);
// SAFETY: D3D12 command allocators and command lists are thread-safe to transfer once retired.
unsafe impl Send for IdlePrelude {}

struct PooledPrelude(Option<Prelude>);
impl Drop for PooledPrelude {
    fn drop(&mut self) {
        if let Some(prelude) = self.0.take() {
            give_prelude(prelude);
        }
    }
}

/// Shared pool of idle preludes reused across submissions, capped at [`MAX_PRELUDES`].
static PRELUDES: Mutex<Vec<IdlePrelude>> = Mutex::new(Vec::new());

/// Cap on idle preludes kept alive (`256` default, `128` on <=16 GB RAM,
/// override via `VICTORY_MAX_PRELUDES`).
const MAX_PRELUDES: usize = 256;

fn max_preludes() -> usize {
    static MAX: OnceLock<usize> = OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("VICTORY_MAX_PRELUDES")
            .ok()
            .and_then(|v| {
                let t = v.trim();
                if t.is_empty() || t.eq_ignore_ascii_case("auto") {
                    None
                } else {
                    t.parse::<usize>().ok()
                }
            })
            .map(|n| n.clamp(1, 1024))
            .unwrap_or_else(|| {
                if crate::residency::tight_host_ram() {
                    64
                } else {
                    MAX_PRELUDES
                }
            })
    })
}

fn take_prelude() -> Option<Prelude> {
    let idle = PRELUDES.lock().unwrap_or_else(|e| e.into_inner()).pop();
    idle.map(|IdlePrelude(prelude)| prelude).or_else(|| {
        let created = host().and_then(|h| h.make_prelude());
        if created.is_some() {
            crate::profiler::add(crate::profiler::Metric::PreludeCreated, 1);
        }
        created
    })
}

fn give_prelude(prelude: Prelude) {
    let mut idle = PRELUDES.lock().unwrap_or_else(|e| e.into_inner());
    if idle.len() < max_preludes() {
        idle.push(IdlePrelude(prelude));
    }
}

fn trim_preludes_to(keep: usize) {
    let gone: Vec<IdlePrelude> = {
        let mut idle = PRELUDES.lock().unwrap_or_else(|e| e.into_inner());
        let keep = idle.len().min(keep);
        idle.split_off(keep)
    };
    drop(gone);
}

/// Timestamps per list (diagnostics); commands past them are not timed.
#[cfg(feature = "diagnostics")]
const STAMPS: u32 = 4096;

/// A marker's text and the host range its command reads (diagnostics).
#[cfg(feature = "diagnostics")]
type Note = (String, Option<(u64, u64)>);

type States = crate::turbo::FastMap<
    usize,
    (u32, u32, std::sync::Arc<crate::resource::HostTexture>),
>;

/// Every read of a host copy of title memory (vertex, index, constant and
/// shader-resource data, indirect counts, the argument clamp's sources).
pub(crate) const BUFFER_READ: u32 = D3D12_RESOURCE_STATE_GENERIC_READ.0 as u32;
/// Shader writes to a host copy of title memory.
pub(crate) const BUFFER_WRITE: u32 = D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32;

/// The states of the host copies of title memory (buffers) one list uses,
/// by copy: the state it starts in and the one it is in now (upstream
/// VIctory #334). A buffer is in the common state between lists: the
/// list's prelude moves it to its first state and the list moves it back
/// before it closes. A buffer a shader writes and a later command reads
/// (the meshlet cull's arguments and counts, vertices) is transitioned in
/// between; the implicit promotion from common it relied on allows either
/// use in a list, not both.
///
/// Within one command (a draw, a dispatch, the argument clamp) the write
/// state wins: a copy one command both writes and reads (one host copy
/// backs most of the title's buffers) stays writable, whatever order the
/// command's views are bound in.
///
/// shortcut: buffers read only through directly indexed heaps are not
/// tracked, and a command that both writes a buffer and reads it as
/// vertices, indices or counts reads them in the write state.
static BUFFER_BARRIERS_QUEUED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static BUFFER_BARRIERS_COALESCED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static BUFFER_BARRIER_BATCHES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static BUFFER_BARRIERS_EMITTED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

fn batch_buffer_barriers_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_BATCH_BUFFER_BARRIERS").is_none_or(|v| v != "0")
    })
}

fn log_buffer_barrier_telemetry(logged_frames: f64) {
    let queued = BUFFER_BARRIERS_QUEUED.swap(0, Ordering::Relaxed);
    let coalesced = BUFFER_BARRIERS_COALESCED.swap(0, Ordering::Relaxed);
    let batches = BUFFER_BARRIER_BATCHES.swap(0, Ordering::Relaxed);
    let emitted = BUFFER_BARRIERS_EMITTED.swap(0, Ordering::Relaxed);
    if queued + batches + emitted > 0 {
        let frames = logged_frames.max(1.0);
        tracing::info!(
            "buffer_barriers (batch={}): queued={:.1}/f coalesced={:.1}/f batches={:.1}/f emitted={:.1}/f",
            batch_buffer_barriers_enabled(),
            queued as f64 / frames,
            coalesced as f64 / frames,
            batches as f64 / frames,
            emitted as f64 / frames,
        );
    }
}

pub(crate) struct BufferStates<R> {
    /// First state, current state, the command that last wrote it, whether
    /// an intra-list transition was recorded, and the resource.
    by_copy: crate::turbo::FastMap<usize, (u32, u32, Option<u64>, bool, R)>,
    command: u64,
    /// Queued buffer transitions `(copy, resource, before, after, command)`
    /// awaiting a batched `ResourceBarrier` flush.
    pending_barriers: Vec<(usize, R, u32, u32, u64)>,
}

impl<R> Default for BufferStates<R> {
    fn default() -> Self {
        BufferStates {
            by_copy: crate::turbo::FastMap::default(),
            command: 0,
            pending_barriers: Vec::new(),
        }
    }
}

impl<R> BufferStates<R> {
    /// Uses from here on belong to the next command.
    pub(crate) fn next_command(&mut self) {
        self.command += 1;
    }

    /// The list uses `copy` (`resource`) in `wanted`: the state it leaves,
    /// if a transition must be recorded now. A first use records nothing:
    /// the prelude moves the buffer there if needed.
    pub(crate) fn update(&mut self, copy: usize, resource: R, wanted: u32) -> Option<u32> {
        let command = self.command;
        let wrote = (wanted == BUFFER_WRITE).then_some(command);
        match self.by_copy.entry(copy) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((wanted, wanted, wrote, false, resource));
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let e = o.get_mut();
                if wrote.is_some() {
                    e.2 = wrote;
                } else if e.2 == Some(command) {
                    return None;
                }
                let before = std::mem::replace(&mut e.1, wanted);
                if before != wanted {
                    e.3 = true;
                    Some(before)
                } else {
                    None
                }
            }
        }
    }

    /// Updates `copy` to `wanted` and queues any transition into `pending_barriers`,
    /// coalescing consecutive transitions of the same buffer within the same `command`.
    /// Returns `Some(flushed)` when a different `command` already queued a transition
    /// for `copy` so the caller flushes prior pending barriers first.
    pub(crate) fn queue_transition(
        &mut self,
        copy: usize,
        resource: R,
        wanted: u32,
    ) -> Option<Vec<(R, u32, u32)>>
    where
        R: Clone,
    {
        let command = self.command;
        let wrote = (wanted == BUFFER_WRITE).then_some(command);
        let before = match self.by_copy.entry(copy) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((wanted, wanted, wrote, false, resource));
                return None;
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let e = o.get_mut();
                if wrote.is_some() {
                    e.2 = wrote;
                } else if e.2 == Some(command) {
                    return None;
                }
                let before = std::mem::replace(&mut e.1, wanted);
                if before == wanted {
                    return None;
                }
                e.3 = true;
                before
            }
        };
        if let Some(idx) = self.pending_barriers.iter().position(|(k, _, _, _, _)| *k == copy) {
            if self.pending_barriers[idx].4 == command {
                self.pending_barriers[idx].3 = wanted;
                if self.pending_barriers[idx].2 == wanted {
                    self.pending_barriers.remove(idx);
                }
                return None;
            }
            let flushed = self.take_pending_barriers();
            self.pending_barriers.push((copy, resource, before, wanted, command));
            return Some(flushed);
        }
        self.pending_barriers.push((copy, resource, before, wanted, command));
        None
    }

    pub(crate) fn take_pending_barriers(&mut self) -> Vec<(R, u32, u32)> {
        self.pending_barriers
            .drain(..)
            .map(|(_, r, before, after, _)| (r, before, after))
            .collect()
    }

    /// The prelude's entries: `(key, resource, first_state, had_internal_transition)`.
    pub(crate) fn first_entries(&self) -> impl Iterator<Item = (usize, &R, u32, bool)> {
        self.by_copy
            .iter()
            .map(|(&k, (first, _, _, transitioned, r))| (k, r, *first, *transitioned))
    }

    /// The prelude's transitions: each buffer and its first state (used by unit tests).
    #[cfg(test)]
    pub(crate) fn firsts(&self) -> impl Iterator<Item = (&R, u32)> {
        self.by_copy.values().map(|(first, _, _, _, r)| (r, *first))
    }

    /// The list's closing entries: each buffer and its last state.
    pub(crate) fn lasts(&self) -> impl Iterator<Item = (&R, u32)> {
        self.by_copy.values().map(|(_, last, _, _, r)| (r, *last))
    }

    pub(crate) fn clear(&mut self) {
        self.pending_barriers.clear();
        crate::kept::clear_table(&mut self.by_copy);
    }
}

/// What a list does with a depth texture that has a colour twin
/// ([`crate::resource::Twin`]). Lists are recorded on many threads and run
/// in submission order, so a list cannot know which side an earlier list
/// leaves behind: it notes which sides it uses as it finds them, and its
/// prelude copies one side into the other at submission if that side is
/// behind then. From its first use of a side on, the list knows.
struct TwinUse {
    /// The depth texture (the title resource's host copy) and its twin.
    depth: std::sync::Arc<crate::resource::HostTexture>,
    twin: std::sync::Arc<crate::resource::Twin>,
    /// The sides (depth texture, twin) the list uses as it finds them.
    needs: [bool; 2],
    /// Whether each side lacks what the other was written last, where the
    /// list is now; `None`: as the list found it.
    behind: [Option<bool>; 2],
    /// The draw or dispatch being prepared writes the twin.
    writing: bool,
}

/// The pass that draws the twin of a depth plane into the plane: one
/// triangle over each mip of each slice, its pixel shader writing the
/// twin's texel as the depth, with the depth test "always" and no stencil
/// (the stencil plane is copied through a buffer and not touched here).
///
/// A 16-bit twin holds whole steps of 1/65535, and the depth written is
/// the step times the float nearest 1/65535 (0x37800080). That is how
/// The title's tiled lighting computes the depth of the
/// rectangles it then draws with the test "equal", one class of materials
/// a draw (all six of its vertex shaders multiply the class number by that
/// constant), so the pass and the draw give the host the same float, and
/// the host turns the same float into the same 24 bits. The step divided
/// by 65535 is another float for 512 of the 65,536 steps (none under 257),
/// and lands in another 24-bit step for 127 of them (none under 385).
const PLANE_CORNERS: &str = r#"
float4 corner(uint i : SV_VertexID) : SV_Position {
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
}
"#;
const PLANE_STEPS: &str = r#"
#define RS "DescriptorTable(SRV(t0), visibility = SHADER_VISIBILITY_PIXEL)"
Texture2DArray<uint> twin : register(t0);
[RootSignature(RS)]
float plane(float4 p : SV_Position) : SV_Depth {
    return float(twin.Load(int4(int2(p.xy), 0, 0))) * asfloat(0x37800080);
}
"#;
const PLANE_FLOATS: &str = r#"
#define RS "DescriptorTable(SRV(t0), visibility = SHADER_VISIBILITY_PIXEL)"
Texture2DArray<float> twin : register(t0);
[RootSignature(RS)]
float plane(float4 p : SV_Position) : SV_Depth {
    return twin.Load(int4(int2(p.xy), 0, 0));
}
"#;

/// Views of twins the pass reads, in a heap of ours used as a ring.
/// shortcut: a view must last until its list has run; with one or two
/// passes a frame the ring is far from coming round.
const PLANE_VIEWS: u32 = 256;

/// What the pass draws with: the heap of its views of twins, and per kind
/// of twin (16-bit steps or floats) and depth format the root signature
/// and pipeline, made when first needed (`None`: the host refused).
struct PlanePass {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
    made: Mutex<Vec<(bool, i32, Option<PlanePipeline>)>>,
}

/// The pass's root signature and pipeline for one kind of twin and one
/// depth format.
type PlanePipeline = (ID3D12RootSignature, ID3D12PipelineState);

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for PlanePass {}
// SAFETY: as above.
unsafe impl Sync for PlanePass {}

fn plane_pass() -> Option<&'static PlanePass> {
    static PASS: OnceLock<Option<PlanePass>> = OnceLock::new();
    PASS.get_or_init(PlanePass::new).as_ref()
}

impl PlanePass {
    /// A pass's heap of views, with no pipeline made yet.
    fn new() -> Option<Self> {
        let host = host()?;
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: plain heap creation and queries.
        unsafe {
            let views: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: PLANE_VIEWS,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .ok()?;
            Some(PlanePass {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: host.device.GetDescriptorHandleIncrementSize(kind),
                views,
                next: AtomicU32::new(0),
                made: Mutex::default(),
            })
        }
    }
}

/// Compiles function `entry` of `source` for `target` with the system's
/// compiler, as the indirect-argument clamp is (`crate::indirect`).
pub(crate) fn compile(
    source: &str,
    entry: windows::core::PCSTR,
    target: windows::core::PCSTR,
) -> windows::core::Result<Vec<u8>> {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            windows::core::s!("victory"),
            None,
            None,
            entry,
            target,
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own bytes.
            let text = unsafe {
                std::slice::from_raw_parts(
                    errors.GetBufferPointer().cast::<u8>(),
                    errors.GetBufferSize(),
                )
            };
            tracing::warn!("a shader of ours: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: the blob's own bytes.
    let bytes = unsafe {
        std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize())
    };
    Ok(bytes.to_vec())
}

impl PlanePass {
    /// The root signature and pipeline for a twin of 16-bit steps (`steps`)
    /// or of floats and the depth format `format`.
    fn pipeline(&self, steps: bool, format: DXGI_FORMAT) -> Option<PlanePipeline> {
        self.made_with(steps, format, Self::make)
    }

    /// The pipeline `make` makes for (`steps`, `format`), made once (the
    /// present pass ([`record_layers`]) reads `steps` as "blended").
    fn made_with(
        &self,
        steps: bool,
        format: DXGI_FORMAT,
        make: fn(bool, DXGI_FORMAT) -> windows::core::Result<PlanePipeline>,
    ) -> Option<PlanePipeline> {
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, pipeline)) = made.iter().find(|m| (m.0, m.1) == (steps, format.0)) {
            return pipeline.clone();
        }
        let pipeline = match make(steps, format) {
            Ok(pipeline) => Some(pipeline),
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    steps,
                    format = format.0,
                    "no pipeline for a pass of ours (a depth plane from its twin, or present planes): what it draws stays as it is"
                );
                None
            }
        };
        made.push((steps, format.0, pipeline.clone()));
        pipeline
    }

    fn make(steps: bool, format: DXGI_FORMAT) -> windows::core::Result<PlanePipeline> {
        use windows::core::s;
        let device = &host().ok_or_else(windows::core::Error::empty)?.device;
        let vs = compile(PLANE_CORNERS, s!("corner"), s!("vs_5_1"))?;
        let source = if steps { PLANE_STEPS } else { PLANE_FLOATS };
        let ps = compile(source, s!("plane"), s!("ps_5_1"))?;
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        // SAFETY: the root signature is inside the pixel shader; the
        // description points at live data and never releases its pointer.
        unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &ps[..])?;
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // Every texel is written; stencil stays off.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                    DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                DSVFormat: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            let pipeline: ID3D12PipelineState = device.CreateGraphicsPipelineState(&desc)?;
            Ok((root, pipeline))
        }
    }
}

/// Records into `list` the pass that draws `plane`, the twin of the depth
/// plane of `depth`, into that plane: `depth` in the depth-write state,
/// `plane` readable by pixel shaders. The pass sets the list's descriptor
/// heap, graphics root signature, pipeline, depth target, viewport,
/// scissor and topology. The caller restores the bindings before title work.
fn record_plane_pass(
    owner: &HostList,
    depth: &ID3D12Resource,
    plane: &ID3D12Resource,
) -> bool {
    let (Some(host), Some(pass)) = (host(), plane_pass()) else {
        return false;
    };
    // SAFETY: live resources.
    let (of, twin) = unsafe { (depth.GetDesc(), plane.GetDesc()) };
    // An R16 typeless twin (53) holds steps, read as R16_UINT (57); an R32
    // typeless one floats, read as R32_FLOAT (41). The depth view names
    // the depth-stencil format of the texture's family (44: 45, 19: 20).
    let steps = twin.Format.0 == 53;
    let format = DXGI_FORMAT(match of.Format.0 {
        44 => 45,
        19 => 20,
        typed => typed,
    });
    let Some((root, pipeline)) = pass.pipeline(steps, format) else {
        return false;
    };
    let desc = D3D12_DESCRIPTOR_HEAP_DESC {
        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        NumDescriptors: u32::from(of.DepthOrArraySize) * u32::from(of.MipLevels),
        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        ..Default::default()
    };
    // SAFETY: a valid shader-visible heap description.
    let views: ID3D12DescriptorHeap = match unsafe { host.device.CreateDescriptorHeap(&desc) } {
        Ok(views) => views,
        Err(e) => fail(format_args!("no descriptor heap for a depth plane pass ({e})")),
    };
    owner.keep(&views);
    let list = &owner.list;
    // SAFETY: a live descriptor heap; the list retains it through execution.
    let (cpu, gpu) = unsafe {
        list.SetDescriptorHeaps(&[Some(views.clone())]);
        list.SetGraphicsRootSignature(&root);
        list.SetPipelineState(&pipeline);
        (views.GetCPUDescriptorHandleForHeapStart(), views.GetGPUDescriptorHandleForHeapStart())
    };
    for slice in 0..u32::from(of.DepthOrArraySize) {
        for mip in 0..u32::from(of.MipLevels) {
            let slot = slice * u32::from(of.MipLevels) + mip;
            let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT(if steps { 57 } else { 41 }),
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                        MostDetailedMip: mip,
                        MipLevels: 1,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                        ..Default::default()
                    },
                },
            };
            let target = D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_DSV {
                        MipSlice: mip,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                    },
                },
                ..Default::default()
            };
            let target = host.dsv(depth, Some(&target));
            let (width, height) = ((of.Width >> mip).max(1) as u32, (of.Height >> mip).max(1));
            let cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: cpu.ptr + (slot * pass.step) as usize,
            };
            let gpu = D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: gpu.ptr + u64::from(slot * pass.step),
            };
            // SAFETY: an open list; a slot of our heap; live resources and
            // objects (the pass's own live as long as the process).
            unsafe {
                host.device
                    .CreateShaderResourceView(plane, Some(&view), cpu);
                list.SetGraphicsRootDescriptorTable(0, gpu);
                list.OMSetRenderTargets(0, None, false, Some(&target));
                list.RSSetViewports(&[D3D12_VIEWPORT {
                    TopLeftX: 0.0,
                    TopLeftY: 0.0,
                    Width: width as f32,
                    Height: height as f32,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                }]);
                list.RSSetScissorRects(&[RECT {
                    left: 0,
                    top: 0,
                    right: width as i32,
                    bottom: height as i32,
                }]);
                list.IASetPrimitiveTopology(
                    windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4),
                );
                list.DrawInstanced(3, 1, 0, 0);
            }
            crate::resource::PLANES[0].fetch_add(1, Ordering::Relaxed);
        }
    }
    true
}

/// Records into `list` the copy of a depth texture into its colour twin
/// (`colour`) or of the twin into the depth texture, both already in their
/// copy states: whole textures of one size in one format family, which the
/// host copies as they are; or, for the twin of a stencil plane, that plane
/// alone, through the twin's buffer.
fn record_twin_copy(
    list: &ID3D12GraphicsCommandList,
    depth: &ID3D12Resource,
    twin: &crate::resource::Twin,
    colour: bool,
) {
    let (from, to) = if colour {
        (depth, &twin.colour.texture)
    } else {
        (&twin.colour.texture, depth)
    };
    crate::resource::TWINS[2 + usize::from(colour)].fetch_add(1, Ordering::Relaxed);
    // shortcut: the depth plane's twin is not given the plane (that is a
    // pass the other way: the plane read by a shader, the twin as its
    // target). The twin then lacks what draws and clears wrote to the
    // plane since shaders last wrote the twin. In the title
    // nothing writes that plane but the twin's pass (its 192 draws against
    // it only test, run 29), so the twin lacks nothing. Counted.
    if colour && twin.plane.is_some() {
        crate::resource::PLANES[1].fetch_add(1, Ordering::Relaxed);
    }
    let Some(through) = &twin.through else {
        // SAFETY: an open list and two live textures.
        unsafe { list.CopyResource(to, from) };
        return;
    };
    // A stencil plane and its twin: each mip and slice of the plane goes
    // into the buffer, laid out as the host lays the plane out for copies,
    // and from the buffer into the other texture, whole subresources both
    // times. In the depth texture the stencil plane's subresources follow
    // the depth plane's; the twin has the one plane.
    let Some(host) = host() else { return };
    // SAFETY: a live texture.
    let of = unsafe { depth.GetDesc() };
    let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
    let mut rows = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); planes as usize];
    // SAFETY: a plain query writing `planes` footprints.
    unsafe {
        host.device.GetCopyableFootprints(
            &of,
            planes,
            planes,
            0,
            Some(rows.as_mut_ptr()),
            None,
            None,
            None,
        );
    }
    let (first_from, first_to) = if colour { (planes, 0) } else { (0, planes) };
    let subresource = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index,
        },
    };
    let placed = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(through) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *row,
        },
    };
    let (source, dest) = (
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    // SAFETY: an open list and live resources; `through` starts in `COMMON`
    // (implicitly promoted to `COPY_DEST` on its first copy) and stays in
    // `COPY_DEST` across calls (write state persists across ExecuteCommandLists),
    // eliminating parasitic `-> COMMON` barriers.
    unsafe {
        for (i, row) in rows.iter().enumerate() {
            let index = first_from + i as u32;
            list.CopyTextureRegion(&placed(row), 0, 0, 0, &subresource(from, index), None);
        }
        list.ResourceBarrier(&[transition(through, dest, source)]);
        for (i, row) in rows.iter().enumerate() {
            let index = first_to + i as u32;
            list.CopyTextureRegion(&subresource(to, index), 0, 0, 0, &placed(row), None);
        }
        list.ResourceBarrier(&[transition(through, source, dest)]);
    }
}

/// Whether D3D12 DRED device-removed data is enabled (`VICTORY_D3D12_DRED=1`,
/// available in both `release` and `diagnostics` builds; off by default).
pub(crate) fn dred_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_D3D12_DRED").is_some_and(|v| v != "0"))
}

/// Whether lightweight release-build `SetMarker` breadcrumbs are recorded before
/// draws/dispatches (`VICTORY_DRED_MARKERS`: `"0"|"off"|"false"` disables;
/// defaults to [`dred_on`]).
#[cfg(not(feature = "diagnostics"))]
pub(crate) fn dred_markers_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_DRED_MARKERS") {
        Ok(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" => false,
            "1" | "on" | "true" => true,
            _ => dred_on(),
        },
        Err(_) => dred_on(),
    })
}

/// Indirect mesh dispatches since the last frame line: the largest group
/// count a record asked for, and the groups asked in all (from the lists'
/// budget buffers, a run late).
static MESH_GROUPS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether each list of a submission runs and is timed on its own, slow
/// ones logged with their commands (`VICTORY_GPU_TIMING`, diagnostics
/// builds; the commands are noted with `VICTORY_D3D12_DRED` on).
#[cfg(feature = "diagnostics")]
fn timing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GPU_TIMING").is_some())
}

/// Names a host object for the device-removed report, which names the
/// allocations a page fault hit (when DRED or Intel Breadcrumbs are enabled).
pub(crate) fn name(object: &impl Interface, text: impl FnOnce() -> String) {
    if (dred_on() || crate::igdext::breadcrumbs_requested())
        && let Ok(object) = object.cast::<ID3D12Object>()
    {
        // SAFETY: a plain call on a live object.
        let _ = unsafe { object.SetName(&windows::core::HSTRING::from(text())) };
    }
}

// ---------------------------------------------------------------------------
// World-entry individual command list submission guard (anti-TDR 0x887A0006)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WorldSubmitMode {
    Off,
    Auto,
    Always,
}

fn world_submit_mode() -> WorldSubmitMode {
    static MODE: OnceLock<WorldSubmitMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("VICTORY_WORLD_SINGLE_SUBMIT")
            .unwrap_or_else(|_| "auto".to_owned())
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "0" | "off" | "false" => WorldSubmitMode::Off,
            "1" | "always" | "force" => WorldSubmitMode::Always,
            _ => WorldSubmitMode::Auto,
        }
    })
}

fn world_warm_cooldown_ms() -> u64 {
    static MS: OnceLock<u64> = OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_WORLD_WARM_COOLDOWN_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(5000)
    })
}

fn world_entry_frames() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_WORLD_ENTRY_FRAMES")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(30)
    })
}

fn world_single_wait() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WORLD_SINGLE_WAIT").is_none_or(|v| v != "0"))
}

static WORLD_FRAMES_SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LAST_FRAME_DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LAST_SLOW_SUBMIT_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SINGLE_SUBMIT_ACTIVE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
static SINGLE_SUBMIT_GROUPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Pure state-machine evaluator for world-entry individual command list submission.
#[allow(clippy::too_many_arguments)]
fn world_single_submit_eval(
    mode: WorldSubmitMode,
    warming_recently: bool,
    making: u64,
    world_frames_seen: u64,
    entry_frame_budget: u64,
    list_count: usize,
    now: u64,
    last_slow_ms: u64,
    cooldown_ms: u64,
) -> Option<&'static str> {
    match mode {
        WorldSubmitMode::Off => None,
        WorldSubmitMode::Always => Some("always"),
        WorldSubmitMode::Auto => {
            let in_entry = world_frames_seen <= entry_frame_budget;
            if warming_recently && (in_entry || making >= 32) {
                Some("shader-warm-burst")
            } else if world_frames_seen == 0 && entry_frame_budget > 0 && list_count >= 8 {
                // First 3D world submission arrives before `PresentX` increments
                // `WORLD_FRAMES_SEEN` (menu frames submit 1-4 lists, 3D submits 8-29).
                Some("first-world-frame")
            } else if world_frames_seen > 0 && world_frames_seen <= entry_frame_budget {
                Some("world-entry-frames")
            } else if list_count > 4
                && last_slow_ms != 0
                && now.saturating_sub(last_slow_ms) <= cooldown_ms
            {
                Some("slow-submit-cooldown")
            } else {
                None
            }
        }
    }
}

/// Records the draw count of each presented frame (called from `queue::present`).
pub(crate) fn note_frame_presented(draws: u64) {
    LAST_FRAME_DRAWS.store(draws, Ordering::Relaxed);
    if draws >= 500 {
        let _ = WORLD_FRAMES_SEEN.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
            Some(v.saturating_add(1))
        });
    }
}

/// Last presented frame's draw count (used by XeSS-FG and XeLL to avoid interfering with load screens/menus).
#[cfg(feature = "xess")]
pub(crate) fn last_frame_draws() -> u64 {
    LAST_FRAME_DRAWS.load(Ordering::Relaxed)
}

/// True once at least one 3D world frame (`draws >= 500`) has been presented.
/// Used to drop pre-world target reserves in `resource::targets_room_kept()`
/// and to ensure `VICTORY_SKIP_INTRO` never touches in-world videos.
pub(crate) fn in_world() -> bool {
    WORLD_FRAMES_SEEN.load(Ordering::Relaxed) > 0
}

fn note_slow_gpu_submission(ms: u64) {
    if ms > 800 {
        LAST_SLOW_SUBMIT_MS.store(now_ms().max(1), Ordering::Relaxed);
    }
}

/// Returns `true` when command lists must be submitted individually to stay well below
/// the 2-second Windows WDDM TDR (`0x887A0006`) during world-entry or scene-skip bursts.
pub(crate) fn world_single_submit_active(list_count: usize) -> bool {
    let cooldown = world_warm_cooldown_ms();
    let now = now_ms();
    // When skipping a cutscene or entering a new zone with a warm `.pso` cache,
    // dozens of pipelines bind for the first time with `making == 0`. Arm the
    // single-submit cooldown BEFORE submitting the multi-list transition batch.
    let first_binds = crate::pipeline::take_first_binds();
    if first_binds >= 16 {
        LAST_SLOW_SUBMIT_MS.store(now.max(1), Ordering::Relaxed);
    }
    let making = crate::pipeline::making();
    let reason = world_single_submit_eval(
        world_submit_mode(),
        crate::pipeline::warming_recently(cooldown),
        making,
        WORLD_FRAMES_SEEN.load(Ordering::Relaxed),
        world_entry_frames(),
        list_count,
        now,
        LAST_SLOW_SUBMIT_MS.load(Ordering::Relaxed),
        cooldown,
    );
    let active = reason.is_some();
    let prev = SINGLE_SUBMIT_ACTIVE.swap(active, Ordering::Relaxed);
    if active && !prev {
        tracing::info!(
            reason = reason.unwrap_or("unknown"),
            world_frames = WORLD_FRAMES_SEEN.load(Ordering::Relaxed),
            lists = list_count,
            making,
            "world-entry single-list submission engaged (anti-TDR)"
        );
    } else if !active && prev {
        tracing::info!(
            groups = SINGLE_SUBMIT_GROUPS.load(Ordering::Relaxed),
            world_frames = WORLD_FRAMES_SEEN.load(Ordering::Relaxed),
            "world-entry single-list submission disengaged; steady-state batching active"
        );
    }
    active
}

#[cfg(test)]
mod world_submit_tests {
    use super::*;

    #[test]
    fn world_single_submit_state_machine_transitions() {
        assert_eq!(
            world_single_submit_eval(WorldSubmitMode::Off, true, 64, 1, 30, 29, 1000, 900, 5000),
            None
        );
        assert_eq!(
            world_single_submit_eval(WorldSubmitMode::Always, false, 0, 100, 30, 1, 99_999, 0, 5000),
            Some("always")
        );
        assert_eq!(
            world_single_submit_eval(WorldSubmitMode::Auto, true, 4, 0, 30, 1, 1000, 0, 5000),
            Some("shader-warm-burst")
        );
        // Steady-state small background compiles (making < 32) must not stall batching.
        assert_eq!(
            world_single_submit_eval(WorldSubmitMode::Auto, true, 6, 100, 30, 29, 10_000, 0, 5000),
            None
        );
        assert_eq!(
            world_single_submit_eval(WorldSubmitMode::Auto, true, 32, 100, 30, 29, 10_000, 0, 5000),
            Some("shader-warm-burst")
        );
        // Menu frames before 3D (1-4 lists) stay batched; first 3D frame (>=8 lists) engages!
        assert_eq!(
            world_single_submit_eval(WorldSubmitMode::Auto, false, 0, 0, 30, 2, 10_000, 0, 5000),
            None
        );
        assert_eq!(
            world_single_submit_eval(WorldSubmitMode::Auto, false, 0, 0, 30, 4, 10_000, 0, 5000),
            None
        );
        assert_eq!(
            world_single_submit_eval(WorldSubmitMode::Auto, false, 0, 0, 30, 8, 10_000, 0, 5000),
            Some("first-world-frame")
        );
        assert_eq!(
            world_single_submit_eval(WorldSubmitMode::Auto, false, 0, 15, 30, 2, 10_000, 0, 5000),
            Some("world-entry-frames")
        );
        assert_eq!(
            world_single_submit_eval(WorldSubmitMode::Auto, false, 0, 31, 30, 29, 20_000, 0, 5000),
            None
        );
        assert_eq!(
            world_single_submit_eval(WorldSubmitMode::Auto, false, 0, 50, 30, 4, 22_000, 20_000, 5000),
            None
        );
        assert_eq!(
            world_single_submit_eval(WorldSubmitMode::Auto, false, 0, 50, 30, 8, 22_000, 20_000, 5000),
            Some("slow-submit-cooldown")
        );
        assert_eq!(
            world_single_submit_eval(WorldSubmitMode::Auto, false, 0, 50, 30, 29, 26_000, 20_000, 5000),
            None
        );
    }

    #[test]
    fn op_ring_preserves_latest_entries_in_order() {
        let mut ring = OpRing::default();
        for i in 0..40u32 {
            ring.push(ListOp::ClearRtv { rects: i });
        }
        let dumped = ring.dump();
        assert_eq!(ring.total, 40);
        assert_eq!(dumped.len(), OP_RING_CAP);
        assert_eq!(dumped.first().map(String::as_str), Some("clear_rtv(rects=8)"));
        assert_eq!(dumped.last().map(String::as_str), Some("clear_rtv(rects=39)"));
        ring.clear();
        assert!(ring.dump().is_empty());
        assert_eq!(ring.total, 0);
    }
}

/// One in [`ALIVE`]`[0]` while it lives (a host list), and one in
/// [`LISTS`]`[3]` until it is first reset.
struct Counted {
    /// Not reset since it was made.
    fresh: std::sync::atomic::AtomicBool,
}

impl Counted {
    fn new() -> Counted {
        ALIVE[0].fetch_add(1, Ordering::Relaxed);
        LISTS[3].fetch_add(1, Ordering::Relaxed);
        Counted {
            fresh: std::sync::atomic::AtomicBool::new(true),
        }
    }

    /// The list is reset: it is in use.
    fn used(&self) {
        if self.fresh.swap(false, Ordering::Relaxed) {
            LISTS[3].fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        ALIVE[0].fetch_sub(1, Ordering::Relaxed);
        self.used();
    }
}

/// A strictly write-only chunk of GPU-visible memory for lists' scratch data
/// (CPU-Visible VRAM via `igdext64.dll` when ReBAR is active, else `CUSTOM`
/// `COMMON` when `VICTORY_CARD_STEPS` is active or `UPLOAD`).
struct Chunk {
    buffer: crate::igdext::WriteOnlyMappedBuffer,
    /// True when the backing buffer starts in `COMMON` and accepts GPU
    /// `CopyBufferRegion` (`COPY_DEST`) writes from `host/card_steps.rs`.
    gpu_writable: bool,
}

/// Upload chunks handed out front to back: the chunks (each with its
/// bytes), the one in use and the bytes used in it.
#[derive(Default)]
struct Scratch {
    chunks: Vec<(Chunk, u64)>,
    current: usize,
    used: u64,
}

impl Drop for Scratch {
    fn drop(&mut self) {
        give_chunks(std::mem::take(&mut self.chunks));
    }
}

const SCRATCH_CHUNK: u64 = 4 << 20;
/// A list's first chunk when the chunks are shared ([`scratch_pool`]): most
/// lists put a few constants or a rectangle's corners there, and every
/// list that did took 4 MiB of the PC's memory for it.
const SCRATCH_FIRST: u64 = 256 << 10;
/// The most bytes of chunks kept while no list holds them.
const SPARE_MOST: u64 = 128 << 20;

/// Whether lists share their scratch chunks: a list takes a chunk when it
/// first needs one, a small one first, and gives all of them back when it
/// is reset or dropped, for the next list.
/// `VICTORY_SCRATCH_POOL=0`: chunks of 4 MiB kept by their list, as before.
fn scratch_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SCRATCH_POOL").is_none_or(|v| v != "0"))
}

/// Things of some sizes that nothing holds now, kept for whoever next asks
/// for one of the same size.
struct Spare<T> {
    kept: Vec<(T, u64)>,
    bytes: u64,
}

impl<T> Spare<T> {
    const fn new() -> Self {
        Spare { kept: Vec::new(), bytes: 0 }
    }

    /// A kept thing of `size` bytes, the one given last.
    fn take(&mut self, size: u64) -> Option<T> {
        let at = self.kept.iter().rposition(|(_, s)| *s == size)?;
        self.bytes -= size;
        Some(self.kept.remove(at).0)
    }

    /// Keeps `thing` (`size` bytes) unless that takes the kept bytes past
    /// `most`: then it comes back.
    fn give(&mut self, thing: T, size: u64, most: u64) -> Option<T> {
        if self.bytes + size > most {
            return Some(thing);
        }
        self.bytes += size;
        self.kept.push((thing, size));
        None
    }

    /// Drops oldest spare entries until `self.bytes <= cap`.
    fn trim_to(&mut self, cap: u64) -> Vec<(T, u64)> {
        let mut dropped = Vec::new();
        while self.bytes > cap && !self.kept.is_empty() {
            let (thing, size) = self.kept.remove(0);
            self.bytes = self.bytes.saturating_sub(size);
            dropped.push((thing, size));
        }
        dropped
    }
    /// Drops entries not satisfying `keep`, returning them for outside-lock drop.
    fn drain_where(&mut self, mut drop_if: impl FnMut(&T) -> bool) -> Vec<(T, u64)> {
        let mut dropped = Vec::new();
        let mut i = 0;
        while i < self.kept.len() {
            if drop_if(&self.kept[i].0) {
                let (thing, size) = self.kept.swap_remove(i);
                self.bytes = self.bytes.saturating_sub(size);
                dropped.push((thing, size));
            } else {
                i += 1;
            }
        }
        dropped
    }
}

/// Scratch chunks no list holds.
static SPARE: Mutex<Spare<Chunk>> = Mutex::new(Spare::new());

/// System-RAM scratch chunk pool cap (`0` on critical commit, `16 MiB` under
/// host RAM pressure, `64 MiB` under VRAM-only pressure since system-RAM
/// chunks use 0 bytes of dedicated VRAM, `128 MiB` normally).
fn spare_chunk_cap_for(
    critical_commit: bool,
    pressured: bool,
    vram_critical: bool,
    vram_pressured: bool,
) -> u64 {
    if critical_commit {
        0
    } else if pressured {
        16 << 20
    } else if vram_critical || vram_pressured {
        64 << 20
    } else {
        SPARE_MOST
    }
}

fn spare_chunk_cap() -> u64 {
    spare_chunk_cap_for(
        crate::residency::critical_commit(),
        crate::residency::pressured(),
        crate::residency::vram_critical(),
        crate::residency::vram_pressured(),
    )
}

/// Trims spare scratch chunks under host RAM/commit or local VRAM pressure.
/// CPU-visible VRAM chunks are immediately evicted on VRAM pressure, while
/// system-RAM chunks retain a working pool to prevent per-frame WDDM
/// `CreateCommittedResource`/`Release` churn in `ReaperResetUs` and `batch_open`.
fn trim_spare_chunks() {
    let evict_vram = crate::residency::vram_pressured() || crate::residency::vram_critical();
    let cap = spare_chunk_cap();
    let mut dropped = if evict_vram {
        SPARE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain_where(|c| c.buffer.is_cpu_visible_vram())
    } else {
        Vec::new()
    };
    if cap < SPARE_MOST {
        dropped.extend(SPARE.lock().unwrap_or_else(|e| e.into_inner()).trim_to(cap));
    }
    if dropped.is_empty() {
        return;
    }
    let count = dropped.len() as u64;
    let bytes: u64 = dropped.iter().map(|(_, s)| *s).sum();
    ALIVE[1].fetch_sub(count, Ordering::Relaxed);
    ALIVE[2].fetch_sub(bytes, Ordering::Relaxed);
    ALIVE[3].fetch_sub(count, Ordering::Relaxed);
    ALIVE[4].fetch_sub(bytes, Ordering::Relaxed);
    drop(dropped);
}

fn trim_spare_chunks_to(cap: u64) {
    let dropped = SPARE.lock().unwrap_or_else(|e| e.into_inner()).trim_to(cap);
    if dropped.is_empty() {
        return;
    }
    let count = dropped.len() as u64;
    let bytes: u64 = dropped.iter().map(|(_, s)| *s).sum();
    ALIVE[1].fetch_sub(count, Ordering::Relaxed);
    ALIVE[2].fetch_sub(bytes, Ordering::Relaxed);
    ALIVE[3].fetch_sub(count, Ordering::Relaxed);
    ALIVE[4].fetch_sub(bytes, Ordering::Relaxed);
    drop(dropped);
}

/// A scratch chunk of `size` bytes: one kept ([`SPARE`]) or a new write-only one.
fn take_chunk(host: &Host, size: u64) -> Option<Chunk> {
    if scratch_pool()
        && let Some(chunk) = SPARE.lock().unwrap_or_else(|e| e.into_inner()).take(size)
    {
        ALIVE[3].fetch_sub(1, Ordering::Relaxed);
        ALIVE[4].fetch_sub(size, Ordering::Relaxed);
        ALIVE[5].fetch_add(1, Ordering::Relaxed);
        return Some(chunk);
    }
    let (buffer, gpu_writable) = host.scratch_gpu_buffer(size)?;
    name(buffer.resource(), || "list scratch".into());
    ALIVE[1].fetch_add(1, Ordering::Relaxed);
    ALIVE[2].fetch_add(size, Ordering::Relaxed);
    Some(Chunk { buffer, gpu_writable })
}

/// A list is done with `chunks` (it was reset after its submissions ran,
/// or dropped): kept for the next list, or freed past the spare cap.
fn give_chunks(chunks: Vec<(Chunk, u64)>) {
    if chunks.is_empty() {
        return;
    }
    let evict_vram = crate::residency::vram_pressured() || crate::residency::vram_critical();
    let cap = spare_chunk_cap();
    let mut freed = Vec::new();
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        for (chunk, size) in chunks {
            let allow_pool = scratch_pool() && !(evict_vram && chunk.buffer.is_cpu_visible_vram());
            let back = if allow_pool {
                spare.give(chunk, size, cap)
            } else {
                Some(chunk)
            };
            match back {
                None => {
                    ALIVE[3].fetch_add(1, Ordering::Relaxed);
                    ALIVE[4].fetch_add(size, Ordering::Relaxed);
                }
                Some(chunk) => {
                    ALIVE[1].fetch_sub(1, Ordering::Relaxed);
                    ALIVE[2].fetch_sub(size, Ordering::Relaxed);
                    freed.push(chunk);
                }
            }
        }
    }
    // Freed outside the lock.
    drop(freed);
}

/// What the host keeps for copies in the card's own memory
/// ([`crate::shadow::cards`]): three lists of ours and the compare.
struct CardWork {
    /// Before a submission's lists: what changed on the copies' CPU side
    /// goes to their card side. Those not in use: a plan takes one and
    /// gives it back when its submission has run (`Host::card_done`), so
    /// that submissions sent ahead ([`late`]) each have their own.
    sync: Vec<Prelude>,
    /// After them, in the same submission: the compare of the declared
    /// ranges with their bytes from before. As `sync`.
    check: Vec<Prelude>,
    /// After it ran: the pieces that differ come down.
    fetch: Prelude,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// One dword per piece compared, set where the piece differs: PC
    /// memory, mapped (buffer, mapping, bytes).
    differs: (ID3D12Resource, usize, u64),
    /// Where the pieces that differ are fetched to: PC memory, mapped.
    fetched: Option<(ID3D12Resource, usize, u64)>,
    /// The dwords of `differs` taken by plans whose results were not read
    /// yet.
    taken: u32,
    /// Plans made and not done with (`Host::card_done`).
    out: u32,
}

// SAFETY: D3D12 objects (free-threaded) and persistent mappings, used only
// under the submission lock.
unsafe impl Send for CardWork {}

static CARD_WORK: Mutex<Option<CardWork>> = Mutex::new(None);

/// The compare of a declared range of a copy in the card's memory with
/// its bytes from before, one 64-thread group per 64 KiB piece (cut at
/// multiples of 64 KiB of title memory, as `Shadow::card_piece` cuts them):
/// each lane strides through the piece 1024 bytes at a time for coalesced
/// 16-byte loads, then the group reduces the 64 partial hashes in shared
/// memory. `differs` gets a dword per piece, 1 where a byte differs. The
/// offsets are widened to 16 bytes; buffers are multiples of 64 KiB, and a
/// piece flagged for a byte just outside the range costs a fetch that finds
/// nothing.
pub(crate) const CARD_COMPARE: &str = r#"
#define RS "RootConstants(num32BitConstants=6, b0), SRV(t0), UAV(u0), UAV(u1)"
cbuffer Span : register(b0) {
    uint first;    // the first piece
    uint skew;     // where the copy starts in its piece 0
    uint size;     // the copy's buffer, in bytes (a multiple of 64 KiB)
    uint pieces;
    uint out_at;   // the first piece's dword in `differs`, in bytes
    uint compare;  // 0: the hashes are stored; else compared with those stored (2: and then stored)
};
ByteAddressBuffer now : register(t0);
// 16 bytes per piece of the copy: the hash of its bytes when they were
// last sent up (or hashed whole, the first time).
RWByteAddressBuffer hashes : register(u0);
RWByteAddressBuffer differs : register(u1);
groupshared uint4 shared_h[64];
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint idx = gid.x;
    if (idx >= pieces) return;
    uint lane = gtid.x;
    uint piece = first + idx;
    uint lo = piece * 65536u;
    lo = lo > skew ? lo - skew : 0u;
    uint hi = min((piece + 1u) * 65536u - skew, size);
    lo = lo & ~15u;
    hi = (hi + 15u) & ~15u;
    uint4 h = uint4(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu) ^ (lane * 0x9E3779B9u);
    [loop]
    for (uint at = lo + lane * 16u; at < hi; at += 1024u) {
        h = (h ^ now.Load4(at)) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    shared_h[lane] = h;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint stride = 32u; stride > 0u; stride >>= 1u) {
        if (lane < stride) {
            uint4 a = shared_h[lane];
            uint4 b = shared_h[lane + stride];
            // Mix `b` asymmetrically (fmix32 + component swizzle) before
            // combining with `a` so identical high-bit flips on paired lanes
            // (e.g. lane 0 and lane 32's last loads) cannot cancel in `a ^ b`.
            b ^= b >> 16;
            b *= uint4(0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu, 0x165667B1u);
            b ^= b >> 13;
            b *= uint4(0xC2B2AE35u, 0x27D4EB2Fu, 0x165667B1u, 0x85EBCA6Bu);
            b ^= b >> 16;
            a = (a ^ b.zwxy) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
            shared_h[lane] = a.yzwx ^ (a >> 15);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u) {
        uint4 final_h = shared_h[0];
        if (compare != 0u) {
            differs.Store(out_at + idx * 4u, any(final_h != hashes.Load4(piece * 16u)) ? 1u : 0u);
            // With the copy-back on its own thread: the next compare of the
            // piece finds what is written from here on.
            if (compare == 2u) hashes.Store4(piece * 16u, final_h);
        } else {
            hashes.Store4(piece * 16u, final_h);
        }
    }
}
"#;

/// Dispatch [`CARD_COMPARE`] for `pieces` pieces (one thread group per piece),
/// chunking at D3D12's 65,535-group per-dimension limit if ever exceeded.
///
/// # Safety
/// The caller must have bound [`CARD_COMPARE`]'s root signature, pipeline,
/// SRV, and UAVs on `list`, and `list` must be open for recording.
unsafe fn dispatch_card_compare(
    list: &ID3D12GraphicsCommandList,
    first: u32,
    skew: u32,
    size: u32,
    pieces: u32,
    out_at_bytes: u32,
    compare: u32,
) {
    const MAX_GROUPS: u32 = 65_535;
    let mut done = 0u32;
    while done < pieces {
        let chunk = (pieces - done).min(MAX_GROUPS);
        let constants = [first + done, skew, size, chunk, out_at_bytes + done * 4, compare];
        // SAFETY: caller guarantees `list` is open with CARD_COMPARE bound.
        unsafe {
            list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
            list.Dispatch(chunk, 1, 1);
        }
        done += chunk;
    }
}

/// Whether the pieces hashed again after ranges were sent up to a copy in
/// the card's memory are hashed in runs of pieces that touch, each piece
/// once (`VICTORY_CARD_REHASH_RUNS=1`; off by default), and not in a pass
/// per range sent up.
///
/// These passes are ours, they run on the card before every submission's
/// lists, and no timing so far names them: each walks its 64 KiB pieces
/// 16 bytes at a time, 4,096 steps one after the other, so a pass takes
/// the time of one piece however few its pieces are. Run 102 sent up 514
/// ranges a frame: 514 such passes. The same pieces are hashed either way;
/// a piece hashed when it need not be, or not hashed when it should, costs
/// a fetch that finds nothing and loses no shader write.
fn rehash_runs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_REHASH_RUNS").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line, of our own passes over copies in the
/// card's memory: hash passes after ranges were sent up, the pieces they
/// hashed, and compare passes after the lists.
static CARD_PASSES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether what shaders wrote to copies in the card's memory is merged
/// into title memory on several threads (`VICTORY_WIDE_MERGE=1`; off by
/// default). The pieces the card's compare found differing come down in
/// one fetch and were then merged one after the other on the thread that
/// settles: about 630 pieces and 40 MB a frame (run 104), each compared
/// with the copy's CPU side byte by byte and put into title memory through
/// the kernel. A piece is its own bytes of its copy and of title memory,
/// so eight threads take an eighth of them each.
fn wide_merge() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_MERGE").is_some_and(|v| v == "1"))
}

/// One declared range of a copy in the card's memory, in a submission.
struct CardRange {
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    /// As declared (title addresses), for the statistics.
    declared: (usize, usize),
    span: crate::shadow::CardSpan,
    /// Its first piece's dword in the compare's results.
    at: u32,
    /// Whether the card compares it; else every piece is fetched.
    compared: bool,
}

/// What a submission does for copies in the card's memory.
struct CardPlan {
    ranges: Vec<CardRange>,
    /// The `sync` prelude (uploading dirty card-buffer bytes + rehashing),
    /// coalesced into the submission's `ExecuteCommandLists` when not in
    /// single-submit anti-TDR mode.
    sync: Option<ID3D12CommandList>,
    /// The compare, run after the submission's lists.
    check: Option<ID3D12CommandList>,
    /// The copies whose card side was brought up to date, alive until the
    /// submission has run.
    _synced: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    /// Per-submission owned upload memory for dirty card-buffer sends (`VICTORY_SEND_OWN`).
    sends: Vec<std::sync::Arc<send::Memory>>,
    /// The lists of ours the plan recorded (whether the compare, the
    /// list), given back by `Host::card_done`.
    lists: Vec<(bool, Prelude)>,
    /// Value of [`QUEUE_ORDER`] immediately after this submission's `sync`
    /// list was queued on `Host::queue`. Every send `<= order_after` has
    /// finished on the card once this flight completes.
    order_after: u64,
}

/// One piece of submission-time work, in recorded order.
enum Step {
    /// A copy into title memory (destination, source, bytes): the title's
    /// buffer copies, which later refreshes must see.
    Copy(usize, usize, usize),
    /// A copy of title memory into the list's own upload/scratch memory, with
    /// optional GPU destination for `host/card_steps.rs`.
    Fill(usize, usize, usize, Option<card_steps::FillTo>),
    /// Brings a range (address, bytes) of a buffer's host copy up to date:
    /// once per submission, whichever lists ask, until a `Copy` or `Run`
    /// intervenes.
    Refresh(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Work that may write title memory.
    Run(Box<dyn Fn() + Send>),
    /// Work that writes host memory only.
    Host(Box<dyn Fn() + Send>),
    /// Shaders write a range (address, bytes) of a buffer's host copy.
    GpuWrite(std::sync::Arc<crate::shadow::Shadow>, usize, usize, WriteOrigin),
    CardOwns(std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>),
    /// Brings a texture's staging buffer up to date: once per submission,
    /// whichever lists sample it, until a `Copy` or `Run` intervenes.
    Texture(std::sync::Arc<crate::texture::Staging>, std::sync::Arc<crate::resource::HostTexture>),
    /// Fills a per-list upload chunk for a CPU-written linear movie plane
    /// (`HostList::plane_upload`).
    Plane((usize, usize), Box<dyn Fn() + Send>),
}

#[derive(Clone, Copy)]
pub(crate) enum WriteOrigin {
    RootUav,
    ViewUav,
    FlatMemory,
    PlacedCopy,
}

/// Largest single buffer kept in the unified size-bucketed [`UPLOAD_POOL`].
const UPLOAD_POOL_MAX_ONE: u64 = 32 << 20;

/// Whether per-list upload buffers are pooled by size bucket (`VICTORY_UPLOAD_POOL=0` disables).
fn upload_pool_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_UPLOAD_POOL").is_none_or(|v| v != "0"))
}

struct UploadEntry {
    buffer: ID3D12Resource,
    data: usize,
    size: u64,
    shared: bool,
}

// SAFETY: upload/shared buffers hold persistent CPU mappings and D3D12 resources are free-threaded.
unsafe impl Send for UploadEntry {}

#[derive(Default)]
struct UploadPool {
    buckets: std::collections::BTreeMap<u64, Vec<UploadEntry>>,
    bytes: u64,
}

static UPLOAD_POOL: Mutex<UploadPool> = Mutex::new(UploadPool {
    buckets: std::collections::BTreeMap::new(),
    bytes: 0,
});

fn upload_pool_budget_for_ram(
    on: bool,
    critical_commit: bool,
    vram_critical: bool,
    pressured: bool,
    vram_pressured: bool,
    limited_host_ram: bool,
    tight_host_ram: bool,
) -> u64 {
    if !on || critical_commit || pressured {
        0
    } else if tight_host_ram {
        // Keep an 8 MiB working upload pool on <=16 GB host RAM to trim Shared (PCIe)
        // footprint while avoiding per-list WDDM alloc/destroy churn.
        8 << 20
    } else if vram_critical || vram_pressured {
        // `UPLOAD_POOL` stores system-RAM (`UPLOAD` / `CUSTOM WRITE_BACK L0`)
        // buffers using 0 bytes of dedicated VRAM: retain a 16 MiB working
        // pool under VRAM pressure to avoid per-list
        // WDDM alloc/destroy churn inside `ReaperResetUs`.
        16 << 20
    } else if limited_host_ram {
        64 << 20
    } else {
        128 << 20
    }
}

#[cfg_attr(not(test), allow(dead_code))]
fn upload_pool_budget_for(
    on: bool,
    critical_commit: bool,
    vram_critical: bool,
    pressured: bool,
    vram_pressured: bool,
    limited_host_ram: bool,
) -> u64 {
    upload_pool_budget_for_ram(
        on,
        critical_commit,
        vram_critical,
        pressured,
        vram_pressured,
        limited_host_ram,
        false,
    )
}

fn upload_pool_budget() -> u64 {
    upload_pool_budget_for_ram(
        upload_pool_on(),
        crate::residency::critical_commit(),
        crate::residency::vram_critical(),
        crate::residency::pressured(),
        crate::residency::vram_pressured(),
        crate::residency::limited_host_ram(),
        crate::residency::tight_host_ram(),
    )
}

/// Rounds requested upload sizes into clean power-of-two (`4 KiB..=1 MiB`) or
/// `1 MiB`-step buckets for high pool hit rate without over-allocating.
fn upload_alloc_size(size: u64) -> u64 {
    let s = size.max(4096);
    if s <= (1 << 20) {
        s.next_power_of_two()
    } else {
        s.next_multiple_of(1 << 20)
    }
}

fn take_upload(host: &Host, size: u64, shared: bool) -> Option<(ID3D12Resource, *mut u8, u64)> {
    if upload_pool_on() {
        let max_fit = size.saturating_mul(2).max(256 << 10);
        let mut pool = UPLOAD_POOL.lock().unwrap_or_else(|e| e.into_inner());
        let mut found: Option<(u64, UploadEntry)> = None;
        for (&bucket_size, entries) in pool.buckets.range_mut(size..=max_fit) {
            if let Some(idx) = entries.iter().rposition(|e| e.shared == shared) {
                let entry = entries.swap_remove(idx);
                found = Some((bucket_size, entry));
                break;
            }
        }
        if let Some((bucket_size, entry)) = found {
            if pool.buckets.get(&bucket_size).is_some_and(Vec::is_empty) {
                pool.buckets.remove(&bucket_size);
            }
            pool.bytes = pool.bytes.saturating_sub(entry.size);
            return Some((entry.buffer, entry.data as *mut u8, entry.size));
        }
    }
    let alloc = upload_alloc_size(size);
    let (buffer, data) = if shared {
        host.shared_buffer(alloc)?
    } else {
        host.upload_buffer(alloc)?
    };
    name(&buffer, || format!("list upload {alloc:#x}"));
    Some((buffer, data, alloc))
}

fn give_uploads(entries: Vec<UploadEntry>) {
    if entries.is_empty() {
        return;
    }
    let budget = upload_pool_budget();
    let mut dropped = Vec::new();
    {
        let mut pool = UPLOAD_POOL.lock().unwrap_or_else(|e| e.into_inner());
        for entry in entries {
            if entry.size <= UPLOAD_POOL_MAX_ONE
                && pool.bytes + entry.size <= budget
                && references(&entry.buffer) == 1
            {
                pool.bytes += entry.size;
                pool.buckets.entry(entry.size).or_default().push(entry);
            } else {
                dropped.push(entry);
            }
        }
    }
    drop(dropped);
}

fn trim_upload_pool(budget: u64) {
    let gone: Vec<UploadEntry> = {
        let mut pool = UPLOAD_POOL.lock().unwrap_or_else(|e| e.into_inner());
        if pool.bytes <= budget {
            return;
        }
        let mut out = Vec::new();
        while pool.bytes > budget {
            let Some(&largest) = pool.buckets.keys().next_back() else {
                pool.bytes = 0;
                break;
            };
            let (popped, remove_bucket) = if let Some(list) = pool.buckets.get_mut(&largest) {
                (list.pop(), list.is_empty())
            } else {
                (None, true)
            };
            if let Some(entry) = popped {
                pool.bytes = pool.bytes.saturating_sub(entry.size);
                out.push(entry);
            }
            if remove_bucket {
                pool.buckets.remove(&largest);
            }
        }
        out
    };
    drop(gone);
}

#[cfg(test)]
#[test]
fn upload_buckets_round_predictably() {
    assert_eq!(upload_alloc_size(1), 4096);
    assert_eq!(upload_alloc_size(4096), 4096);
    assert_eq!(upload_alloc_size(5000), 8192);
    assert_eq!(upload_alloc_size(1 << 20), 1 << 20);
    assert_eq!(upload_alloc_size((1 << 20) + 1), 2 << 20);
}

struct HeldUpload {
    buffer: ID3D12Resource,
    data: usize,
    size: u64,
    shared: bool,
    poolable: bool,
}

struct HeldD3d12(#[allow(dead_code)] windows::core::IUnknown);

// SAFETY: HostList::keep only erases interfaces that can already be sent.
// The IUnknown reference owns the same object and is only used for Release.
unsafe impl Send for HeldD3d12 {}

/// What a list does on the CPU when it is submitted: copies between host
/// memory regions (title buffers, upload buffers and buffer copies), and
/// the upload buffers its GPU commands read, kept until the list is reset.
pub(crate) struct CardTileWrite {
    copy: std::sync::Arc<crate::resource::HostTexture>,
    levels: u32,
    fresh: u32,
    memory: u64,
    ran: bool,
}

impl Drop for CardTileWrite {
    fn drop(&mut self) {
        if self.fresh != 0
            && !self.ran
            && let Some(tiled) = self.copy.tiled.as_ref()
        {
            tiled.unclaim(self.fresh);
        }
    }
}

#[derive(Default)]
pub(crate) struct Deferred {
    /// Destination, source, bytes.
    copies: Vec<Step>,
    uploads: Vec<HeldUpload>,
    /// Dedicated per-list movie-plane upload chunks returned to [`SPARE`] on reset.
    plane_uploads: Vec<(Chunk, u64)>,
    texture_mips: crate::turbo::FastMap<usize, u32>,
    /// The bytes of `uploads` (counted in [`ALIVE`] while they are held).
    upload_bytes: u64,
    /// Host objects the list's commands name (pipelines, root signatures,
    /// descriptor heaps): the title may release its objects before it
    /// submits the list.
    kept: Vec<HeldD3d12>,
    kept_ptrs: crate::turbo::FastSet<usize>,
    #[cfg(feature = "xess")]
    xess_generations: Vec<std::sync::Arc<crate::xess::sr::XeSSGeneration>>,
    /// Buffer ranges refreshed since the last title copy (host copy,
    /// address, bytes): refreshing them again would find the same bytes.
    refreshed: crate::turbo::FastSet<(usize, usize, usize, usize)>,
    refresh_epoch: crate::turbo::FastMap<usize, usize>,
    /// Textures whose contents the list brings up to date.
    textures: crate::turbo::FastSet<usize>,
    /// Bottom-of-pipe writes, done once the list has run: address, what,
    /// bytes.
    writes: Vec<(usize, crate::queue::Written, usize)>,
    /// Textures read back (texture to buffer copies), done once the list
    /// has run: the host buffer the list copies the texels into, the title
    /// memory they go to, the bytes of a row, the rows, the title's row
    /// pitch.
    backs: Vec<(ID3D12Resource, usize, [usize; 3])>,
    back_wanted: Vec<crate::texback::Target>,
    texture_backs: Vec<crate::texback::Back>,
    /// Bindless texture slots whose live descriptor update waits for this list's
    /// GPU upload submission to complete.
    pending_mirrors: Vec<PendingTextureMirror>,
    /// Direct in-list texture writes (`alias`, movie planes, GPU copies) whose
    /// completion marks `(copy, first_mip)` GPU-ready.
    direct_uploads: Vec<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
    /// Reserved-resource levels written by GPU copies/resolves on this list.
    card_tile_writes: Vec<CardTileWrite>,
    /// Destination ranges `(dst, dst_end, targets, after_step)` written by
    /// `HostList::place_copy` on this recording, consulted by `place_cbv`,
    /// `placed_read_split`, and `placed_mirrors`.
    placed_writes: Vec<(usize, usize, Vec<std::sync::Arc<crate::shadow::Shadow>>, usize)>,
    /// Whether a step zeroes the indirect-work budget.
    budget_zeroed: bool,
}

const DEFERRED_BURST_CAP: usize = 8192;

fn clear_vec_keep_cap<T>(v: &mut Vec<T>) {
    v.clear();
    if v.capacity() > DEFERRED_BURST_CAP {
        v.shrink_to(0);
    }
}

fn clear_set_keep_cap<T: Eq + std::hash::Hash, S: std::hash::BuildHasher>(
    s: &mut std::collections::HashSet<T, S>,
) {
    s.clear();
    if s.capacity() > DEFERRED_BURST_CAP {
        s.shrink_to(0);
    }
}

impl Deferred {
    /// Holds `buffer` (`size` bytes of upload memory) until the list is
    /// reset (or retired via [`HostList::take_held`]), then returns poolable
    /// entries to [`UPLOAD_POOL`].
    fn hold_upload(
        &mut self,
        buffer: ID3D12Resource,
        data: *mut u8,
        size: u64,
        shared: bool,
        poolable: bool,
    ) {
        ALIVE[6].fetch_add(1, Ordering::Relaxed);
        ALIVE[7].fetch_add(size, Ordering::Relaxed);
        self.upload_bytes += size;
        self.uploads.push(HeldUpload {
            buffer,
            data: data as usize,
            size,
            shared,
            poolable,
        });
    }

    /// Drains all held COM/upload/table state in place while retaining steady-state
    /// capacities across [`HostList::reset`], shrinking only extreme bursts (`> 8192`).
    pub(crate) fn clear_in_place(&mut self) {
        // Release any `Step::Fill(..., Some(FillTo::BufferAt(..)))` COM clones
        // BEFORE `give_uploads` checks `references(&entry.buffer) == 1`.
        clear_vec_keep_cap(&mut self.copies);
        if !self.uploads.is_empty() {
            ALIVE[6].fetch_sub(self.uploads.len() as u64, Ordering::Relaxed);
            ALIVE[7].fetch_sub(self.upload_bytes, Ordering::Relaxed);
            self.upload_bytes = 0;
            let mut poolable = Vec::new();
            for u in self.uploads.drain(..) {
                if u.poolable {
                    poolable.push(UploadEntry {
                        buffer: u.buffer,
                        data: u.data,
                        size: u.size,
                        shared: u.shared,
                    });
                }
            }
            give_uploads(poolable);
        }
        if self.uploads.capacity() > DEFERRED_BURST_CAP {
            self.uploads.shrink_to(0);
        }
        if !self.plane_uploads.is_empty() {
            give_chunks(std::mem::take(&mut self.plane_uploads));
        }
        crate::kept::clear_table(&mut self.texture_mips);
        clear_vec_keep_cap(&mut self.kept);
        clear_set_keep_cap(&mut self.kept_ptrs);
        #[cfg(feature = "xess")]
        clear_vec_keep_cap(&mut self.xess_generations);
        clear_set_keep_cap(&mut self.refreshed);
        crate::kept::clear_table(&mut self.refresh_epoch);
        clear_set_keep_cap(&mut self.textures);
        clear_vec_keep_cap(&mut self.writes);
        clear_vec_keep_cap(&mut self.backs);
        clear_vec_keep_cap(&mut self.back_wanted);
        clear_vec_keep_cap(&mut self.texture_backs);
        for pending in self.pending_mirrors.drain(..) {
            pending.cancel();
        }
        if self.pending_mirrors.capacity() > DEFERRED_BURST_CAP {
            self.pending_mirrors.shrink_to(0);
        }
        clear_vec_keep_cap(&mut self.direct_uploads);
        clear_vec_keep_cap(&mut self.card_tile_writes);
        clear_vec_keep_cap(&mut self.placed_writes);
        self.budget_zeroed = false;
    }
}

impl Drop for Deferred {
    fn drop(&mut self) {
        self.clear_in_place();
    }
}

/// Whether a queue's submissions go to the card without a wait for each
/// (`VICTORY_LATE_WAIT=1`; off by default, and off in the timing run, which
/// waits for every list on its own).
///
/// Every submission was prepared, sent, waited for and copied back before
/// the next one was looked at, so the card stood idle while we prepared
/// and we stood idle while it ran: in run 86 a frame of 446 ms is 134 ms of
/// preparing, 194 ms of waiting and 78 ms of copying back, one after the
/// other, on the one thread that submits.
///
/// With the switch a queue's submission is sent and joins a line of
/// "flights" ([`Flight`]); the thread goes on to the next one while the
/// card runs. The flights are settled together ([`Host::settle`]: one wait
/// for the card, what their shaders wrote copied back once per byte, then
/// their bottom-of-pipe writes and the fence signals behind them, in
/// order) at the next point where the title, or our own preparing, can
/// observe what they do. Those points, exactly:
///
/// 1. a synchronous submission of ours ([`Host::execute`]): a present, a
///    read-back or map of a texture, a clear or upload run at once;
/// 2. the next submission reads title memory that a flight's shaders may
///    write: a title buffer copy, a fill of upload memory, a texture's
///    memory, any step that runs code of ours on title memory
///    ([`late_blocked`]);
/// 3. the next submission refreshes a range of a host copy that a flight's
///    shaders may write, and the title wrote a page of it since it was last
///    copied ([`stale_under_flights`]): the refresh leaves such a range
///    alone until the flight's writes are back, as it always did within a
///    submission;
/// 4. a queue stands at a wait for a memory value that no flight's
///    bottom-of-pipe write is known to satisfy, at an address a flight may
///    write ([`late_met`]);
/// 5. the title blocks on a fence without an event;
/// 6. the card has run every flight (a thread of ours waits for that:
///    [`late_helper`]), or the flights hold [`late_most`] host lists.
///
/// What the title is told (bottom-of-pipe writes, fence values) is told
/// when the card has really run the work, later than before and never
/// earlier; a fence signalled on a queue while flights are in the air is
/// set behind them. A wait for a memory value that a flight's
/// bottom-of-pipe write satisfies counts as met: the waiting part goes to
/// the card behind that flight, which is the order the wait asks for.
///
/// What it assumes beyond today: memory the title rewrites between two of
/// its submissions, without waiting for the first, may be seen by the
/// first's shaders (as on the console, where the card reads title memory
/// when it runs, not when the list is submitted).
pub(crate) fn late() -> bool {
    late_stage() > 0
}

/// `VICTORY_LATE_WAIT`: 0 (off), 1, or 2 ([`late_exact`]).
fn late_stage() -> u8 {
    static STAGE: OnceLock<u8> = OnceLock::new();
    *STAGE.get_or_init(|| {
        if std::env::var_os("VICTORY_GPU_TIMING").is_some() {
            return 0;
        }
        match std::env::var("VICTORY_LATE_WAIT").as_deref() {
            Ok("1") => 1,
            Ok("2") => 2,
            Ok("3") => 3,
            // The relay alone: on top of stage 3.
            Err(_) if crate::shadow::relay() => 3,
            _ => 0,
        }
    })
}

/// Stage 2 of [`late`] (`VICTORY_LATE_WAIT=2`): point 3 of its list is no
/// longer a point. Where the title wrote a page that lies in a range a
/// flight's shaders may write, the bytes the title changed are found (the
/// page as it is now against what the copy held when the flight was
/// prepared) and put into the copy, and only those: what the flight's
/// shaders write beside them stays (`Shadow::merge_under_writes`). The
/// flights are settled for it only where that cannot be done: memory that
/// is not write-watched, or a copy in the card's memory with more changed
/// runs than a submission should send up one by one.
///
/// In run 92 (stage 1) this point settled the flights five times a frame
/// of twelve, each time with the card's work still to wait for: 172 ms a
/// frame of waiting were left of 200.
///
/// What differs from settling first: a byte both the title and a flight's
/// shader wrote is the title's if the shader wrote it first, the shader's
/// if it wrote it afterwards; settled first it was always the shader's.
/// The title writing a byte a shader of its own is writing is a race on
/// the console too.
fn late_exact() -> bool {
    late_stage() > 1
}

/// Stage 3 of [`late`] (`VICTORY_LATE_WAIT=3`: stage 2, and the present is
/// no longer a point where flights are settled). The copy to the back
/// buffer is sent as a flight of its own (`Host::execute_own`, a list of
/// its own for each present in the air) and the swap chain is told to
/// present behind it; the queue's call returns, and the card finishes the
/// frame while the title records the next one. What the title is told
/// about the frame (bottom-of-pipe writes, fences) is told when the card
/// has run it, by the settling thread.
///
/// What is left out with it: the look whether the presented frame is black
/// (diagnostics; it reads the frame back at once). A frame that is saved
/// or listed is presented the old way. Once every second and a half a
/// submission settles the flights all the same, for the sweep that lets
/// idle host objects go (it needs nothing in the air).
pub(crate) fn late_free_present() -> bool {
    late_stage() > 2
}

/// The relay's first stage (`VICTORY_RELAY=1`; off by default; it turns
/// [`late`] on at stage 3 unless `VICTORY_LATE_WAIT` says another stage,
/// and is off with it, in the timing run and with kept snapshots).
///
/// With [`late`] alone every settle does three things on the thread that
/// holds the submission lock: it waits for everything in the air, copies
/// back with the card standing, and only then goes on preparing. The frame
/// stays a relay: the card works about 242 ms of it and one thread
/// prepares, waits and copies back for about 220.
///
/// With the switch a thread of its own ([`relay_worker`]) lands flights as
/// soon as the card has run them, in the order they were sent and without
/// the submission lock: it fetches and merges what their shaders wrote to
/// copies in the card's memory, compares and merges the other copies,
/// frees the flights' ranges, and then does their read-backs, their
/// bottom-of-pipe writes and the fence signals behind them, in the line's
/// order. The submitting thread meanwhile prepares and sends the next
/// submissions. [`Host::settle`] no longer settles anything: it waits until
/// that thread has landed everything in the air, at the same points as
/// before (the list in [`late`]), so whoever can observe title memory, a
/// fence or a present still does so only after the flights before it are
/// merged.
///
/// What makes that safe is in `crate::shadow::relay` (ranges counted per
/// flight; a merge that never stores into memory the card may be writing;
/// sends to card copies numbered) and here: flights land in the order of
/// [`LINE`] by one thread, so a later flight's results never reach title
/// memory before an earlier flight's; the compare on the card stores the
/// hash it made, so each flight's compare flags exactly what changed since
/// the compare before it, however late the pieces are fetched; the fetch
/// goes to the queue under [`QUEUE_ORDER`], which says which sends of
/// title bytes the card had received when it ran.
pub(crate) fn relay() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| late_stage() > 0 && crate::shadow::relay())
}

/// The relay's second stage (`VICTORY_RELAY=2`): a submission that reads
/// title memory a flight's shaders may write (a title buffer copy, a fill
/// of upload memory, a texture) waits only until the flights that declared
/// that memory have landed, not for everything in the air; and at
/// [`late_most`] lists in the air it waits until there are fewer. At `1`
/// both wait for everything.
fn relay_exact() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| relay() && std::env::var_os("VICTORY_RELAY").is_some_and(|v| v == "2"))
}

/// Told when something joins [`LINE`], for the thread that lands flights
/// ([`relay`]); [`LINE_MOVED`] stays the word for the thread that looks at
/// what queues hold.
static RELAY_MOVED: std::sync::Condvar = std::sync::Condvar::new();

/// Told when flights have landed ([`relay`]): who waits for that looks
/// again.
static LINE_LANDED: std::sync::Condvar = std::sync::Condvar::new();

/// With [`relay`], the order of what we put on the queue: the number of
/// sends of changed ranges to copies in the card's memory so far
/// (`Host::card_before`). Held from the taking of the ranges until their
/// list is on the queue, and while a fetch of pieces goes to the queue: a
/// fetch sent with the count at N ran behind sends 1..N and ahead of every
/// later one.
static QUEUE_ORDER: Mutex<u64> = Mutex::new(0);

/// Since the last frame-rate line, of the thread that lands flights
/// ([`relay`]): landings, flights landed, microseconds it waited for the
/// card with nothing to land, microseconds it waited for fetches of card
/// copies' pieces, microseconds of landing in all.
static RELAY_STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Of the line's things in order (a flight: the value signalled on the
/// host's fence behind it; a write or a signal behind a flight: `None`):
/// how many, from the front, can be landed when the card has reached
/// `completed`: everything ahead of the first flight it has not run. A
/// later flight never lands before an earlier one, and what follows a
/// flight (its bottom-of-pipe writes, signals) never before the flight.
fn landable(line: &[Option<u64>], completed: u64) -> usize {
    line.iter().position(|f| f.is_some_and(|f| f > completed)).unwrap_or(line.len())
}

/// For one plan of copies in the card's memory, with [`relay`]: `flags`
/// holds, for every piece of every range of the plan, the copy, the
/// piece's number in the copy and whether the compare flagged it there (or
/// did not run). The pieces to fetch, under whichever range: all of them
/// flagged under any. Two ranges of a plan may hold parts of the same
/// 64 KiB piece; the compare hashes the whole piece for each and stores
/// the hash, so the second of them may find it stored already and not
/// flag it.
fn flagged_pieces(flags: &[(usize, u32, bool)]) -> crate::turbo::FastSet<(usize, u32)> {
    flags.iter().filter(|f| f.2).map(|f| (f.0, f.1)).collect()
}

#[cfg(test)]
mod relay_tests {
    use super::{flagged_pieces, landable};

    /// Two flights and what follows each: nothing of the second lands
    /// before the card has run it, and nothing behind a flight lands
    /// before the flight.
    #[test]
    fn flights_land_in_the_order_they_were_sent() {
        // Flight (fence 5), its write, a signal, flight (fence 6), its write.
        let line = [Some(5), None, None, Some(6), None];
        assert_eq!(landable(&line, 4), 0);
        assert_eq!(landable(&line, 5), 3);
        assert_eq!(landable(&line, 6), 5);
        assert_eq!(landable(&line, u64::MAX), 5);
        // Signals with no flight ahead land at once; behind one they wait.
        assert_eq!(landable(&[None, None], 0), 2);
        assert_eq!(landable(&[None, Some(9), None], 8), 1);
        assert_eq!(landable(&[], 3), 0);
        // After the first three landed, the rest when its turn comes.
        assert_eq!(landable(&line[3..], 5), 0);
        assert_eq!(landable(&line[3..], 6), 2);
    }

    /// A piece flagged under one range of a plan is fetched under every
    /// range that holds a part of it; pieces of other copies are not.
    #[test]
    fn a_piece_flagged_under_one_range_is_fetched_under_all() {
        let (a, b) = (0x1000usize, 0x2000usize);
        // Copy a: piece 3 under two ranges, flagged under the first only;
        // piece 4 not flagged; copy b: piece 3 not flagged, piece 9 flagged.
        let flags = [(a, 3, true), (a, 4, false), (a, 3, false), (b, 3, false), (b, 9, true)];
        let fetch = flagged_pieces(&flags);
        assert!(fetch.contains(&(a, 3)));
        assert!(!fetch.contains(&(a, 4)));
        assert!(!fetch.contains(&(b, 3)));
        assert!(fetch.contains(&(b, 9)));
        assert_eq!(fetch.len(), 2);
    }

    #[test]
    fn relay_copy_queue_mode_parses_variants_and_alternates() {
        use super::{
            RelayCopyQueueMode, parse_relay_copy_queue_mode, relay_copy_queue_active_at,
        };
        assert_eq!(parse_relay_copy_queue_mode(None), RelayCopyQueueMode::On);
        assert_eq!(parse_relay_copy_queue_mode(Some("")), RelayCopyQueueMode::On);
        assert_eq!(parse_relay_copy_queue_mode(Some("1")), RelayCopyQueueMode::On);
        assert_eq!(parse_relay_copy_queue_mode(Some("ON")), RelayCopyQueueMode::On);
        assert_eq!(parse_relay_copy_queue_mode(Some("true")), RelayCopyQueueMode::On);
        assert_eq!(parse_relay_copy_queue_mode(Some("0")), RelayCopyQueueMode::Off);
        assert_eq!(parse_relay_copy_queue_mode(Some(" off ")), RelayCopyQueueMode::Off);
        assert_eq!(parse_relay_copy_queue_mode(Some("FALSE")), RelayCopyQueueMode::Off);
        assert_eq!(parse_relay_copy_queue_mode(Some("alt")), RelayCopyQueueMode::Alt);
        assert_eq!(parse_relay_copy_queue_mode(Some("ALT")), RelayCopyQueueMode::Alt);

        assert!(!relay_copy_queue_active_at(RelayCopyQueueMode::Off, 0));
        assert!(relay_copy_queue_active_at(RelayCopyQueueMode::On, 25_000));
        assert!(relay_copy_queue_active_at(RelayCopyQueueMode::Alt, 0));
        assert!(relay_copy_queue_active_at(RelayCopyQueueMode::Alt, 19_999));
        assert!(!relay_copy_queue_active_at(RelayCopyQueueMode::Alt, 20_000));
        assert!(!relay_copy_queue_active_at(RelayCopyQueueMode::Alt, 39_999));
        assert!(relay_copy_queue_active_at(RelayCopyQueueMode::Alt, 40_000));
    }
}

/// The most host lists in the air before the flights are settled
/// (`VICTORY_LATE_WAIT_LISTS`, 128; 32 settled the flights three times a
/// frame in run 92 and 64 still 1.3-1.7 times in run 99, with 12,919 tables
/// asked and none refused; watch "tables asked, N refused"): their dynamic
/// descriptor slots, upload
/// memory and scratch chunks are held until then, and a frame's lists held
/// all at once ran the slots out before (run 45).
fn late_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_LATE_WAIT_LISTS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(128).max(1)
    })
}

fn late_recycle() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_LATE_RECYCLE").as_deref() {
        Ok("1") => 1,
        Ok("2") => 2,
        _ => 0,
    })
}

/// Whether a submission with bottom-of-pipe writes may fly
/// (`VICTORY_LATE_WAIT_WRITES=0`: it is settled as soon as it is sent, so
/// the title is told at once, as before; for telling a title that polls
/// such a value from one that does not).
fn late_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LATE_WAIT_WRITES").is_none_or(|v| v != "0"))
}

/// Per host copy, the ranges a submission's shaders may write, as declared
/// (address, end).
type Declared = (std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>);

/// What [`Host::submit`] hands back for a submission it sent and did not
/// wait for.
struct Sent {
    /// Its number among the submissions started.
    number: u64,
    card: Option<CardPlan>,
    back: Vec<Declared>,
    /// Multi-shadow mirrored `place_copy` ranges surviving to the end of this submission.
    mirrors: Vec<(usize, usize, Vec<std::sync::Arc<crate::shadow::Shadow>>)>,
    /// Steps moved onto the GPU by `host/card_steps.rs` for this submission.
    own: Option<card_steps::Taken>,
    texture_back_ranges: Vec<(usize, usize)>,
    /// Its bottom-of-pipe writes.
    writes: Vec<(usize, crate::queue::Written, usize)>,
}

/// A submission on the card that has not been waited for ([`late`]): its
/// host lists, taken from the title's (which it may reset meanwhile), and
/// what is to be done once it has run.
struct Flight {
    number: u64,
    /// The value signalled on the host's fence behind it.
    fence: u64,
    lists: Vec<crate::list::Detached>,
    order: Vec<usize>,
    card: Option<CardPlan>,
    back: Vec<Declared>,
    mirrors: Vec<(usize, usize, Vec<std::sync::Arc<crate::shadow::Shadow>>)>,
    own: Option<card_steps::Taken>,
    texture_back_ranges: Vec<(usize, usize)>,
    has_readbacks: bool,
    recycled_lists: usize,
    write_trace: Vec<((usize, usize), WriteOrigin)>,
}

/// One thing in the line of what waits for the card, in order.
enum Late {
    Run(Box<Flight>),
    /// A bottom-of-pipe write of the flight before it: address, what, bytes.
    Write(usize, crate::queue::Written, usize),
    /// A fence (its address) signalled behind the flights before it.
    Signal(usize, u64),
}

struct Line {
    line: Vec<Late>,
    /// The title memory the flights' shaders may write (address, end), in
    /// order and joined.
    written: Vec<(usize, usize)>,
    readbacks: Vec<(usize, usize)>,
    /// Host lists in the flights.
    lists: usize,
    /// Lists recycled before the ordered write-back of their flights.
    recycled: usize,
    /// The value signalled on the host's fence behind the last flight.
    target: u64,
    /// A settle has taken the line and is not done: a signal still goes
    /// behind it.
    settling: bool,
    /// Something was settled away from a queue's own calls: the helper
    /// thread looks at what queues hold.
    poke: bool,
    /// Host lists of settled flights, reset and given back outside the
    /// submission lock ([`land`]: a settle may run under a caller's own
    /// locks).
    landed: Vec<(Vec<crate::list::Detached>, Vec<usize>)>,
    /// With [`relay`]: the bottom-of-pipe writes of the flights being
    /// landed (taken out of `line`, not done yet), for [`late_met`].
    in_hand: Vec<(usize, crate::queue::Written, usize)>,
    /// Writers of flights currently being landed by `relay_worker` (for `card_steps`).
    landing: Vec<card_steps::Writer>,
    /// Multi-shadow mirrors of flights currently being landed by `relay_worker`.
    landing_mirrors: Vec<card_steps::Mirror>,
}

// SAFETY: D3D12 objects (free-threaded) and host lists nothing records
// into; touched under the lock.
unsafe impl Send for Line {}

static LINE: Mutex<Line> = Mutex::new(Line {
    line: Vec::new(),
    written: Vec::new(),
    readbacks: Vec::new(),
    lists: 0,
    recycled: 0,
    target: 0,
    settling: false,
    poke: false,
    landed: Vec::new(),
    in_hand: Vec::new(),
    landing: Vec::new(),
    landing_mirrors: Vec::new(),
});
/// Told when a flight joins [`LINE`] or it is poked.
static LINE_MOVED: std::sync::Condvar = std::sync::Condvar::new();

fn line() -> std::sync::MutexGuard<'static, Line> {
    LINE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Why flights were settled ([`LATE_STATS`]' places from 2 on).
const WHY_SYNC: usize = 2;
const WHY_CARD_DONE: usize = 3;
const WHY_VALUE: usize = 4;
const WHY_STALE: usize = 5;
const WHY_READ: usize = 6;
const WHY_RUN: usize = 7;
const WHY_MOST: usize = 8;
const WHY_WRITES: usize = 9;
const WHY_FENCE: usize = 10;

/// Since the last frame-rate line: submissions sent without a wait;
/// settles; settles by reason ([`WHY_SYNC`]..); flights settled;
/// microseconds settles waited for the card; value waits met by a flight's
/// bottom-of-pipe write; fence signals set behind flights.
/// Then: the settles for title memory read, by what read it (a buffer
/// copy, a fill of upload memory, a texture).
static LATE_STATS: [std::sync::atomic::AtomicU64; 18] = [const { std::sync::atomic::AtomicU64::new(0) }; 18];

#[derive(Default)]
struct LateCapStats {
    samples: u64,
    completed: usize,
    lists: usize,
    wait_us: u64,
    copy_us: u64,
    avoided: u64,
    recycled: usize,
    readback_fallbacks: u64,
    avoided_with_readbacks: u64,
}

static LATE_CAP_STATS: LazyLock<Mutex<LateCapStats>> = LazyLock::new(Mutex::default);

/// Since the last frame-rate line: the microseconds settles waited for the
/// card, by why they settled (the `WHY_` places).
static LATE_WAITED: [std::sync::atomic::AtomicU64; 11] = [const { std::sync::atomic::AtomicU64::new(0) }; 11];

/// Whether `[from, to)` touches one of `ranges` (in order, joined).
fn touches(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
    if from >= to {
        return false;
    }
    let at = ranges.partition_point(|r| r.1 <= from);
    ranges.get(at).is_some_and(|r| r.0 < to)
}

/// `ranges` with `more`, in order, joined where they overlap or touch.
fn join_ranges(ranges: &mut Vec<(usize, usize)>, more: impl IntoIterator<Item = (usize, usize)>) {
    ranges.extend(more.into_iter().filter(|r| r.0 < r.1));
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for &(from, to) in ranges.iter() {
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    *ranges = out;
}

/// Whether anything is in the air.
fn flying() -> bool {
    if !late() {
        return false;
    }
    let line = line();
    // (With the relay: also while flights are being landed.)
    line.settling || line.line.iter().any(|l| matches!(l, Late::Run(_)))
}

/// With flights in the air ([`late`]): why `runs` cannot be prepared
/// before they are settled, if so. Preparing reads title memory on the
/// CPU (the title's buffer copies, fills of upload memory, textures) and
/// runs steps of ours that may read or write it anywhere; what the
/// flights' shaders write is not there yet.
struct LateBlock {
    why: usize,
    kind: &'static str,
    accesses: [(usize, usize); 2],
}

struct LateReadDependency {
    fence: u64,
    target: u64,
    completed: u64,
    source: &'static str,
    range: (usize, usize),
    origins: u8,
}

#[derive(Default)]
struct LateSettleTiming {
    fence_us: u64,
    back_us: u64,
    accesses: [(usize, usize); 2],
    compared_pieces: u64,
    changed_pieces: u64,
    unchecked_pieces: u64,
}

fn late_read_trace() -> bool {
    static TRACE: OnceLock<bool> = OnceLock::new();
    *TRACE.get_or_init(|| std::env::var_os("VICTORY_LATE_READ_TRACE").is_some_and(|v| v == "1"))
}

fn trace_writes(runs: &[&HostList]) -> Vec<((usize, usize), WriteOrigin)> {
    let mut writes = Vec::new();
    if late_read_trace() {
        for list in runs {
            for step in &list.deferred().copies {
                if let Step::GpuWrite(_, at, len, origin) = step {
                    writes.push(((*at, at.saturating_add(*len)), *origin));
                }
            }
        }
    }
    writes
}

impl LateBlock {
    fn read(kind: &'static str, from: usize, to: usize) -> Self {
        Self { why: WHY_READ, kind, accesses: [(from, to), (0, 0)] }
    }

    fn overlaps(&self, (from, to): (usize, usize)) -> bool {
        from < to && self.accesses.iter().any(|&(at, end)| at < end && at < to && from < end)
    }
}

fn readback_range(dst: usize, [row, rows, pitch]: [usize; 3]) -> Option<(usize, usize)> {
    if row == 0 || rows == 0 {
        return None;
    }
    Some((dst, dst.saturating_add((rows - 1).saturating_mul(pitch)).saturating_add(row)))
}

fn late_blocked(runs: &[&HostList]) -> Option<LateBlock> {
    let (mut written, readbacks, copies) = {
        let line = line();
        (line.written.clone(), line.readbacks.clone(), card_steps::copies(&line))
    };
    if !readbacks.is_empty() {
        for list in runs {
            for step in &list.deferred().copies {
                if let Step::Refresh(_, at, len) | Step::GpuWrite(_, at, len, _) = step
                    && touches(&readbacks, *at, at.saturating_add(*len))
                {
                    return Some(LateBlock::read("shadow", *at, at.saturating_add(*len)));
                }
            }
        }
        join_ranges(&mut written, readbacks);
    }
    blocked_by(&written, runs, true)
        .or_else(|| card_steps::copied_read(&copies, runs).then(|| LateBlock::read("card_copy", 0, 0)))
}

/// [`late_blocked`] against `written`, the title memory flights' shaders
/// may write (in order, joined); `count` whether the kind of read is
/// counted for the frame line.
fn blocked_by(written: &[(usize, usize)], runs: &[&HostList], count: bool) -> Option<LateBlock> {
    if written.is_empty() {
        return None;
    }
    for list in runs {
        for step in &list.deferred().copies {
            match step {
                &Step::Copy(dst, src, len) => {
                    if touches(written, src, src + len) || touches(written, dst, dst + len) {
                        if count {
                            LATE_STATS[15].fetch_add(1, Ordering::Relaxed);
                        }
                        let mut block = LateBlock::read("copy", src, src + len);
                        block.accesses[1] = (dst, dst + len);
                        return Some(block);
                    }
                }
                Step::Fill(_, src, len, _) => {
                    let (src, len) = (*src, *len);
                    if touches(written, src, src + len) {
                        if count {
                            LATE_STATS[16].fetch_add(1, Ordering::Relaxed);
                        }
                        return Some(LateBlock::read("fill", src, src + len));
                    }
                }
                Step::Texture(staging, _) => {
                    let (at, len) = staging.memory();
                    if touches(written, at, at + len) {
                        if count {
                            LATE_STATS[17].fetch_add(1, Ordering::Relaxed);
                        }
                        return Some(LateBlock::read("texture", at, at + len));
                    }
                }
                &Step::Plane((at, len), _) => {
                    if touches(written, at, at + len) {
                        if count {
                            LATE_STATS[17].fetch_add(1, Ordering::Relaxed);
                        }
                        return Some(LateBlock::read("plane", at, at + len));
                    }
                }
                Step::Run(_) => return Some(LateBlock { why: WHY_RUN, kind: "run", accesses: [(0, 0); 2] }),
                Step::Refresh(..) | Step::GpuWrite(..) | Step::CardOwns(..) | Step::Host(_) => {}
            }
        }
    }
    None
}

fn fill_prefix(items: &[Late], reads: &[(usize, usize)]) -> Option<(usize, u64)> {
    let mut end = items.iter().rposition(|item| match item {
        Late::Run(flight) => {
            flight.back.iter().flat_map(|(_, ranges)| ranges).any(|&(a, b)| touches(reads, a, b))
                || flight.texture_back_ranges.iter().any(|&(a, b)| touches(reads, a, b))
                || flight.order.iter().any(|&i| {
                    flight.lists[i].host().deferred().backs.iter().any(|&(_, dst, layout)| {
                        readback_range(dst, layout).is_some_and(|(a, b)| touches(reads, a, b))
                    })
                })
        }
        Late::Write(at, _, len) => touches(reads, *at, at.saturating_add(*len)),
        Late::Signal(..) => false,
    })? + 1;
    loop {
        let suffix = items[end..].iter().position(|item| matches!(item, Late::Run(_)))? + end;
        // Copy-back also changes shared mappings and retires the declared ranges.
        let mut back = Vec::new();
        join_ranges(&mut back, items[..suffix].iter().filter_map(|item| match item {
            Late::Run(flight) => Some(
                flight
                    .back
                    .iter()
                    .flat_map(|(_, ranges)| ranges.iter().copied())
                    .chain(flight.texture_back_ranges.iter().copied()),
            ),
            _ => None,
        }).flatten());
        let dependent = items[suffix..].iter().rposition(|item| {
            let Late::Run(flight) = item else { return false };
            flight.back.iter().flat_map(|(_, ranges)| ranges).any(|&(a, b)| touches(&back, a, b))
                || flight.texture_back_ranges.iter().any(|&(a, b)| touches(&back, a, b))
                || flight.order.iter().any(|&i| {
                    flight.lists[i].host().deferred().copies.iter().any(|step| {
                        matches!(step, Step::Refresh(shadow, a, len) if !shadow.carded() && touches(&back, *a, a.saturating_add(*len)))
                    })
                })
                || flight.own.as_ref().is_some_and(|own| {
                    own.list().deferred().copies.iter().any(|step| {
                        matches!(step, Step::Refresh(shadow, a, len) if !shadow.carded() && touches(&back, *a, a.saturating_add(*len)))
                    })
                })
                || flight.card.as_ref().is_some_and(|card| card._synced.iter().any(|shadow| {
                    let (at, len) = shadow.span();
                    touches(&back, at as usize, (at + len) as usize)
                }))
        });
        if let Some(index) = dependent {
            end = suffix + index + 1;
        } else {
            return items[..suffix].iter().rev().find_map(|item| match item {
                Late::Run(flight) => Some((suffix, flight.fence)),
                _ => None,
            });
        }
    }
}

#[cfg(test)]
#[test]
fn fill_settles_through_the_last_writer_and_its_signals() {
    let run = |fence| Late::Run(Box::new(Flight {
        number: fence,
        fence,
        lists: Vec::new(),
        order: Vec::new(),
        card: None,
        back: Vec::new(),
        mirrors: Vec::new(),
        own: None,
        texture_back_ranges: Vec::new(),
        has_readbacks: false,
        recycled_lists: 0,
        write_trace: Vec::new(),
    }));
    let write = |at| Late::Write(at, crate::queue::Written::Value(1), 8);
    let items = [run(5), write(16), run(6), write(24), write(48), Late::Signal(0, 1), run(7), write(64)];
    assert_eq!(fill_prefix(&items, &[(16, 24)]), Some((2, 5)));
    assert_eq!(fill_prefix(&items, &[(16, 32)]), Some((6, 6)));
    assert_eq!(fill_prefix(&items, &[(16, 32), (64, 72)]), None);
}

#[cfg(test)]
#[test]
fn fill_prefix_extends_past_suffix_flight_with_overlapping_card_steps_refresh() {
    let Some(host) = host() else {
        return;
    };
    let backing = vec![0u8; 4096];
    let base = backing.as_ptr() as u64;
    let resource_id = base as usize ^ 0x5A5A;
    crate::shadow::register(resource_id, base, backing.len() as u64);
    let shadow = crate::shadow::find(base, backing.len() as u64).unwrap();
    assert!(!shadow.carded());

    let own_list = host.new_list().unwrap();
    shadow.refresh(&own_list, base + 512, 256);
    own_list.close();
    let (between, _) = host.shared_buffer(4096).unwrap();
    let taken = card_steps::Taken::from_list_for_test(own_list, between);

    let prefix_back = vec![(shadow.clone(), vec![(base as usize + 512, base as usize + 768)])];
    let unrelated_back = vec![(shadow.clone(), vec![(base as usize + 2048, base as usize + 2304)])];
    let make_run = |fence, back, own| {
        Late::Run(Box::new(Flight {
            number: fence,
            fence,
            lists: Vec::new(),
            order: Vec::new(),
            card: None,
            back,
            mirrors: Vec::new(),
            own,
            texture_back_ranges: Vec::new(),
            has_readbacks: false,
            recycled_lists: 0,
            write_trace: Vec::new(),
        }))
    };

    // Prefix writes [base+512..base+768); suffix `own.list` refreshes that exact range
    // on a PC-memory shadow -> partial settle must extend through suffix (returning None).
    let items_overlap = [
        make_run(10, prefix_back, None),
        Late::Signal(0, 1),
        make_run(11, Vec::new(), Some(taken)),
    ];
    assert_eq!(
        fill_prefix(&items_overlap, &[(base as usize + 512, base as usize + 768)]),
        None
    );

    // Disjoint range in prefix `back` does NOT force suffix settle.
    let own_list2 = host.new_list().unwrap();
    shadow.refresh(&own_list2, base + 512, 256);
    own_list2.close();
    let (between2, _) = host.shared_buffer(4096).unwrap();
    let taken2 = card_steps::Taken::from_list_for_test(own_list2, between2);
    let items_disjoint = [
        make_run(10, unrelated_back, None),
        Late::Signal(0, 1),
        make_run(11, Vec::new(), Some(taken2)),
    ];
    assert_eq!(
        fill_prefix(&items_disjoint, &[(base as usize + 2048, base as usize + 2304)]),
        Some((2, 10))
    );

    crate::shadow::unregister(resource_id, base);
    drop(backing);
}

/// With flights in the air, after the submission's write-watch asking:
/// whether `runs` refresh a range of a host copy that a flight's shaders
/// may write and that the title wrote since it was last copied. The
/// refresh leaves ranges shaders are writing alone (`Shadow::update`), so
/// the title's bytes there would reach the card a submission late.
fn stale_under_flights(refreshes: &[ShadowRefresh]) -> bool {
    let pending = || refreshes.iter().filter(|(shadow, _)| shadow.writes_pending());
    if late_exact() {
        // The title's bytes are put in beside the flights' writes; a
        // settle is still due where that could not be done. With `card_steps`
        // + `send_own`, short runs batch into one scatter dispatch.
        let mut runs_left = if card_steps::stage() > 0 { 4096 } else { 512 };
        return pending().any(|(shadow, ranges)| {
            ranges.iter().any(|&(from, to)| shadow.merge_under_writes(from, to - from, &mut runs_left))
        });
    }
    pending().any(|(shadow, ranges)| {
        ranges.iter().any(|&(from, to)| shadow.stale_under_writes(from, to - from))
    })
}

/// How many adjacent queued submissions (and total host lists) `victory-submit`
/// may coalesce into a single `Host::submit` pass (`VICTORY_JOIN_PARTS`,
/// default `8`; `VICTORY_JOIN_LISTS`, default `48`).
pub(crate) fn joins() -> (usize, usize) {
    static MOST: OnceLock<(usize, usize)> = OnceLock::new();
    let of = |name: &str| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
    };
    *MOST.get_or_init(|| {
        (
            of("VICTORY_JOIN_PARTS").unwrap_or(8).max(1),
            of("VICTORY_JOIN_LISTS").unwrap_or(48).max(1),
        )
    })
}

/// Whether `next` can be coalesced behind `ahead` into one `Host::submit`:
/// neither mutates title memory on the CPU (`Step::Copy` / `Step::Run`), and
/// nothing CPU-side in `next` reads what `ahead` writes on the GPU, reads back,
/// or writes at the bottom of the pipe.
pub(crate) fn joinable<'a>(
    ahead: impl Iterator<Item = &'a HostList>,
    next: &[&HostList],
) -> bool {
    let mutates_title = |list: &HostList| {
        list.deferred()
            .copies
            .iter()
            .any(|s| matches!(s, Step::Copy(..) | Step::Run(_)))
    };
    if next.iter().any(|l| mutates_title(l)) {
        return false;
    }
    let ahead: Vec<&HostList> = ahead.collect();
    if ahead.iter().any(|l| mutates_title(l)) {
        return false;
    }
    let mut written: Vec<(usize, usize)> = declared_writes(&ahead)
        .into_iter()
        .flat_map(|(_, ranges)| ranges)
        .collect();
    for list in &ahead {
        let deferred = list.deferred();
        for step in &deferred.copies {
            if let Step::CardOwns(_, ranges) = step {
                written.extend(ranges.iter().copied());
            }
        }
        written.extend(
            deferred
                .writes
                .iter()
                .map(|&(at, _, bytes)| (at, at.saturating_add(bytes))),
        );
        written.extend(
            deferred
                .backs
                .iter()
                .filter_map(|&(_, at, layout)| readback_range(at, layout)),
        );
    }
    let mut joined = Vec::new();
    join_ranges(&mut joined, written);
    blocked_by(&joined, next, false).is_none()
}

/// Whether a bottom-of-pipe write of `list` satisfies `wait`.
pub(crate) fn will_meet(list: &HostList, wait: &crate::list::ValueWait) -> bool {
    let (address, bytes) = wait.place();
    let deferred = list.deferred();
    let last = deferred
        .writes
        .iter()
        .rev()
        .find(|(at, _, n)| *at < address + bytes && address < *at + *n);
    matches!(
        last,
        Some((at, crate::queue::Written::Value(v), n))
            if *at == address && *n >= bytes && wait.holds_for(*v)
    )
}

/// A fence signal on a queue ([`late`]): goes behind the flights in the
/// air, if there are any, and is set when they are settled. Whether it
/// did; if not the caller sets the fence now.
pub(crate) fn late_signal(fence: usize, value: u64) -> bool {
    if !late() {
        return false;
    }
    let mut line = line();
    if line.line.is_empty() && !line.settling {
        return false;
    }
    line.line.push(Late::Signal(fence, value));
    LATE_STATS[14].fetch_add(1, Ordering::Relaxed);
    drop(line);
    // A signal alone (behind a settle under way) has no flight to wake
    // the helper thread for it.
    LINE_MOVED.notify_one();
    RELAY_MOVED.notify_one();
    true
}

/// A queue stands at `wait`, which memory does not meet now ([`late`]):
/// whether it is met once the flights in the air have run. A flight's
/// bottom-of-pipe write of a value that meets it says yes without a wait
/// for the card: the part behind the wait goes to the card behind that
/// flight, which is the order the wait asks for. If the flights may write
/// the value in a way not known here (shaders, a timestamp, another
/// width), they are settled and memory is asked again.
/// Non-blocking check for [`late_met`]; `None` means flights must be settled
/// first before checking memory.
pub(crate) fn late_met_known(wait: &crate::list::ValueWait) -> Option<bool> {
    let (address, bytes) = wait.place();
    let line = line();
    if late_recycle() == 2 && touches(&line.readbacks, address, address.saturating_add(bytes)) {
        return None;
    }
    if line.line.is_empty() && line.in_hand.is_empty() {
        return Some(false);
    }
    let mut unsure = touches(&line.written, address, address + bytes);
    let writes = line
        .in_hand
        .iter()
        .map(|(at, what, n)| (at, what, n))
        .chain(line.line.iter().filter_map(|item| match item {
            Late::Write(at, what, n) => Some((at, what, n)),
            _ => None,
        }));
    for (at, what, n) in writes {
        if *at >= address + bytes || address >= *at + *n {
            continue;
        }
        match what {
            crate::queue::Written::Value(v) if *at == address && *n >= bytes => {
                if wait.holds_for(*v) {
                    LATE_STATS[13].fetch_add(1, Ordering::Relaxed);
                    return Some(true);
                }
            }
            _ => unsure = true,
        }
    }
    if !unsure {
        return Some(false);
    }
    None
}

pub(crate) fn late_met(wait: &crate::list::ValueWait) -> bool {
    if let Some(met) = late_met_known(wait) {
        return met;
    }
    settle_now(WHY_VALUE);
    wait.met()
}

/// Settles the flights in the air, if any ([`Host::settle`]), for reason
/// `why` (one of the `WHY_` places). Not from inside a submission.
pub(crate) fn settle_now(why: usize) {
    // Drain async-submit lane BEFORE acquiring `host.submitted` (no-op on
    // `victory-submit` itself) so blocking fence waits, read-backs, and
    // resizes always observe all queued submissions without deadlocking.
    crate::queue::before_sync();
    if !late() {
        return;
    }
    let Some(host) = host() else {
        return;
    };
    let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
    host.settle(&mut submitted, why);
}

/// [`settle_now`] at a present, and for a fence the title blocks on.
/// Origins of `WHY_SYNC` settles since the last frame-rate line:
/// `[0]` place_split_settle, `[1]` place_split_err, `[2]` sweep_1500ms,
/// `[3]` submit_non_late, `[4]` present_or_resize.
static SYNC_ORIGINS: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

pub(crate) fn settle_for_present() {
    SYNC_ORIGINS[4].fetch_add(1, Ordering::Relaxed);
    settle_now(WHY_SYNC);
}
pub(crate) fn settle_for_fence() {
    settle_now(WHY_FENCE);
}

fn parse_dynamic_wait(v: Option<&std::ffi::OsStr>) -> bool {
    v.is_none_or(|v| v != "0")
}

/// Whether a draw/dispatch temporarily out of dynamic descriptor slots waits
/// for in-flight flights to release slots (`VICTORY_DYNAMIC_WAIT=0` disables).
fn dynamic_wait() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_dynamic_wait(std::env::var_os("VICTORY_DYNAMIC_WAIT").as_deref()))
}

fn parse_dynamic_wait_ms(v: Option<&str>) -> u64 {
    v.and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(500)
        .clamp(10, 1500)
}

fn dynamic_wait_ms() -> u64 {
    static MS: OnceLock<u64> = OnceLock::new();
    *MS.get_or_init(|| parse_dynamic_wait_ms(std::env::var("VICTORY_DYNAMIC_WAIT_MS").ok().as_deref()))
}

/// `[asked, wait_us, recovered_landing, settled_fallback, still_exhausted]`
static DYNAMIC_WAITS: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Waits for dynamic descriptor slots to be released by in-flight or queued
/// GPU work without holding `host.submitted`.
///
/// Immediately returns `None` when `need == 0`, `need > cap`, `!dynamic_wait()`,
/// the D3D12 device is removed, or there is neither in-flight nor queued work
/// capable of freeing slots (preventing self-deadlock on unsubmitted lists).
pub(crate) fn wait_for_slots<T>(
    need: u32,
    cap: u32,
    mut try_take: impl FnMut() -> Option<T>,
) -> Option<T> {
    if need == 0 || need > cap || !dynamic_wait() {
        return None;
    }
    let started = std::time::Instant::now();
    let max_wait = std::time::Duration::from_millis(dynamic_wait_ms());
    let mut last_epoch = crate::descriptor::host::dynamic_released_epoch();
    DYNAMIC_WAITS[0].fetch_add(1, Ordering::Relaxed);
    loop {
        if let Some(got) = try_take() {
            DYNAMIC_WAITS[1].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
            DYNAMIC_WAITS[2].fetch_add(1, Ordering::Relaxed);
            return Some(got);
        }
        // SAFETY: plain device-removal check on a live D3D12 device.
        if host().is_some_and(|h| unsafe { h.device.GetDeviceRemovedReason() }.is_err()) {
            DYNAMIC_WAITS[1].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
            DYNAMIC_WAITS[4].fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let has_in_flight = {
            let l = line();
            !l.line.is_empty() || l.settling || !l.landed.is_empty()
        };
        let has_queued = crate::queue::queued() > 0;
        if !has_in_flight && !has_queued {
            if crate::descriptor::host::dynamic_released_epoch() != last_epoch
                && let Some(got) = try_take()
            {
                DYNAMIC_WAITS[1]
                    .fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
                DYNAMIC_WAITS[2].fetch_add(1, Ordering::Relaxed);
                return Some(got);
            }
            DYNAMIC_WAITS[1].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
            DYNAMIC_WAITS[4].fetch_add(1, Ordering::Relaxed);
            return None;
        }
        if started.elapsed() >= max_wait {
            DYNAMIC_WAITS[1].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
            DYNAMIC_WAITS[4].fetch_add(1, Ordering::Relaxed);
            return None;
        }
        if relay() {
            let l = line();
            let waiting_land = !l.line.is_empty() || l.settling;
            let has_landed = !l.landed.is_empty();
            if waiting_land {
                let wait_for = max_wait
                    .saturating_sub(started.elapsed())
                    .min(std::time::Duration::from_millis(2));
                if !wait_for.is_zero() {
                    let _ = LINE_LANDED
                        .wait_timeout(l, wait_for)
                        .unwrap_or_else(|e| e.into_inner());
                }
            } else {
                drop(l);
                let epoch = crate::descriptor::host::dynamic_released_epoch();
                if epoch != last_epoch {
                    last_epoch = epoch;
                    continue;
                }
                if has_landed || crate::queue::queued() > 0 {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }
        } else {
            DYNAMIC_WAITS[3].fetch_add(1, Ordering::Relaxed);
            settle_for_fence();
            let got = try_take();
            DYNAMIC_WAITS[1].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
            if got.is_none() {
                DYNAMIC_WAITS[4].fetch_add(1, Ordering::Relaxed);
            }
            return got;
        }
    }
}

fn dynamic_wait_line(frames: f64) {
    let w = [0, 1, 2, 3, 4].map(|i| DYNAMIC_WAITS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    let low = crate::descriptor::host::DYNAMIC_LOW[0].swap(u32::MAX, Ordering::Relaxed);
    if low == u32::MAX && w[0] <= 0.0 {
        return;
    }
    tracing::info!(
        "dynamic descriptor slots: fewest free {} of {}; per frame {:.2} draws waited {:.1} ms \
         ({:.2} recovered after landing, {:.2} settled fallback, {:.2} exhausted; \
         VICTORY_DYNAMIC_WAIT={} timeout={}ms)",
        if low == u32::MAX { 0 } else { low },
        crate::descriptor::host::DYNAMIC_LOW[1].load(Ordering::Relaxed),
        w[0],
        w[1] / 1000.0,
        w[2],
        w[3],
        w[4],
        if !dynamic_wait() {
            "off"
        } else if relay() {
            "on"
        } else {
            "settle"
        },
        dynamic_wait_ms(),
    );
}

/// Resets the host lists of settled flights and keeps them for reuse, retiring
/// their held uploads/state through `bury_lag` on the unified reaper contour.
fn land() {
    let landed = std::mem::take(&mut line().landed);
    for (lists, order) in landed {
        crate::reaper::recycle_landed(lists, order);
    }
}

/// The thread that settles the flights once the card has run them all
/// ([`late`]): without it a bottom-of-pipe write would reach the title only
/// at the next call that settles, and a title thread that polls such a
/// value while the submitting thread waits for that thread would never
/// see it.
fn late_helper() {
    use windows_sys::Win32::System::Threading::THREAD_PRIORITY_ABOVE_NORMAL;
    crate::cores::keep_on_fast_cores("victory-late-wait");
    crate::cores::priority_if_asked("victory-late-wait", THREAD_PRIORITY_ABOVE_NORMAL);
    let Some(host) = host() else {
        return;
    };
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        tracing::warn!("no event for the thread that settles submissions sent ahead");
        return;
    };
    loop {
        let target = {
            let mut line = line();
            loop {
                if line.poke {
                    line.poke = false;
                    break None;
                }
                // (With the relay the flights are another thread's.)
                if !relay() && !line.line.is_empty() && !line.settling {
                    break Some(line.target);
                }
                line = LINE_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
            }
        };
        let Some(target) = target else {
            land();
            crate::queue::release_held(false);
            continue;
        };
        // The card first, without the submission lock: the submitting
        // thread prepares and sends meanwhile.
        host.wait_for_fence(&host.fence, event, target, |completed| {
            host.dump_late_line_pre_watchdog("late_helper", target, completed);
        })
        .unwrap_or_else(|e| {
            // SAFETY: plain completed-value query on live fence.
            let raw_completed = unsafe { host.fence.GetCompletedValue() };
            let completed = if raw_completed == u64::MAX { 0 } else { raw_completed };
            let (removal, notes, ops) = {
                let guard = line();
                let runs = collect_late_runs(&guard, completed, target);
                (host.removal_data(&runs), last_notes(&runs), last_ops(&runs))
            };
            fail(format_args!(
                "could not wait for late fence {target} ({e}){removal}{notes}{ops}"
            ))
        });
        {
            let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
            // Something newer went up meanwhile: the card is waited for
            // again, the submitting thread is not held up for it.
            if line().target != target {
                continue;
            }
            host.settle(&mut submitted, WHY_CARD_DONE);
        }
        land();
        crate::queue::release_held(false);
    }
}

fn collect_late_runs(line: &Line, completed: u64, target: u64) -> Vec<&HostList> {
    let gather = |pred: &dyn Fn(&Flight) -> bool| -> Vec<&HostList> {
        line.line
            .iter()
            .filter_map(|item| match item {
                Late::Run(flight) if pred(flight) => Some(flight),
                _ => None,
            })
            .flat_map(|flight| flight.order.iter().map(|&i| flight.lists[i].host()))
            .collect()
    };
    let in_range = gather(&|f| f.fence > completed && f.fence <= target);
    if !in_range.is_empty() {
        return in_range;
    }
    let pending = gather(&|f| f.fence > completed);
    if !pending.is_empty() {
        return pending;
    }
    gather(&|_| true)
}

/// Starts the threads of [`late`], once: the one that settles flights when
/// the card has run them and looks at what queues hold, and with [`relay`]
/// the one that lands flights.
fn late_threads() {
    static HELPER: std::sync::Once = std::sync::Once::new();
    HELPER.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("victory-late-wait".into()).spawn(late_helper) {
            tracing::warn!(error = %e, "no thread to settle submissions sent ahead: they are settled by the calls that follow");
        }
        tracing::info!(
            most = late_most(),
            writes = late_writes(),
            "submissions are sent to the card without a wait for each (VICTORY_LATE_WAIT=1)"
        );
        if relay() {
            // Without it nothing would ever land.
            if let Err(e) = std::thread::Builder::new().name("victory-relay".into()).spawn(relay_worker) {
                fail(format_args!("no thread to land submissions sent ahead (VICTORY_RELAY=1): {e}"));
            }
            tracing::info!(
                exact = relay_exact(),
                "what shaders wrote is copied back by a thread of its own, beside the submitting thread (VICTORY_RELAY=1)"
            );
        }
    });
}

/// With [`relay`]: waits until `done` says so of the line, looked at each
/// time flights have landed. Counted as a settle for `why`, and its time
/// as waiting for the card. The caller may hold the submission lock: the
/// thread that lands flights never takes it.
fn relay_wait(why: usize, done: impl Fn(&Line) -> bool) {
    let mut line = line();
    if done(&line) {
        return;
    }
    add_settle_count(why);
    let was_working = working(false);
    let waiting = std::time::Instant::now();
    while !done(&line) {
        line = LINE_LANDED.wait(line).unwrap_or_else(|e| e.into_inner());
    }
    drop(line);
    stood(waiting);
    working(was_working);
    let us = waiting.elapsed().as_micros() as u64;
    add_settle_wait(why, us);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RelayCopyQueueMode {
    Off,
    On,
    Alt,
}

impl RelayCopyQueueMode {
    fn label(self) -> &'static str {
        match self {
            RelayCopyQueueMode::Off => "off",
            RelayCopyQueueMode::On => "on",
            RelayCopyQueueMode::Alt => "alt",
        }
    }
}

fn parse_relay_copy_queue_mode(value: Option<&str>) -> RelayCopyQueueMode {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false") => RelayCopyQueueMode::Off,
        Some("alt") => RelayCopyQueueMode::Alt,
        Some("1" | "on" | "true") | None => RelayCopyQueueMode::On,
        Some(_) => RelayCopyQueueMode::On,
    }
}

fn relay_copy_queue_mode() -> RelayCopyQueueMode {
    static MODE: OnceLock<RelayCopyQueueMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        parse_relay_copy_queue_mode(std::env::var("VICTORY_RELAY_COPY_QUEUE").ok().as_deref())
    })
}

fn relay_copy_queue_active_at(mode: RelayCopyQueueMode, elapsed_ms: u64) -> bool {
    match mode {
        RelayCopyQueueMode::Off => false,
        RelayCopyQueueMode::On => true,
        RelayCopyQueueMode::Alt => (elapsed_ms / 20_000).is_multiple_of(2),
    }
}

/// Separate readback counters for `VICTORY_RELAY_COPY_QUEUE`:
/// `[copy_count, copy_us, copy_bytes, direct_count, direct_us, direct_bytes]`.
static RELAY_COPY_STATS: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// What the thread that lands flights fetches card copies' pieces with
/// ([`relay`]): a list, a fence and an event of its own (the host's are
/// behind the submission lock).
struct RelayFetch {
    list: Prelude,
    /// True when `list` was created as `D3D12_COMMAND_LIST_TYPE_COPY` for
    /// `Host::copy_queue`.
    copy_queue: bool,
    fence: ID3D12Fence,
    event: HANDLE,
    /// The last value signalled on `fence`.
    sent: u64,
}

impl Drop for RelayFetch {
    fn drop(&mut self) {
        if !self.event.is_invalid() {
            // SAFETY: `self.event` belongs solely to this `RelayFetch`.
            unsafe {
                let _ = windows::Win32::Foundation::CloseHandle(self.event);
            }
        }
    }
}

#[derive(Default)]
struct RelayFetches {
    copy: Option<RelayFetch>,
    direct: Option<RelayFetch>,
    /// Shared readback buffer (reused across `alt` mode switches).
    buffer: Option<(ID3D12Resource, usize, u64)>,
}

/// The thread that lands flights ([`relay`]): as soon as the card has run
/// the first flights of the line it takes them, with what follows them,
/// and does what they left to do ([`Host::relay_land`]); else it waits for
/// the card, or for a flight. It takes neither the submission lock nor
/// anything a caller of [`Host::settle`] may hold: resetting the landed
/// lists and looking at what queues hold are left to [`late_helper`].
fn relay_worker() {
    use windows_sys::Win32::System::Threading::THREAD_PRIORITY_ABOVE_NORMAL;
    crate::cores::keep_on_fast_cores("victory-relay");
    crate::cores::priority_if_asked("victory-relay", THREAD_PRIORITY_ABOVE_NORMAL);
    let Some(host) = host() else {
        return;
    };
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        fail(format_args!("no event for the thread that lands submissions sent ahead (VICTORY_RELAY=1)"));
    };
    let mut fetch = RelayFetches::default();
    loop {
        let next = {
            let mut line = line();
            loop {
                if line.line.is_empty() {
                    line = RELAY_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
                    continue;
                }
                let fences: Vec<Option<u64>> = line
                    .line
                    .iter()
                    .map(|l| match l {
                        Late::Run(flight) => Some(flight.fence),
                        _ => None,
                    })
                    .collect();
                // SAFETY: a plain query.
                let completed = unsafe { host.fence.GetCompletedValue() };
                // D3D12 returns `u64::MAX` after device removal: never treat
                // unexecuted flights as completed on a removed device.
                let completed = if completed == u64::MAX { 0 } else { completed };
                let n = landable(&fences, completed);
                if n == 0 {
                    // The first thing is a flight the card has not run.
                    break Err(fences[0].unwrap_or(0));
                }
                line.settling = true;
                let items: Vec<Late> = line.line.drain(..n).collect();
                line.in_hand = items
                    .iter()
                    .filter_map(|l| match l {
                        Late::Write(at, what, bytes) => Some((*at, *what, *bytes)),
                        _ => None,
                    })
                    .collect();
                if card_steps::stage() > 0 {
                    line.landing = card_steps::writers(&items);
                    line.landing_mirrors = card_steps::mirrors(&items);
                }
                break Ok(items);
            }
        };
        match next {
            Ok(items) => host.relay_land(items, &mut fetch),
            Err(target) => {
                let waiting = std::time::Instant::now();
                host.wait_for_fence(&host.fence, event, target, |completed| {
                    host.dump_late_line_pre_watchdog("relay_worker", target, completed);
                })
                .unwrap_or_else(|e| fail(format_args!("could not wait for relay fence {target} ({e})")));
                RELAY_STATS[2].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
        }
    }
}

/// [`relay`]: what shaders wrote to the declared ranges `back` of copies
/// in the PC's memory goes into title memory. As [`hand_back`], each byte
/// once, the pieces that differ found on several threads; but the merge is
/// `Shadow::relay_merge`, which does not write the copy, and the ranges
/// are not done with here (each flight's are, afterwards).
fn relay_hand_back(back: &[Declared]) {
    let mut work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    for (shadow, declared) in back {
        if shadow.carded() {
            continue;
        }
        let mut spans: Vec<(usize, usize)> = Vec::new();
        join_ranges(&mut spans, declared.iter().copied());
        for &(from, to) in &spans {
            shadow.relay_compared(from, to - from);
        }
        work.extend(spans.into_iter().map(|(from, to)| (shadow.clone(), from, to)));
    }
    if work.is_empty() {
        return;
    }
    #[cfg(feature = "diagnostics")]
    let scanning = std::time::Instant::now();
    // Looked through without a lock: a piece that changes meanwhile (a
    // later flight writing, the title's bytes going in) is found now or by
    // that flight's landing, and the merge looks again under the lock.
    let found = crate::shadow::find_all(&work);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::BackScanUs, scanning.elapsed().as_micros() as u64);
    let (mut now, mut title) = (Vec::new(), Vec::new());
    for ((shadow, from, to), found) in work.iter().zip(found) {
        let mut written = 0;
        for (at, n) in found {
            written += shadow.relay_merge(at, n, &mut now, &mut title);
        }
        add_copy_back_bytes(written as u64);
        crate::wc::back(*from, written as u64);
        #[cfg(feature = "diagnostics")]
        crate::copystat::compared(*from, to - from, written);
        let _ = (from, to);
    }
}

/// For the frame-rate line, with [`late`]: what the line of flights did
/// per frame since the last one.
fn late_line(frames: f64) {
    if !late() {
        return;
    }
    let s: Vec<f64> = LATE_STATS.iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    tracing::info!(
        "submissions sent ahead per frame: {:.1} in {:.1} settles ({:.1} flights each time), {:.1} ms waiting for the card in them; \
         settled for: a synchronous submission or present {:.1}, the card had run them {:.1}, a wait for a memory value {:.1}, \
         title memory changed under shader writes {:.1}, title memory read {:.1} (by a buffer copy {:.1}, a fill of upload memory {:.1}, \
         a texture {:.1}), a step of ours {:.1}, {} lists in the air {:.1}, \
         bottom-of-pipe writes (VICTORY_LATE_WAIT_WRITES=0) {:.1}, a blocking fence wait {:.1}; \
         {:.1} waits for memory values met by a flight's bottom-of-pipe write, {:.1} fence signals set behind flights",
        s[0],
        s[1],
        if s[1] > 0.0 { s[11] / s[1] } else { 0.0 },
        s[12] / 1000.0,
        s[WHY_SYNC],
        s[WHY_CARD_DONE],
        s[WHY_VALUE],
        s[WHY_STALE],
        s[WHY_READ],
        s[15],
        s[16],
        s[17],
        s[WHY_RUN],
        late_most(),
        s[WHY_MOST],
        s[WHY_WRITES],
        s[WHY_FENCE],
        s[13],
        s[14],
    );
    {
        let w: Vec<f64> = LATE_WAITED.iter().map(|w| w.swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames).collect();
        let o: [u64; 5] = [0, 1, 2, 3, 4].map(|i| SYNC_ORIGINS[i].swap(0, Ordering::Relaxed));
        tracing::info!(
            "of the waiting for the card in settles, per frame, by what settled: a synchronous submission or present {:.1} ms, \
             the card had run them {:.1}, a wait for a memory value {:.1}, title memory changed under shader writes {:.1}, \
             title memory read {:.1}, a step of ours {:.1}, lists in the air {:.1}, bottom-of-pipe writes {:.1}, a blocking fence wait {:.1}",
            w[WHY_SYNC],
            w[WHY_CARD_DONE],
            w[WHY_VALUE],
            w[WHY_STALE],
            w[WHY_READ],
            w[WHY_RUN],
            w[WHY_MOST],
            w[WHY_WRITES],
            w[WHY_FENCE],
        );
        if o.iter().any(|&v| v > 0) {
            tracing::info!(
                "[WHY_SYNC origins] place_split={} split_err={} sweep_1500ms={} submit_sync={} present_resize={}",
                o[0], o[1], o[2], o[3], o[4],
            );
        }
    }
    let cap = std::mem::take(&mut *LATE_CAP_STATS.lock().unwrap_or_else(|e| e.into_inner()));
    if cap.samples > 0 || cap.avoided > 0 {
        tracing::info!(
            "[LATE CAP] limit={} samples={} lists_done={}/{} fence_wait={:.2} ms/frame copy_back={:.2} ms/frame avoided={} recycled_lists={} readback_fallbacks={} avoided_with_readbacks={}",
            late_most(),
            cap.samples,
            cap.completed,
            cap.lists,
            cap.wait_us as f64 / 1000.0 / frames,
            cap.copy_us as f64 / 1000.0 / frames,
            cap.avoided,
            cap.recycled,
            cap.readback_fallbacks,
            cap.avoided_with_readbacks,
        );
    }
    if relay() {
        let r: Vec<f64> = RELAY_STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        let rc: [u64; 6] = std::array::from_fn(|i| RELAY_COPY_STATS[i].swap(0, Ordering::Relaxed));
        let mode = relay_copy_queue_mode();
        let copy_active = host().is_some_and(|h| h.copy_queue.is_some())
            && relay_copy_queue_active_at(mode, now_ms());
        tracing::info!(
            "the relay per frame (VICTORY_RELAY=1): {:.1} flights landed in {:.1} landings by the thread that copies back, \
             beside the submitting thread; that thread waited {:.1} ms for the card with nothing to land and {:.1} ms for \
             fetches of card copies' pieces, and was {:.1} ms landing in all (the frame line's \"copying back\" is its time; \
             \"settles\" above are waits of other threads for it); VICTORY_RELAY_COPY_QUEUE={} (active={}): \
             copy(n={} {:.2} ms {:.1} MiB) direct(n={} {:.2} ms {:.1} MiB)",
            r[1],
            r[0],
            r[2] / 1000.0,
            r[3] / 1000.0,
            r[4] / 1000.0,
            mode.label(),
            copy_active,
            rc[0],
            rc[1] as f64 / 1000.0,
            rc[2] as f64 / (1u64 << 20) as f64,
            rc[3],
            rc[4] as f64 / 1000.0,
            rc[5] as f64 / (1u64 << 20) as f64,
        );
    }
    if late_exact() {
        let [pages, runs, bytes] = crate::shadow::merged_stats().map(|n| n as f64 / frames);
        tracing::info!(
            "title bytes put in under flights' shader writes per frame (VICTORY_LATE_WAIT=2): {pages:.0} pages looked at, \
             {runs:.0} changed runs, {:.2} MB",
            bytes / (1 << 20) as f64
        );
    }
}

#[cfg(test)]
mod late_tests {
    use super::{continues, join_ranges, touches};

    /// Copies join only when both ends continue and the whole does not
    /// overlap itself.
    #[test]
    fn copies_join_only_end_to_end_and_apart() {
        // (destination, source, bytes)
        assert!(continues((1000, 5000, 16), (1016, 5016, 32)));
        assert!(continues((5000, 1000, 16), (5016, 1016, 32)));
        // A gap, or only one side continues.
        assert!(!continues((1000, 5000, 16), (1020, 5016, 32)));
        assert!(!continues((1000, 5000, 16), (1016, 5020, 32)));
        assert!(!continues((1000, 5000, 16), (1000, 5000, 16)));
        // Together they would overlap: the second reads what the first wrote.
        assert!(!continues((1000, 1016, 16), (1016, 1032, 16)));
        assert!(!continues((1016, 1000, 16), (1032, 1016, 16)));
        // They touch without overlapping.
        assert!(continues((1000, 1032, 16), (1016, 1048, 16)));
        assert!(!continues((usize::MAX - 8, 0, 8), (0, 8, 8)));
    }

    /// Ranges are found by what they hold, not by where they start, and a
    /// range that only touches another's end does not touch it.
    #[test]
    fn ranges_touch_where_they_overlap() {
        let mut ranges = Vec::new();
        join_ranges(&mut ranges, [(40, 50), (10, 20), (20, 25), (45, 60), (7, 7)]);
        assert_eq!(ranges, [(10, 25), (40, 60)]);
        join_ranges(&mut ranges, [(25, 40)]);
        assert_eq!(ranges, [(10, 60)]);
        let ranges = [(10usize, 25usize), (40, 60), (100, 101)];
        for (from, to, hit) in [
            (0, 10, false),
            (0, 11, true),
            (24, 25, true),
            (25, 40, false),
            (25, 41, true),
            (59, 200, true),
            (60, 100, false),
            (100, 101, true),
            (101, 500, false),
            (30, 30, false),
            (50, 50, false),
        ] {
            assert_eq!(touches(&ranges, from, to), hit, "{from}..{to}");
        }
        assert!(!touches(&[], 0, usize::MAX));
    }
}

/// Whether a title buffer copy that continues the one recorded before it
/// in its list becomes one step with it (`VICTORY_JOIN_COPIES=1`; off by
/// default).
///
/// Each copy is done at submission through the kernel, which reports a
/// page that is not there instead of faulting (`copy_mapped`), tells the
/// write watch and the guards, and ends the refreshes gathered so far: a
/// call into the kernel for some 480 bytes, 14,042 times a frame in run 86
/// (6.8 MB; "moves 19 ms" with the refreshes' own reads). How many of them
/// continue the one before is counted either way and said on its own line
/// with the frame rate; the switch is worth that many kernel calls.
///
/// Joined, the same bytes move: [`continues`] joins only copies whose
/// ranges, taken together, do not overlap, and nothing is recorded between
/// two steps that follow each other. What differs: a page that is not
/// mapped now fails the joined copy as a whole (it then goes page by page,
/// zeros for what cannot be read, as a single copy does), where before
/// only the copy that held it did.
fn join_copies() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_JOIN_COPIES").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line: title buffer copies recorded, and those
/// that continue the one before ([`join_copies`]).
static COPIES_JOINED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether the copy `next` (destination, source, bytes) goes on exactly
/// where `last` ended, source and destination both, and the two as one do
/// not overlap (source over destination): then one copy of both moves the
/// bytes the two would move in turn.
fn continues(last: (usize, usize, usize), next: (usize, usize, usize)) -> bool {
    let ((d, s, n), (dst, src, len)) = (last, next);
    let Some(all) = n.checked_add(len) else {
        return false;
    };
    d.checked_add(n) == Some(dst)
        && s.checked_add(n) == Some(src)
        && (d.checked_add(all).is_some_and(|end| end <= s) || s.checked_add(all).is_some_and(|end| end <= d))
}

/// Collects `Step::GpuWrite` ranges across a submission in a single pass.
#[derive(Default)]
struct SubmissionWrites {
    all: Vec<Declared>,
    index: crate::turbo::FastMap<usize, usize>,
}

impl SubmissionWrites {
    fn push(
        &mut self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        let range = (address, address + len);
        if let Some(&at) = self.index.get(&key) {
            let ranges = &mut self.all[at].1;
            if !ranges.contains(&range) {
                ranges.push(range);
            }
        } else {
            let at = self.all.len();
            self.index.insert(key, at);
            self.all.push((shadow.clone(), vec![range]));
        }
    }
}

/// The ranges the shaders of `runs` may write, per host copy, as declared.
/// One list's lock at a time: a submission may name a list twice.
fn declared_writes(runs: &[&HostList]) -> Vec<Declared> {
    let mut writes = SubmissionWrites::default();
    for list in runs {
        for step in &list.deferred().copies {
            if let Step::GpuWrite(shadow, address, len, _) = step {
                writes.push(shadow, *address, *len);
            }
        }
    }
    writes.all
}

/// After `list` has run: the texels its read-backs copied into host
/// buffers of ours go to the title's memory (`HostList::defer_read_back`).
///
/// A submission that is waited for did this itself. One sent ahead
/// ([`late`]) did not, at any stage: the flights' lists were settled
/// without it, so the title read a buffer nobody wrote, as before read-backs
/// were made (the exposure metering's two small float targets, every frame).
fn read_backs(list: &HostList) {
    for back in &list.deferred().texture_backs {
        crate::texback::land(back);
    }
    for (buffer, at, [row, rows, pitch]) in &list.deferred().backs {
        let mut data = std::ptr::null_mut();
        // SAFETY: a read-back buffer of ours, written by the list that has
        // run; the title's destination holds every row (checked when the
        // copy was recorded).
        unsafe {
            if buffer.Map(0, None, Some(&mut data)).is_ok() && !data.is_null() {
                let from = data.cast::<u8>().cast_const();
                for line in 0..*rows {
                    std::ptr::copy_nonoverlapping(from.add(line * row.next_multiple_of(256)), (*at as *mut u8).add(line * pitch), *row);
                }
                buffer.Unmap(0, None);
            }
        }
    }
}

/// After the card ran what declared `back`: what shaders wrote there goes
/// into title memory, and the ranges are done with.
fn hand_back(back: &[Declared]) {
    if crate::shadow::wide_back() {
        // Every range first (the pieces that differ, found on several
        // threads), then the merges, in order, as below.
        let mut work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
        for (shadow, declared) in back {
            if shadow.carded() {
                continue;
            }
            let mut sorted = declared.clone();
            sorted.sort_unstable();
            let mut spans: Vec<(usize, usize)> = Vec::new();
            for (from, to) in sorted {
                match spans.last_mut() {
                    Some(last) if from <= last.1 => last.1 = last.1.max(to),
                    _ => spans.push((from, to)),
                }
            }
            work.extend(spans.into_iter().map(|(from, to)| (shadow.clone(), from, to)));
        }
        #[cfg(feature = "diagnostics")]
        let scanning = std::time::Instant::now();
        let found = crate::shadow::find_all(&work);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackScanUs, scanning.elapsed().as_micros() as u64);
        for ((shadow, from, to), found) in work.iter().zip(found) {
            let written = shadow.copy_back_with(*from, to - from, Some(found));
            add_copy_back_bytes(written as u64);
            crate::wc::back(*from, written as u64);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(*from, to - from, written);
        }
        for (shadow, declared) in back {
            shadow.copy_back_done(declared);
        }
        return;
    }
    for (shadow, declared) in back {
        if shadow.carded() {
            // Done before (`Host::card_back`).
            shadow.copy_back_done(declared);
            continue;
        }
        // Each byte compared once: the world declares dozens of views
        // of its 174 MB heap that overlap almost entirely, and comparing
        // every one whole was gigabytes a frame (0.3-0.5 s) for the few
        // MB shaders wrote. Only ranges that overlap or touch are
        // joined: what lies between two was not given to shaders (the
        // snapshot does not hold it).
        let mut sorted = declared.clone();
        sorted.sort_unstable();
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for (from, to) in sorted {
            match spans.last_mut() {
                Some(last) if from <= last.1 => last.1 = last.1.max(to),
                _ => spans.push((from, to)),
            }
        }
        for (from, to) in spans {
            let written = shadow.copy_back(from, to - from);
            add_copy_back_bytes(written as u64);
            crate::wc::back(from, written as u64);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(from, to - from, written);
        }
        shadow.copy_back_done(declared);
    }
}

impl Host {
    /// Whether the host runs mesh shaders at shader model 6.6 (translated
    /// mesh shaders need both); logged once.
    pub(crate) fn mesh_shaders(&self) -> bool {
        static MESH: OnceLock<bool> = OnceLock::new();
        *MESH.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
            let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
                HighestShaderModel: D3D_SHADER_MODEL_6_6,
            };
            // SAFETY: each query writes its own structure of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS7,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
                    && self
                        .device
                        .CheckFeatureSupport(
                            D3D12_FEATURE_SHADER_MODEL,
                            (&raw mut model).cast(),
                            size_of_val(&model) as u32,
                        )
                        .is_ok()
            };
            let mesh = ok
                && options.MeshShaderTier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED
                && model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0;
            tracing::info!(mesh, "host mesh shader support");
            mesh
        })
    }

    /// Whether the host GPU supports the depth bounds test; logged once.
    pub(crate) fn depth_bounds(&self) -> bool {
        static BOUNDS: OnceLock<bool> = OnceLock::new();
        *BOUNDS.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS2::default();
            // SAFETY: writes `options` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS2,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let supported = ok && options.DepthBoundsTestSupported.as_bool();
            tracing::info!(supported, "host depth bounds support");
            supported
        })
    }

    /// A new list, open for recording.
    pub(crate) fn new_list(&self) -> windows::core::Result<HostList> {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let before = private_bytes();
        let list = self.make_list();
        LISTS[0].fetch_add(1, Ordering::Relaxed);
        // (May shrink while a list is made, on another thread's account:
        // added as it is, the sum is what counts.)
        #[cfg(feature = "diagnostics")]
        LISTS[2].fetch_add(private_bytes().wrapping_sub(before), Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::HostLists, 1);
            add(C::HostListNs, started.elapsed().as_nanos() as u64);
        }
        list
    }

    /// An allocator and a closed list for a prelude.
    fn make_prelude(&self) -> Option<Prelude> {
        // SAFETY: plain object creation.
        let made: windows::core::Result<Prelude> = unsafe {
            (|| {
                let allocator: ID3D12CommandAllocator =
                    self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                let list: ID3D12GraphicsCommandList =
                    self.device
                        .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                list.Close()?;
                Ok((allocator, list))
            })()
        };
        LISTS[1].fetch_add(1, Ordering::Relaxed);
        match made {
            Ok(prelude) => Some(prelude),
            Err(e) => {
                tracing::warn!(error = %e, "no host list for a prelude");
                None
            }
        }
    }

    fn make_list(&self) -> windows::core::Result<HostList> {
        // SAFETY: plain object creation.
        unsafe {
            let allocator: ID3D12CommandAllocator = self
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList = self.device.CreateCommandList(
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &allocator,
                None,
            )?;
            if let Some(ext) = &self.intel_ext
                && ext.breadcrumbs_enabled()
            {
                let seq = LISTS[0].load(Ordering::Relaxed);
                ext.set_event_marker(
                    &list,
                    crate::igdext::INTC_EVENT_MARKER_BEGIN,
                    &format!("host-list-new:{seq}"),
                );
            }
            let list4 = list.cast::<ID3D12GraphicsCommandList4>().ok();
            Ok(HostList {
                allocator,
                list,
                list4,
                render_pass: Mutex::default(),
                render_pass_open: AtomicBool::new(false),
                has_pending_buffer_barriers: AtomicBool::new(false),
                has_pending_clears: AtomicBool::new(false),
                deferred: Mutex::default(),
                coming: Mutex::default(),
                picks: Mutex::default(),
                scratch: Mutex::default(),
                states: Mutex::default(),
                buffers: Mutex::default(),
                twins: Mutex::default(),
                plane_bindings_dirty: AtomicBool::new(false),
                pipelines: Mutex::default(),
                ops: Mutex::default(),
                budget: OnceLock::new(),
                indirect_args: Mutex::default(),
                compaction: Mutex::default(),
                place_between: Mutex::default(),
                has_placed_writes: AtomicBool::new(false),
                has_twins: AtomicBool::new(false),
                texture_state_epoch: std::sync::atomic::AtomicU64::new(0),
                _alive: Counted::new(),
                #[cfg(feature = "diagnostics")]
                notes: Mutex::default(),
                #[cfg(not(feature = "diagnostics"))]
                dred_markers: Mutex::default(),
                #[cfg(not(feature = "diagnostics"))]
                live_bc: OnceLock::new(),
                #[cfg(not(feature = "diagnostics"))]
                bc_gen: AtomicU32::new(1),
                #[cfg(not(feature = "diagnostics"))]
                prelude_moves: Mutex::default(),
                #[cfg(feature = "diagnostics")]
                stamps: OnceLock::new(),
                prof_stamps: OnceLock::new(),
                prof_events: Mutex::default(),
                #[cfg(test)]
                reset_count: AtomicU32::new(0),
            })
        }
    }

    pub(crate) fn timestamp_frequency(&self) -> u64 {
        static FREQ: OnceLock<u64> = OnceLock::new();
        *FREQ.get_or_init(|| {
            // SAFETY: live direct command queue query.
            unsafe { self.queue.GetTimestampFrequency() }
                .unwrap_or(100_000_000)
                .max(1)
        })
    }

    pub(crate) fn copy_queue(&self) -> Option<&ID3D12CommandQueue> {
        self.copy_queue.as_ref()
    }

    pub(crate) fn submit_copy_list(
        &self,
        list: &ID3D12CommandList,
        fence: &ID3D12Fence,
        value: u64,
    ) -> windows::core::Result<()> {
        let Some(cq) = self.copy_queue.as_ref() else {
            return Err(windows::core::Error::from_hresult(
                windows::Win32::Foundation::E_FAIL,
            ));
        };
        let _guard = self
            .copy_submit_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // SAFETY: `list` is a closed COPY command list and `fence` is live;
        // `copy_submit_lock` only guards queue submission + fence signal.
        unsafe {
            cq.ExecuteCommandLists(&[Some(list.clone())]);
            cq.Signal(fence, value)?;
        }
        Ok(())
    }

    pub(crate) fn intel_ext(&self) -> Option<&crate::igdext::IntelExtContext> {
        self.intel_ext.as_ref()
    }

    pub(crate) fn is_intel(&self) -> bool {
        self.vendor_id == 0x8086
    }

    pub(crate) fn is_arc_a580(&self) -> bool {
        self.is_intel() && self.device_id == 0x56a2
    }

    pub(crate) fn is_amd(&self) -> bool {
        self.vendor_id == 0x1002
    }

    pub(crate) fn is_warp(&self) -> bool {
        self.warp
    }

    fn log_pre_watchdog_dump(
        &self,
        where_tag: &str,
        target: u64,
        completed: u64,
        run_idx: Option<usize>,
        runs: &[&HostList],
    ) {
        let per_list: Vec<String> = runs
            .iter()
            .enumerate()
            .map(|(idx, r)| {
                let p = r.pipelines.lock().unwrap_or_else(|e| e.into_inner());
                format!("#{idx}({}): {:?}", p.len(), *p)
            })
            .collect();
        self.log_messages();
        tracing::warn!(
            where_tag,
            target,
            completed,
            ?run_idx,
            lists = runs.len(),
            "GPU submission still running after 18 s (pre-watchdog dump): lists {:?}{}{}{}",
            per_list,
            self.removal_data(runs),
            last_notes(runs),
            last_ops(runs)
        );
    }

    fn dump_late_line_pre_watchdog(&self, where_tag: &str, target: u64, completed: u64) {
        let guard = line();
        let runs = collect_late_runs(&guard, completed, target);
        self.log_pre_watchdog_dump(where_tag, target, completed, None, &runs);
    }

    /// Waits for `self.event` (signalled at `target`). If the GPU does not
    /// finish within 18 seconds — well before a title's ~29.4 s hang watchdog and
    /// 30 s Windows TDR — logs the exact in-flight command list pipelines,
    /// fence progress, and DRED/removal data, then polls every 250 ms until
    /// completion or device removal.
    fn wait_submission_or_dump<'a>(
        &self,
        target: u64,
        where_tag: &str,
        run_idx: Option<usize>,
        runs_fn: impl FnOnce() -> Vec<&'a HostList>,
    ) -> windows::core::Result<()> {
        self.wait_for_fence(&self.fence, self.event, target, |completed| {
            let runs = runs_fn();
            self.log_pre_watchdog_dump(where_tag, target, completed, run_idx, &runs);
        })
    }

    fn wait_for_fence(
        &self,
        fence: &ID3D12Fence,
        event: HANDLE,
        target: u64,
        on_timeout: impl FnOnce(u64),
    ) -> windows::core::Result<()> {
        const PRE_WATCHDOG_WAIT_MS: u32 = 18_000;
        let mut report = Some(on_timeout);
        // SAFETY: the caller owns event usage; the device and fence are live.
        unsafe {
            self.device.GetDeviceRemovedReason()?;
            let initial = fence.GetCompletedValue();
            if initial == u64::MAX {
                return Err(windows::core::Error::from_hresult(DXGI_ERROR_DEVICE_REMOVED));
            }
            if initial >= target {
                return Ok(());
            }
            fence.SetEventOnCompletion(target, event)?;
            loop {
                let timeout = if report.is_some() { PRE_WATCHDOG_WAIT_MS } else { 250 };
                let status = WaitForSingleObject(event, timeout);
                let Some(completed) = fence_wait_outcome(status, target, || {
                    self.device.GetDeviceRemovedReason()?;
                    Ok(fence.GetCompletedValue())
                })? else {
                    return Ok(());
                };
                if let Some(report) = report.take() {
                    report(completed);
                }
            }
        }
    }

    pub(crate) fn staging_fence_complete(&self, fence: u64) -> bool {
        if fence == 0 {
            return true;
        }
        // SAFETY: a live submission fence.
        let completed = unsafe { self.fence.GetCompletedValue() };
        completed != u64::MAX && completed >= fence
    }

    /// Called during deferred preparation under the submission lock, for a fence already signalled.
    pub(crate) fn wait_staging_fence(&self, fence: u64) -> bool {
        if self.staging_fence_complete(fence) {
            return true;
        }
        self.wait_submission_or_dump(fence, "texture staging", None, Vec::new)
            .unwrap_or_else(|e| fail(format_args!("could not wait for texture staging fence {fence} ({e})")));
        true
    }

    pub(crate) fn driver_fingerprint(&self) -> String {
        if let Some(ext) = &self.intel_ext {
            ext.driver_fingerprint(self.vendor_id, self.device_id)
        } else {
            format!("{:04x}_{:04x}", self.vendor_id, self.device_id)
        }
    }

    /// The card's clock ([`CARD_CLOCK_US`]), made at the first send.
    fn card_clock(&self) -> Option<&'static CardClock> {
        static CLOCK: OnceLock<Option<CardClock>> = OnceLock::new();
        static WATCH: std::sync::Once = std::sync::Once::new();
        let clock = CLOCK
            .get_or_init(|| {
                // SAFETY: a plain fence on our device.
                let fence = unsafe { self.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
                Some(CardClock {
                    fence,
                    state: Mutex::new((0, None)),
                    sent: std::sync::Condvar::new(),
                })
            })
            .as_ref()?;
        WATCH.call_once(|| {
            if let Err(e) = std::thread::Builder::new().name("victory-card-clock".into()).spawn(move || card_clock_watch(clock)) {
                tracing::warn!(error = %e, "no thread for the card's clock: the frame line's idle times stay 0");
            }
        });
        Some(clock)
    }

    /// Lists of ours just went to the queue: the clock's signal goes
    /// behind them, and an idle stretch of the card, if one was under way,
    /// ends here ([`CARD_CLOCK_US`]).
    fn card_sent(&self) {
        let Some(clock) = self.card_clock() else {
            return;
        };
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        state.0 += 1;
        // SAFETY: our queue and the clock's fence.
        let _ = unsafe { self.queue.Signal(&clock.fence, state.0) };
        if let Some((since, worked_then)) = state.1.take() {
            let idle_us = since.elapsed().as_micros() as u64;
            CARD_CLOCK_US[0].fetch_add(idle_us, Ordering::Relaxed);
            crate::profiler::add(crate::profiler::Metric::CardIdleUs, idle_us);
            CARD_CLOCK_US[1].fetch_add(worked().saturating_sub(worked_then), Ordering::Relaxed);
        }
        drop(state);
        clock.sent.notify_one();
    }

    /// Whether the host has what copies in the card's memory need (three
    /// lists and the compare); made at the first ask. A copy goes to the
    /// card's memory only if it has.
    pub(crate) fn card_ready(&self) -> bool {
        static READY: OnceLock<bool> = OnceLock::new();
        *READY.get_or_init(|| match self.make_card_work() {
            Ok(work) => {
                *CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()) = Some(work);
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "no host copies in the card's memory: the compare could not be made");
                false
            }
        })
    }

    fn make_card_work(&self) -> windows::core::Result<CardWork> {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        let mut code: Option<ID3DBlob> = None;
        // SAFETY: the source and names live through the call; the out
        // pointer is ours.
        unsafe {
            D3DCompile(
                CARD_COMPARE.as_ptr().cast(),
                CARD_COMPARE.len(),
                windows::core::s!("card compare"),
                None,
                None,
                windows::core::s!("main"),
                windows::core::s!("cs_5_1"),
                0,
                0,
                &mut code,
                None,
            )?;
        }
        let code = code.ok_or_else(windows::core::Error::empty)?;
        let list = || self.make_prelude().ok_or_else(windows::core::Error::empty);
        // A megabyte of results: 262,144 pieces, 16 GB of declared ranges
        // in one submission.
        const RESULTS: u64 = 1 << 20;
        let (differs, data) = self.shared_buffer(RESULTS).ok_or_else(windows::core::Error::empty)?;
        name(&differs, || "card compare results".into());
        // SAFETY: the blob's own bytes; the root signature is inside the
        // shader.
        unsafe {
            let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
            let root: ID3D12RootSignature = self.device.CreateRootSignature(0, bytes)?;
            let pso: ID3D12PipelineState = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                },
                ..Default::default()
            })?;
            Ok(CardWork {
                sync: vec![list()?],
                check: vec![list()?],
                fetch: list()?,
                root,
                pso,
                differs: (differs, data as usize, RESULTS),
                fetched: None,
                taken: 0,
                out: 0,
            })
        }
    }

    /// Before a submission's lists run, for copies in the card's memory
    /// ([`crate::shadow::cards`]): what changed on their CPU side since
    /// the last submission goes to their card side (a list of ours, run
    /// now; the submission's lists follow it on the queue), and the ranges
    /// this submission's shaders may write get a compare to run after its
    /// lists. `None` if there is nothing to do.
    ///
    /// `flown`: the submission is sent ahead with [`relay`]. Its compare
    /// then stores the hashes it makes (see [`flagged_pieces`] and
    /// `relay`).
    fn card_before(
        &self,
        declared_all: &[Declared],
        flown: bool,
        coalesce_sync: bool,
    ) -> (Option<CardPlan>, Option<std::sync::MutexGuard<'static, u64>>) {
        use std::sync::Arc;
        if !crate::shadow::cards() {
            return (None, None);
        }
        // Filter the submission's declared GPU writes to carded buffers without re-locking lists.
        let declared: Vec<(&Arc<crate::shadow::Shadow>, &[(usize, usize)])> = declared_all
            .iter()
            .filter_map(|(shadow, ranges)| shadow.carded().then_some((shadow, ranges.as_slice())))
            .collect();
        // With the relay: the order of the queue is held from here until
        // what is taken is on the queue, and the taking is numbered.
        let mut order = relay().then(|| QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        let sent_as = match order.as_mut() {
            Some(order) => {
                **order += 1;
                **order
            }
            None => 0,
        };
        let mut dirty = crate::shadow::card_dirty(sent_as);
        if declared.is_empty() && dirty.is_empty() {
            return (None, None);
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return (None, None);
        };
        // A copy whose shader writes are declared for the first time gets
        // its bytes from before, whole.
        let mut whole: Vec<Arc<crate::shadow::Shadow>> = Vec::new();
        for &(shadow, _) in &declared {
            if shadow.card_make_before(|size| {
                let before = self.uav_buffer(crate::shadow::card_hash_bytes(size))?;
                name(&before, || "title buffer on the card, hashes of its pieces".into());
                Some(before)
            }) {
                whole.push(shadow.clone());
                if !dirty.iter().any(|(s, _)| Arc::ptr_eq(s, shadow)) {
                    dirty.push((shadow.clone(), Vec::new()));
                }
            }
        }
        let own = if send::own() && !dirty.is_empty() {
            send::take(self, &dirty, sent_as)
        } else {
            None
        };
        // Cache each dirty shadow's card sides once per submission (avoids 3x lock + COM clone).
        let dirty_sides: Vec<Option<(&ID3D12Resource, Option<ID3D12Resource>, u64)>> = dirty
            .iter()
            .map(|(shadow, _)| shadow.card_sides())
            .collect();
        let mut used: Vec<(bool, Prelude)> = Vec::new();
        let mut sync_cmd: Option<ID3D12CommandList> = None;
        if !dirty.is_empty() {
            let Some(sync) = work.sync.pop().or_else(|| self.make_prelude()) else {
                fail(format_args!("no host list to bring host copies in the card's memory up to date"));
            };
            let (allocator, list) = &sync;
            // SAFETY: the list's last run finished (it ran ahead of a
            // submission that was waited for, and came back after that);
            // live buffers, and the ranges lie in them.
            let recorded = unsafe {
                (|| -> windows::core::Result<ID3D12CommandList> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    if let Some(own) = &own {
                        own.record(self, list, &dirty);
                    }
                    let mut pre_hash = Vec::with_capacity(dirty.len());
                    for ((shadow, ranges), sides) in dirty.iter().zip(&dirty_sides) {
                        let Some((staging, before, _)) = sides else {
                            continue;
                        };
                        let bytes: u64 = ranges.iter().map(|&(a, b)| (b - a) as u64).sum();
                        crate::shadow::CARD_STATS[0].fetch_add(bytes, Ordering::Relaxed);
                        crate::shadow::CARD_STATS[1].fetch_add(ranges.len() as u64, Ordering::Relaxed);
                        if own.is_none() {
                            for &(a, b) in ranges {
                                list.CopyBufferRegion(&shadow.buffer, a as u64, *staging, a as u64, (b - a) as u64);
                            }
                            if !ranges.is_empty() {
                                pre_hash.push(transition(
                                    &shadow.buffer,
                                    D3D12_RESOURCE_STATE_COPY_DEST,
                                    if before.is_some() {
                                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                                    } else {
                                        D3D12_RESOURCE_STATE_COMMON
                                    },
                                ));
                            }
                        }
                    }
                    if !pre_hash.is_empty() {
                        list.ResourceBarrier(&pre_hash);
                    }
                    let mut hashed_buffers: Vec<&ID3D12Resource> = Vec::with_capacity(dirty.len());
                    let mut bound_hash = false;
                    for ((shadow, ranges), sides) in dirty.iter().zip(&dirty_sides) {
                        let Some((_, Some(before), size)) = sides else {
                            continue;
                        };
                        let is_whole = whole.iter().any(|s| Arc::ptr_eq(s, shadow));
                        if ranges.is_empty() && !is_whole {
                            continue;
                        }
                        if !bound_hash {
                            list.SetComputeRootSignature(&work.root);
                            list.SetPipelineState(&work.pso);
                            list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                            bound_hash = true;
                        }
                        list.SetComputeRootShaderResourceView(1, shadow.buffer.GetGPUVirtualAddress());
                        list.SetComputeRootUnorderedAccessView(2, before.GetGPUVirtualAddress());
                        let joins = rehash_runs() || own.is_some();
                        let runs: Vec<crate::shadow::CardSpan> = if is_whole {
                            vec![shadow.card_run(0, usize::MAX)]
                        } else {
                            ranges.iter().map(|&(a, b)| shadow.card_run(a, b)).collect()
                        };
                        let runs = if joins { crate::shadow::joined_piece_runs(runs) } else { runs };
                        CARD_PASSES[0].fetch_add(runs.len() as u64, Ordering::Relaxed);
                        CARD_PASSES[1].fetch_add(runs.iter().map(|r| u64::from(r.pieces)).sum::<u64>(), Ordering::Relaxed);
                        for run in runs {
                            dispatch_card_compare(list, run.first, run.skew, *size as u32, run.pieces, 0, 0);
                        }
                        hashed_buffers.push(&shadow.buffer);
                    }
                    // When `sync` is coalesced into the submission's `ExecuteCommandLists`,
                    // leave all hashed buffers in `COMMON` so `own.list` and subsequent
                    // list preludes see the exact same initial buffer state (`COMMON`).
                    if coalesce_sync && !hashed_buffers.is_empty() {
                        let to_common: Vec<D3D12_RESOURCE_BARRIER> = hashed_buffers
                            .into_iter()
                            .map(|b| {
                                transition(
                                    b,
                                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                    D3D12_RESOURCE_STATE_COMMON,
                                )
                            })
                            .collect();
                        list.ResourceBarrier(&to_common);
                    }
                    list.Close()?;
                    list.cast()
                })()
            };
            match recorded {
                Ok(cmd) => {
                    if coalesce_sync {
                        sync_cmd = Some(cmd);
                    } else {
                        // SAFETY: closed `sync` command list in standalone anti-TDR/timing mode.
                        unsafe { self.queue.ExecuteCommandLists(&[Some(cmd)]) };
                    }
                }
                Err(e) => {
                    fail(format_args!("host copies in the card's memory could not be brought up to date ({e})"));
                }
            }
            used.push((false, sync));
        }
        let order_after = order.as_deref().copied().unwrap_or(0);
        let kept_order = if sync_cmd.is_some() {
            order
        } else {
            drop(order);
            None
        };
        let mut plan = CardPlan {
            ranges: Vec::new(),
            sync: sync_cmd,
            check: None,
            _synced: Vec::with_capacity(dirty.len()),
            sends: own.map(send::Own::memory).unwrap_or_default(),
            lists: used,
            order_after,
        };
        // Reuse cached `before` handles from `dirty_sides` or resolve once per declared shadow.
        let declared_sides: Vec<Option<(ID3D12Resource, u64)>> = declared
            .iter()
            .map(|&(shadow, _)| {
                if let Some(pos) = dirty.iter().position(|(s, _)| Arc::ptr_eq(s, shadow)) {
                    dirty_sides[pos]
                        .as_ref()
                        .and_then(|(_, before, size)| before.clone().map(|b| (b, *size)))
                } else {
                    shadow
                        .card_sides()
                        .and_then(|(_, before, size)| before.map(|b| (b, size)))
                }
            })
            .collect();
        plan._synced = dirty.into_iter().map(|(shadow, _)| shadow).collect();
        // Each byte once, as the copy-back joins the declared ranges. The
        // results go behind those of plans still in the air.
        let mut at = work.taken;
        let mut range_sides: Vec<usize> = Vec::new();
        for (decl_idx, &(shadow, ranges)) in declared.iter().enumerate() {
            let mut sorted = ranges.to_vec();
            if sorted.len() > 1 {
                sorted.sort_unstable();
            }
            let mut spans: Vec<(usize, usize)> = Vec::with_capacity(sorted.len());
            for (from, to) in sorted {
                match spans.last_mut() {
                    Some(last) if from <= last.1 => last.1 = last.1.max(to),
                    _ => spans.push((from, to)),
                }
            }
            let twin = declared_sides[decl_idx].is_some();
            for (from, to) in spans {
                let Some(span) = shadow.card_span(from, to) else {
                    continue;
                };
                let compared = twin && u64::from(at + span.pieces) * 4 <= work.differs.2;
                plan.ranges.push(CardRange {
                    shadow: shadow.clone(),
                    declared: (from, to),
                    span,
                    at,
                    compared,
                });
                if compared {
                    range_sides.push(decl_idx);
                    at += span.pieces;
                }
            }
        }
        work.taken = at;
        if !range_sides.is_empty() {
            let Some(check) = work.check.pop().or_else(|| self.make_prelude()) else {
                fail(format_args!("no host list for the compare of host copies in the card's memory"));
            };
            let (allocator, list) = &check;
            // SAFETY: the list's last run finished (its submission was
            // waited for, and it came back after that); live buffers; the
            // compare's own root signature.
            let recorded = unsafe {
                (|| -> windows::core::Result<ID3D12CommandList> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    // What the submission's shaders wrote, first.
                    list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                pResource: std::mem::ManuallyDrop::new(None),
                            }),
                        },
                    }]);
                    list.SetComputeRootSignature(&work.root);
                    list.SetPipelineState(&work.pso);
                    list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                    for (r, &decl_idx) in plan.ranges.iter().filter(|r| r.compared).zip(&range_sides) {
                        let Some((ref before, size)) = declared_sides[decl_idx] else {
                            continue;
                        };
                        list.SetComputeRootShaderResourceView(1, r.shadow.buffer.GetGPUVirtualAddress());
                        list.SetComputeRootUnorderedAccessView(2, before.GetGPUVirtualAddress());
                        dispatch_card_compare(
                            list,
                            r.span.first,
                            r.span.skew,
                            size as u32,
                            r.span.pieces,
                            r.at * 4,
                            if flown { 2 } else { 1 },
                        );
                        CARD_PASSES[2].fetch_add(1, Ordering::Relaxed);
                    }
                    list.Close()?;
                    list.cast()
                })()
            };
            match recorded {
                Ok(list) => plan.check = Some(list),
                Err(e) => fail(format_args!("the compare of host copies in the card's memory could not be recorded ({e})")),
            }
            plan.lists.push((true, check));
        }
        work.out += 1;
        (Some(plan), kept_order)
    }

    /// With [`relay`]: whether the compare's result area is half taken by
    /// plans in the air. It starts from the beginning only when no plan is
    /// out, so the caller lets the flights land first.
    fn card_results_low(&self) -> bool {
        CARD_WORK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|work| u64::from(work.taken) * 8 > work.differs.2)
    }

    /// The plan's submission has run and its results were read
    /// ([`Host::card_back`]): its lists are free for the next plan. Called
    /// when nothing of ours is on the card, so the compare's results start
    /// from the beginning again.
    fn card_done(&self, plan: CardPlan) {
        if !plan.sends.is_empty() {
            send::give_back(plan.sends);
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        for (check, list) in plan.lists {
            if check { work.check.push(list) } else { work.sync.push(list) }
        }
        work.out = work.out.saturating_sub(1);
        // With the relay other plans may be on the card, their results
        // not read yet: the area starts again only when none is out.
        if !relay() || work.out == 0 {
            work.taken = 0;
        }
    }

    /// The relay's own list, fence, event for [`Host::relay_card_back`].
    /// Creates a `D3D12_COMMAND_LIST_TYPE_COPY` list when `want_copy_queue` is
    /// true and `self.copy_queue` is available; otherwise uses a DIRECT list.
    fn make_relay_fetch(&self, want_copy_queue: bool) -> Option<RelayFetch> {
        let (list, copy_queue) = if want_copy_queue && self.copy_queue.is_some() {
            // SAFETY: plain object creation.
            let copy_list: windows::core::Result<Prelude> = unsafe {
                (|| {
                    let allocator: ID3D12CommandAllocator =
                        self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
                    let list: ID3D12GraphicsCommandList =
                        self.device
                            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
                    list.Close()?;
                    Ok((allocator, list))
                })()
            };
            match copy_list {
                Ok(prelude) => (prelude, true),
                Err(_) => (self.make_prelude()?, false),
            }
        } else {
            (self.make_prelude()?, false)
        };
        // SAFETY: plain objects of our own.
        unsafe {
            let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let event = CreateEventW(None, false, false, None).ok()?;
            Some(RelayFetch {
                list,
                copy_queue,
                fence,
                event,
                sent: 0,
            })
        }
    }

    /// [`relay`], on the thread that lands flights: for the plans of the
    /// flights being landed (the card has run them), the pieces their
    /// compares flagged are fetched, once each, with a list and a wait of
    /// this thread's own, and what shaders wrote in them goes into title
    /// memory (`Shadow::card_merge_relay`). As [`Host::card_back`], but:
    /// no submission lock; a piece flagged under one range of a plan is
    /// fetched under all ([`flagged_pieces`]); the fetch runs behind
    /// whatever was sent meanwhile, so it may bring a later flight's
    /// bytes, which that flight's landing then finds merged already; and
    /// nothing is sent back up.
    fn relay_card_back(&self, plans: &[&CardPlan], fetches: &mut RelayFetches) {
        let differs = {
            let work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
            work.as_ref().map(|work| (work.differs.1, (work.differs.2 / 4) as usize))
        };
        let mut pieces: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        if let Some((differs, dwords)) = differs {
            // SAFETY: the mapping of the results. The compares of these
            // plans have run, and their dwords are given to no other plan
            // before these are done with (`card_done`).
            let differs = unsafe { std::slice::from_raw_parts(differs as *const u32, dwords) };
            let mut seen = crate::turbo::FastSet::default();
            for plan in plans {
                let flags: Vec<(usize, u32, bool)> = plan
                    .ranges
                    .iter()
                    .flat_map(|r| {
                        (0..r.span.pieces).map(move |p| {
                            let flagged = !r.compared || differs.get((r.at + p) as usize).is_none_or(|&d| d != 0);
                            (std::sync::Arc::as_ptr(&r.shadow) as usize, r.span.first + p, flagged)
                        })
                    })
                    .collect();
                let fetched = flagged_pieces(&flags);
                for r in &plan.ranges {
                    let copy = std::sync::Arc::as_ptr(&r.shadow) as usize;
                    for p in 0..r.span.pieces {
                        if !fetched.contains(&(copy, r.span.first + p)) {
                            continue;
                        }
                        let (lo, hi) = r.shadow.card_piece(&r.span, p);
                        if lo < hi && seen.insert((copy, lo, hi)) {
                            pieces.push((r.shadow.clone(), lo, hi, total));
                            total += (hi - lo) as u64;
                        }
                    }
                    crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
                }
            }
        }
        let use_copy_queue = self.copy_queue.is_some()
            && relay_copy_queue_active_at(relay_copy_queue_mode(), now_ms());
        let completed_order = plans.iter().map(|p| p.order_after).max().unwrap_or(0);
        if pieces.is_empty() {
            // Nothing to fetch: every send up to these flights is done.
            let after = if use_copy_queue {
                completed_order
            } else {
                *QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner())
            };
            crate::shadow::relay_fetched(after);
            return;
        }
        let slot = if use_copy_queue {
            &mut fetches.copy
        } else {
            &mut fetches.direct
        };
        if slot.is_none() {
            *slot = self.make_relay_fetch(use_copy_queue);
        }
        let Some(f) = slot.as_mut() else {
            fail(format_args!("no list, fence or event to fetch what shaders wrote to the card's memory (VICTORY_RELAY=1)"));
        };
        if fetches.buffer.as_ref().is_none_or(|b| b.2 < total) {
            let size = total.next_multiple_of(16 << 20);
            fetches.buffer = self.shared_buffer(size).map(|(buffer, data)| (buffer, data as usize, size));
        }
        let Some((buffer, data, _)) = fetches.buffer.clone() else {
            fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes, VICTORY_RELAY=1)"));
        };
        f.sent += 1;
        let ((allocator, list), is_copy_queue, fence, event, sent) =
            (f.list.clone(), f.copy_queue, f.fence.clone(), f.event, f.sent);
        let waiting = std::time::Instant::now();
        // SAFETY: the list's last run was waited for by this thread; live
        // buffers (the copies are held by the plans); the fence and the
        // event are this thread's.
        let ran = unsafe {
            (|| -> windows::core::Result<u64> {
                allocator.Reset()?;
                list.Reset(&allocator, None)?;
                for (shadow, lo, hi, at) in &pieces {
                    list.CopyBufferRegion(&buffer, *at, &shadow.buffer, *lo as u64, (*hi - *lo) as u64);
                }
                list.Close()?;
                let list_cmd: ID3D12CommandList = list.cast()?;
                if is_copy_queue && self.copy_queue.is_some() {
                    // The flights being landed have already completed on
                    // `self.queue`, so all sends `<= completed_order` are
                    // visible in VRAM; any later send has `s.2 > completed_order`
                    // and is skipped by `card_merge_relay`.
                    self.submit_copy_list(&list_cmd, &fence, sent)?;
                    self.wait_for_fence(&fence, event, sent, |_| {})?;
                    Ok(completed_order)
                } else {
                    // In the order of the queue: the sends of title bytes so
                    // far are ahead of this fetch, every later one behind it.
                    let order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                    self.queue.ExecuteCommandLists(&[Some(list_cmd)]);
                    let after = *order;
                    drop(order);
                    self.card_sent();
                    self.queue.Signal(&fence, sent)?;
                    self.wait_for_fence(&fence, event, sent, |_| {})?;
                    Ok(after)
                }
            })()
        };
        let after = match ran {
            Ok(after) => after,
            Err(e) => fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e}, VICTORY_RELAY=1)")),
        };
        let us = waiting.elapsed().as_micros() as u64;
        if is_copy_queue && self.copy_queue.is_some() {
            RELAY_COPY_STATS[0].fetch_add(1, Ordering::Relaxed);
            RELAY_COPY_STATS[1].fetch_add(us, Ordering::Relaxed);
            RELAY_COPY_STATS[2].fetch_add(total, Ordering::Relaxed);
        } else {
            RELAY_COPY_STATS[3].fetch_add(1, Ordering::Relaxed);
            RELAY_COPY_STATS[4].fetch_add(us, Ordering::Relaxed);
            RELAY_COPY_STATS[5].fetch_add(total, Ordering::Relaxed);
        }
        {
            use crate::shadow::CARD_STATS;
            CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
            CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
            CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
            CARD_STATS[6].fetch_add(us, Ordering::Relaxed);
        }
        let mut title = Vec::new();
        let mut written = 0;
        for (shadow, lo, hi, at) in &pieces {
            // SAFETY: the mapping of the fetched bytes, `total` of them;
            // the copy into it has run.
            let gpu = unsafe { std::slice::from_raw_parts((data + *at as usize) as *const u8, hi - lo) };
            let merged = shadow.card_merge_relay(*lo, gpu, after, &mut title);
            written += merged;
            crate::wc::back(shadow.span().0 as usize + *lo, merged as u64);
        }
        add_copy_back_bytes(written as u64);
        // Sends up to `after` are of no use to any later merge.
        crate::shadow::relay_fetched(after);
    }

    /// [`relay`], on the thread that lands flights: `items` are the first
    /// things of the line, flights the card has run and what follows them.
    /// What their shaders wrote goes into title memory (copies in the
    /// card's memory first, then the others, each byte once whichever
    /// flights declared it); then every flight's ranges are done with;
    /// then, in the line's order, each flight's read-backs, its
    /// bottom-of-pipe writes and the fence signals behind it. Title memory
    /// is complete before the title is told anything.
    fn relay_land(&self, items: Vec<Late>, fetch: &mut RelayFetches) {
        let landing = std::time::Instant::now();
        {
            let flights: Vec<&Flight> = items
                .iter()
                .filter_map(|l| match l {
                    Late::Run(flight) => Some(flight.as_ref()),
                    _ => None,
                })
                .collect();
            if !flights.is_empty() {
                // SAFETY: a plain query.
                if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    let runs: Vec<&HostList> = flights.iter().flat_map(|f| f.order.iter().map(|&i| f.lists[i].host())).collect();
                    fail(format_args!(
                        "host GPU device removed after {} submissions sent ahead (VICTORY_RELAY=1) of {} lists{}{}",
                        flights.len(),
                        runs.len(),
                        self.removal_data(&runs),
                        last_notes(&runs)
                    ));
                }
                let plans: Vec<&CardPlan> = flights.iter().filter_map(|f| f.card.as_ref()).collect();
                self.relay_card_back(&plans, fetch);
                let mut back: Vec<Declared> = Vec::new();
                for flight in &flights {
                    for (shadow, ranges) in &flight.back {
                        match back.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
                            Some((_, all)) => {
                                for range in ranges {
                                    if !all.contains(range) {
                                        all.push(*range);
                                    }
                                }
                            }
                            None => back.push((shadow.clone(), ranges.clone())),
                        }
                    }
                }
                relay_hand_back(&back);
                // Only now, and flight by flight: a range another flight
                // in the air declared too stays closed to refreshes.
                for flight in &flights {
                    for (shadow, ranges) in &flight.back {
                        shadow.copy_back_done(ranges);
                    }
                }
                COPY_BACK[0].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
                RELAY_STATS[0].fetch_add(1, Ordering::Relaxed);
                RELAY_STATS[1].fetch_add(flights.len() as u64, Ordering::Relaxed);
            }
        }
        // In the order given: what tells the title the card is done.
        let mut last = 0;
        let mut landed = Vec::new();
        for item in items {
            match item {
                Late::Run(mut flight) => {
                    last = flight.number;
                    for &i in &flight.order {
                        read_backs(flight.lists[i].host());
                    }
                    // Immediately release dynamic descriptor slots and clear
                    // `HostHeap::kept` COM refs now that GPU execution landed,
                    // avoiding pushing ~10k landed refs behind `STARTED+QUEUED`.
                    with_landed_retire(|| {
                        for list in &mut flight.lists {
                            list.release_tables();
                        }
                    });
                    if let Some(card) = flight.card {
                        self.card_done(card);
                    }
                    // Release `card_steps` held refs BEFORE recycling `flight.lists`
                    // so fill buffers return to `UPLOAD_POOL` with refcount == 1.
                    if let Some(own) = flight.own.take() {
                        own.landed();
                    }
                    landed.push((flight.lists, flight.order));
                }
                Late::Write(at, what, bytes) => what.write(at as *mut u8, bytes),
                Late::Signal(fence, value) => crate::fence::set(fence as crate::object::This, value),
            }
        }
        if last > 0 {
            FINISHED.store(last, Ordering::Release);
            finish_textures(last);
            bury(last);
        }
        self.log_messages();
        RELAY_STATS[4].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
        {
            let mut line = line();
            let Line {
                line: items,
                written,
                lists,
                settling,
                poke,
                landed: kept,
                in_hand,
                landing,
                landing_mirrors,
                ..
            } = &mut *line;
            kept.extend(landed);
            in_hand.clear();
            landing.clear();
            landing_mirrors.clear();
            // What is still in the air, from the flights that are.
            written.clear();
            *lists = 0;
            let mut ranges = Vec::new();
            for item in items.iter() {
                if let Late::Run(flight) = item {
                    *lists += flight.order.len().max(1);
                    ranges.extend(flight.back.iter().flat_map(|(_, r)| r.iter().copied()));
                    ranges.extend(flight.texture_back_ranges.iter().copied());
                }
            }
            join_ranges(written, ranges);
            *settling = false;
            // The landed lists are reset, and what queues hold looked at,
            // by the helper thread (they take locks a waiter may hold).
            *poke = true;
        }
        LINE_MOVED.notify_all();
        LINE_LANDED.notify_all();
    }

    /// After a submission ran, for copies in the card's memory: the pieces
    /// of the declared ranges that the compare found differing (all of a
    /// range it did not compare) are fetched, with one more wait for the
    /// card, and what shaders wrote in them goes into title memory.
    /// `submitted` is the last value signalled on the fence. `seen` holds
    /// the pieces fetched already since the card was last waited for
    /// (several submissions settled together name the same ones).
    fn card_back(
        &self,
        plan: &CardPlan,
        submitted: &mut u64,
        seen: &mut crate::turbo::FastSet<(usize, usize, usize)>,
        mut timing: Option<&mut LateSettleTiming>,
    ) {
        if plan.ranges.is_empty() {
            return;
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        // SAFETY: the mapping of the results, which the compare (it has
        // run) wrote.
        let differs = unsafe { std::slice::from_raw_parts(work.differs.1 as *const u32, (work.differs.2 / 4) as usize) };
        // The pieces to fetch: the range, the offsets in its copy, and
        // where the bytes come down.
        let mut pieces: Vec<(usize, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        for (i, r) in plan.ranges.iter().enumerate() {
            let overlap = timing.as_deref_mut().filter(|timing| {
                timing.accesses.iter().any(|&(at, end)| at < r.declared.1 && r.declared.0 < end && at < end)
            });
            if let Some(timing) = overlap {
                let (base, _) = r.shadow.span();
                let base = base as usize;
                for p in 0..r.span.pieces {
                    let (lo, hi) = r.shadow.card_piece(&r.span, p);
                    if lo < hi && timing.accesses.iter().any(|&(at, end)| at < end && at < base + hi && base + lo < end) {
                        if r.compared {
                            timing.compared_pieces += 1;
                            timing.changed_pieces += u64::from(differs[(r.at + p) as usize] != 0);
                        } else {
                            timing.unchecked_pieces += 1;
                        }
                    }
                }
            }
            for p in 0..r.span.pieces {
                if r.compared && differs[(r.at + p) as usize] == 0 {
                    continue;
                }
                let (lo, hi) = r.shadow.card_piece(&r.span, p);
                if lo < hi && seen.insert((std::sync::Arc::as_ptr(&r.shadow) as usize, lo, hi)) {
                    pieces.push((i, lo, hi, total));
                    total += (hi - lo) as u64;
                }
            }
            crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
        }
        let mut written = vec![0usize; plan.ranges.len()];
        if !pieces.is_empty() {
            if work.fetched.as_ref().is_none_or(|f| f.2 < total) {
                let size = total.next_multiple_of(16 << 20);
                work.fetched = self.shared_buffer(size).map(|(buffer, data)| (buffer, data as usize, size));
            }
            let Some((fetched, data, _)) = &work.fetched else {
                fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes)"));
            };
            let waiting = std::time::Instant::now();
            let (allocator, list) = &work.fetch;
            // SAFETY: the list's last run was waited for; live buffers; the
            // fence and event are ours, under the submission lock.
            let ran = unsafe {
                (|| -> windows::core::Result<()> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    for &(i, lo, hi, at) in &pieces {
                        list.CopyBufferRegion(fetched, at, &plan.ranges[i].shadow.buffer, lo as u64, (hi - lo) as u64);
                    }
                    list.Close()?;
                    self.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                    self.card_sent();
                    *submitted += 1;
                    self.queue.Signal(&self.fence, *submitted)?;
                    let was_working = working(false);
                    self.wait_submission_or_dump(*submitted, "card readback", None, Vec::new)?;
                    stood(waiting);
                    working(was_working);
                    Ok(())
                })()
            };
            if let Err(e) = ran {
                fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e})"));
            }
            {
                use crate::shadow::CARD_STATS;
                CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
                CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
                CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
                CARD_STATS[6].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            if wide_merge() && pieces.len() >= 8 {
                // The pieces are apart from one another (each its own bytes
                // of its copy and of title memory): several at a time.
                let fetched = *data;
                let counts: std::sync::Arc<Vec<std::sync::atomic::AtomicUsize>> =
                    std::sync::Arc::new((0..plan.ranges.len()).map(|_| std::sync::atomic::AtomicUsize::new(0)).collect());
                let each = pieces.len().div_ceil(8);
                let jobs: Vec<Box<dyn FnOnce() + Send>> = pieces
                    .chunks(each)
                    .map(|chunk| {
                        let chunk: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, usize, u64)> =
                            chunk.iter().map(|&(i, lo, hi, at)| (plan.ranges[i].shadow.clone(), i, lo, hi, at)).collect();
                        let counts = counts.clone();
                        Box::new(move || {
                            let mut title = Vec::new();
                            for (shadow, i, lo, hi, at) in chunk {
                                // SAFETY: the mapping of the fetched bytes;
                                // the copy into it has run, and the caller
                                // waits for this job.
                                let gpu = unsafe { std::slice::from_raw_parts((fetched + at as usize) as *const u8, hi - lo) };
                                counts[i].fetch_add(shadow.card_merge(lo, gpu, &mut title), Ordering::Relaxed);
                            }
                        }) as Box<dyn FnOnce() + Send>
                    })
                    .collect();
                crate::shadow::wide_run(jobs);
                for (written, count) in written.iter_mut().zip(counts.iter()) {
                    *written += count.load(Ordering::Relaxed);
                }
            } else {
                let mut title = Vec::new();
                for &(i, lo, hi, at) in &pieces {
                    // SAFETY: the mapping of the fetched bytes, `total` of
                    // them; the copy into it has run.
                    let gpu = unsafe { std::slice::from_raw_parts((*data + at as usize) as *const u8, hi - lo) };
                    written[i] += plan.ranges[i].shadow.card_merge(lo, gpu, &mut title);
                }
            }
        }
        for (r, written) in plan.ranges.iter().zip(written) {
            add_copy_back_bytes(written as u64);
            let (from, to) = r.declared;
            crate::wc::back(from, written as u64);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(from, to - from, written);
            let _ = (from, to);
        }
    }

    /// Settles any in-flight GPU work so pending `Late::Write` / `Late::Signal`
    /// effects become visible before `queue::behind` considers forcing an unmet
    /// wait at a present. Returns `true` if flights were settled.
    pub(crate) fn settle_in_flight_for_wait(&self) -> bool {
        if !flying() {
            return false;
        }
        let mut submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        let had = flying();
        if had {
            self.settle(&mut submitted, WHY_VALUE);
        }
        drop(submitted);
        if had {
            land();
        }
        had
    }

    /// Runs closed lists and waits for them, and with [`late`] for
    /// everything sent to the card before them, which is settled first.
    pub(crate) fn execute(&self, runs: &[&HostList]) {
        crate::queue::before_sync();
        let mut rest = runs;
        while let Some((split_at, _)) = place::placed_read_split(rest) {
            let _ = self.submit(&rest[..split_at], &[], false);
            rest = &rest[split_at..];
        }
        let _ = self.submit(rest, &[], false);
    }

    /// A queue's submission with [`late`]: the host lists `lists`, taken
    /// from the title's, go to the card in `order` and are not waited for.
    /// During world-entry shader warm bursts (`world_single_submit_active()`),
    /// drops to synchronous single-list submission so WDDM never exceeds the
    /// 2-second TDR (`0x887A0006`).
    pub(crate) fn execute_late(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>) {
        self.execute_parts(lists, order, &[]);
    }

    #[allow(clippy::type_complexity)]
    fn split_detached_submission(
        lists: Vec<crate::list::Detached>,
        order: Vec<usize>,
        parts: &[usize],
        split_at: usize,
    ) -> Result<
        (
            Vec<crate::list::Detached>,
            Vec<usize>,
            Vec<usize>,
            Vec<crate::list::Detached>,
            Vec<usize>,
            Vec<usize>,
        ),
        (Vec<crate::list::Detached>, Vec<usize>),
    > {
        // Reject splitting detached ownership if an index appears on both sides.
        let mut in_pre = vec![false; lists.len()];
        for &idx in &order[..split_at] {
            in_pre[idx] = true;
        }
        if order[split_at..].iter().any(|&idx| in_pre[idx]) {
            return Err((lists, order));
        }
        let mut slots: Vec<Option<crate::list::Detached>> = lists.into_iter().map(Some).collect();
        let mut pre_map = vec![usize::MAX; slots.len()];
        let mut suf_map = vec![usize::MAX; slots.len()];
        let mut pre_lists = Vec::with_capacity(split_at);
        let mut pre_order = Vec::with_capacity(split_at);
        for &idx in &order[..split_at] {
            if pre_map[idx] == usize::MAX {
                pre_map[idx] = pre_lists.len();
                pre_lists.push(slots[idx].take().expect("pre detached slot"));
            }
            pre_order.push(pre_map[idx]);
        }
        let mut suf_lists = Vec::with_capacity(order.len() - split_at);
        let mut suf_order = Vec::with_capacity(order.len() - split_at);
        for &idx in &order[split_at..] {
            if suf_map[idx] == usize::MAX {
                suf_map[idx] = suf_lists.len();
                suf_lists.push(slots[idx].take().expect("suf detached slot"));
            }
            suf_order.push(suf_map[idx]);
        }
        for leftover in slots.into_iter().flatten() {
            suf_lists.push(leftover);
        }
        let pre_parts: Vec<usize> = parts
            .iter()
            .copied()
            .filter(|&p| p > 0 && p < split_at)
            .collect();
        let suf_parts: Vec<usize> = parts
            .iter()
            .copied()
            .filter(|&p| p > split_at)
            .map(|p| p - split_at)
            .collect();
        Ok((pre_lists, pre_order, pre_parts, suf_lists, suf_order, suf_parts))
    }

    /// [`Host::execute_late`] for one or more coalesced submissions from
    /// `queue/behind.rs`, where `parts` marks the indices in `order` at which
    /// subsequent submissions begin (`VICTORY_JOIN_PARTS`).
    pub(crate) fn execute_parts(
        &self,
        lists: Vec<crate::list::Detached>,
        order: Vec<usize>,
        parts: &[usize],
    ) {
        if order.is_empty() {
            crate::reaper::recycle(lists, order);
            return;
        }
        let split = {
            let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
            place::placed_read_split(&runs)
        };
        if let Some((split_at, needs_settle)) = split {
            match Self::split_detached_submission(lists, order, parts, split_at) {
                Ok((pre_lists, pre_order, pre_parts, suf_lists, suf_order, suf_parts)) => {
                    if needs_settle {
                        SYNC_ORIGINS[0].fetch_add(1, Ordering::Relaxed);
                        // Run `pre` asynchronously behind existing flights, then
                        // settle once so `placed_writes` land into title memory
                        // before `suf` refreshes (1 GPU wait instead of 2).
                        self.execute_parts(pre_lists, pre_order, &pre_parts);
                        let mut submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
                        self.settle(&mut submitted, WHY_READ);
                        drop(submitted);
                        land();
                    } else {
                        self.execute_parts(pre_lists, pre_order, &pre_parts);
                    }
                    self.execute_parts(suf_lists, suf_order, &suf_parts);
                }
                Err((lists, order)) => {
                    SYNC_ORIGINS[1].fetch_add(1, Ordering::Relaxed);
                    let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
                    self.execute(&runs);
                    crate::reaper::recycle(lists, order);
                }
            }
            return;
        }
        if world_single_submit_active(order.len()) {
            let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
            crate::queue::before_sync();
            let _ = self.submit(&runs, parts, false);
            crate::reaper::recycle(lists, order);
            return;
        }
        late_threads();
        let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
        let sent = self.submit(&runs, parts, true);
        let Some((mut submitted, sent)) = sent else {
            // (Not reached: a submission sent ahead always comes back.)
            crate::reaper::recycle(lists, order);
            return;
        };
        let write_trace = trace_writes(&runs);
        let told = !sent.writes.is_empty();
        let most = {
            let mut line = line();
            let Line { line: items, written, readbacks, lists: flying, target, .. } = &mut *line;
            join_ranges(
                written,
                sent.back
                    .iter()
                    .flat_map(|(_, ranges)| ranges.iter().copied())
                    .chain(sent.texture_back_ranges.iter().copied()),
            );
            let mut has_readbacks = false;
            if late_recycle() != 0 && !relay() {
                for &i in &order {
                    let deferred = lists[i].host().deferred();
                    let list_has_backs = !deferred.backs.is_empty() || !deferred.texture_backs.is_empty();
                    has_readbacks |= list_has_backs;
                    if late_recycle() == 2 && list_has_backs {
                        join_ranges(
                            readbacks,
                            deferred
                                .backs
                                .iter()
                                .filter_map(|&(_, dst, layout)| readback_range(dst, layout))
                                .chain(deferred.texture_backs.iter().map(crate::texback::Back::range)),
                        );
                    }
                }
            }
            *flying += order.len();
            *target = *submitted;
            items.push(Late::Run(Box::new(Flight {
                number: sent.number,
                fence: *target,
                lists,
                order,
                card: sent.card,
                back: sent.back,
                mirrors: sent.mirrors,
                own: sent.own,
                texture_back_ranges: sent.texture_back_ranges,
                has_readbacks,
                recycled_lists: 0,
                write_trace,
            })));
            items.extend(sent.writes.into_iter().map(|(at, what, bytes)| Late::Write(at, what, bytes)));
            *flying >= late_most()
        };
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        RELAY_MOVED.notify_one();
        if told && !late_writes() {
            self.settle(&mut submitted, WHY_WRITES);
        } else if most && relay_exact() {
            // Until there are fewer, not until there are none.
            relay_wait(WHY_MOST, |line| line.lists < late_most());
        } else if most && (relay() || late_recycle() == 0 || !self.recycle_at_cap()) {
            self.settle(&mut submitted, WHY_MOST);
        } else {
            LINE_MOVED.notify_one();
        }
        drop(submitted);
        land();
    }

    /// Called under the submission lock. Reclaim command lists after their
    /// fence while leaving the flights and their ordered guest effects queued.
    fn recycle_at_cap(&self) -> bool {
        // SAFETY: a query of the submit queue's fence.
        let completed = unsafe { self.fence.GetCompletedValue() };
        if completed == u64::MAX || self.card_results_low() {
            return false;
        }
        let mut line = line();
        let mut landed = Vec::new();
        let mut count = 0;
        let with_readbacks = !line.readbacks.is_empty();
        for item in &line.line {
            let Late::Run(flight) = item else { continue };
            if flight.has_readbacks {
                if late_recycle() == 1 {
                    drop(line);
                    LATE_CAP_STATS.lock().unwrap_or_else(|e| e.into_inner()).readback_fallbacks += 1;
                    return false;
                }
                continue;
            }
            if flight.fence <= completed {
                count += flight.order.len();
            }
        }
        // Bound deferred flight metadata and write-back work even if the GPU
        // repeatedly gets ahead. Keep the ordinary settle as the fallback.
        if count == 0 || line.lists - count >= late_most() || line.recycled + count > late_most() {
            if with_readbacks {
                drop(line);
                LATE_CAP_STATS.lock().unwrap_or_else(|e| e.into_inner()).readback_fallbacks += 1;
            }
            return false;
        }
        for item in &mut line.line {
            let Late::Run(flight) = item else { continue };
            if flight.fence <= completed && !flight.has_readbacks && !flight.order.is_empty() {
                flight.recycled_lists = flight.order.len();
                landed.push((std::mem::take(&mut flight.lists), std::mem::take(&mut flight.order)));
            }
        }
        line.lists -= count;
        line.recycled += count;
        drop(line);
        for (lists, _) in &mut landed {
            for list in lists {
                list.release_tables();
            }
        }
        self::line().landed.extend(landed);
        let mut cap = LATE_CAP_STATS.lock().unwrap_or_else(|e| e.into_inner());
        cap.avoided += 1;
        cap.recycled += count;
        cap.avoided_with_readbacks += u64::from(with_readbacks);
        true
    }

    /// Sends `list`, a closed list of ours (the present's copy), as a
    /// flight ([`late_free_present`]): not waited for, settled with the
    /// others. The caller keeps the list and does not reset it before the
    /// submission whose number comes back has finished ([`FINISHED`]); 0 if
    /// it ran and was waited for after all.
    fn execute_own(&self, list: &HostList) -> u64 {
        late_threads();
        let Some((submitted, sent)) = self.submit(&[list], &[], true) else {
            return 0;
        };
        let number = sent.number;
        {
            let mut line = line();
            let Line { line: items, written, lists: flying, target, .. } = &mut *line;
            join_ranges(
                written,
                sent.back
                    .iter()
                    .flat_map(|(_, ranges)| ranges.iter().copied())
                    .chain(sent.texture_back_ranges.iter().copied()),
            );
            *flying += 1;
            *target = *submitted;
            items.push(Late::Run(Box::new(Flight {
                number,
                fence: *target,
                lists: Vec::new(),
                order: Vec::new(),
                card: sent.card,
                back: sent.back,
                mirrors: sent.mirrors,
                own: sent.own,
                texture_back_ranges: sent.texture_back_ranges,
                has_readbacks: false,
                recycled_lists: 0,
                write_trace: trace_writes(&[list]),
            })));
            items.extend(sent.writes.into_iter().map(|(at, what, bytes)| Late::Write(at, what, bytes)));
        }
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        LINE_MOVED.notify_one();
        RELAY_MOVED.notify_one();
        drop(submitted);
        number
    }

    /// Waits for the card to run every flight in the air ([`late`]) and
    /// does what they left to do, as [`Host::execute`] does for one
    /// submission after its wait: the pieces their shaders wrote in copies
    /// in the card's memory are fetched and merged (each once), the ranges
    /// they declared in the other copies are compared and copied back
    /// (each byte once, whichever flights declared it), and then, in the
    /// order they were given: their bottom-of-pipe writes and the fence
    /// signals behind them. `submitted` is the submission lock's value;
    /// `why` one of the `WHY_` places. Nothing happens if nothing flies.
    fn settle(&self, submitted: &mut u64, why: usize) {
        self.settle_with_timing(submitted, why, None, None);
    }

    fn settle_with_timing(
        &self,
        submitted: &mut u64,
        why: usize,
        mut timing: Option<&mut LateSettleTiming>,
        fills: Option<&[&HostList]>,
    ) {
        if !late() {
            return;
        }
        if relay() {
            // Nothing is settled here: the thread that lands flights does
            // it, in order, and this waits until nothing is in the air and
            // nothing is being landed. Every point that settled before
            // comes here, so each still sees title memory, fences and
            // bottom-of-pipe values as after a settle.
            relay_wait(why, |line| line.line.is_empty() && !line.settling);
            return;
        }
        let reads = fills.map(|runs| {
            let mut reads = Vec::new();
            for list in runs {
                join_ranges(&mut reads, list.deferred().copies.iter().filter_map(|step| match step {
                    Step::Fill(_, at, len, _) => Some((*at, *at + *len)),
                    _ => None,
                }));
            }
            reads
        });
        let was_working = working(true);
        let mut counted = false;
        loop {
            let (items, target, partial) = {
                let mut line = line();
                if line.line.is_empty() {
                    line.readbacks.clear();
                    line.settling = false;
                    break;
                }
                line.settling = true;
                if let Some((end, target)) = reads.as_deref().and_then(|reads| fill_prefix(&line.line, reads)) {
                    (line.line.drain(..end).collect::<Vec<_>>(), target, true)
                } else {
                    line.written.clear();
                    line.lists = 0;
                    line.recycled = 0;
                    (std::mem::take(&mut line.line), *submitted, false)
                }
            };
            let flights = items.iter().filter(|i| matches!(i, Late::Run(_))).count();
            if !counted {
                counted = true;
                add_settle_count(why);
            }
            LATE_STATS[11].fetch_add(flights as u64, Ordering::Relaxed);
            if flights > 0 {
                submitting(2, flights);
                let cap_lists = if why == WHY_MOST {
                    // SAFETY: the host fence belongs to this queue. MAX signals device removal.
                    let completed = unsafe { self.fence.GetCompletedValue() };
                    if completed == u64::MAX {
                        None
                    } else {
                        let mut done = 0;
                        let mut total = 0;
                        for item in &items {
                            if let Late::Run(flight) = item {
                                let lists = flight.order.len();
                                total += lists;
                                if flight.fence <= completed {
                                    done += lists;
                                }
                            }
                        }
                        Some((done, total))
                    }
                } else {
                    None
                };
                let waiting = std::time::Instant::now();
                working(false);
                let runs = || items.iter().filter_map(|item| match item {
                    Late::Run(flight) => Some(flight.as_ref()),
                    _ => None,
                })
                .flat_map(|flight| flight.order.iter().map(|&i| flight.lists[i].host()))
                .collect::<Vec<_>>();
                if let Err(e) = self.wait_submission_or_dump(target, "settle", None, runs) {
                    let runs = runs();
                    fail(format_args!(
                        "could not confirm fence {target} for {flights} submissions sent ahead ({e}){}{}",
                        self.removal_data(&runs),
                        last_notes(&runs)
                    ));
                }
                stood(waiting);
                working(true);
                let gpu = waiting.elapsed();
                add_settle_wait(why, gpu.as_micros() as u64);
                #[cfg(feature = "diagnostics")]
                crate::copystat::card_waited(gpu.as_micros() as u64, || {
                    format!("{flights} submissions sent ahead, settled together")
                });
                submitting(3, flights);
                let copying = std::time::Instant::now();
                let mut seen = crate::turbo::FastSet::default();
                let mut back: Vec<Declared> = Vec::new();
                for item in &items {
                    let Late::Run(flight) = item else {
                        continue;
                    };
                    if let Some(card) = &flight.card {
                        self.card_back(card, submitted, &mut seen, timing.as_deref_mut());
                    }
                    for (shadow, ranges) in &flight.back {
                        match back.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
                            Some((_, all)) => {
                                for range in ranges {
                                    if !all.contains(range) {
                                        all.push(*range);
                                    }
                                }
                            }
                            None => back.push((shadow.clone(), ranges.clone())),
                        }
                    }
                }
                hand_back(&back);
                let back_us = copying.elapsed().as_micros() as u64;
                if let Some(timing) = timing.as_deref_mut() {
                    timing.fence_us += gpu.as_micros() as u64;
                    timing.back_us += back_us;
                }
                if let Some((done, total)) = cap_lists {
                    let mut cap = LATE_CAP_STATS.lock().unwrap_or_else(|e| e.into_inner());
                    cap.samples += 1;
                    cap.completed += done;
                    cap.lists += total;
                    cap.wait_us += gpu.as_micros() as u64;
                    cap.copy_us += back_us;
                }
                COPY_BACK[0].fetch_add(back_us, Ordering::Relaxed);
                crate::profiler::add(crate::profiler::Metric::CopyBackUs, back_us);
            }
            // In the order given: what tells the title the card is done.
            let mut last = 0;
            let mut landed = Vec::new();
            for item in items {
                match item {
                    Late::Run(mut flight) => {
                        last = flight.number;
                        for &i in &flight.order {
                            read_backs(flight.lists[i].host());
                        }
                        with_landed_retire(|| {
                            for list in &mut flight.lists {
                                list.release_tables();
                            }
                        });
                        if let Some(card) = flight.card {
                            self.card_done(card);
                        }
                        if let Some(own) = flight.own.take() {
                            own.landed();
                        }
                        landed.push((flight.lists, flight.order));
                    }
                    Late::Write(at, what, bytes) => what.write(at as *mut u8, bytes),
                    Late::Signal(fence, value) => crate::fence::set(fence as crate::object::This, value),
                }
            }
            if last > 0 {
                FINISHED.store(last, Ordering::Release);
                finish_textures(last);
                bury(last);
            }
            let mut line = line();
            line.landed.extend(landed);
            if partial {
                let Line { line: items, written, readbacks, lists, recycled, settling, .. } = &mut *line;
                written.clear();
                readbacks.clear();
                *lists = 0;
                *recycled = 0;
                let mut ranges = Vec::new();
                for item in items.iter() {
                    let Late::Run(flight) = item else { continue };
                    ranges.extend(flight.back.iter().flat_map(|(_, ranges)| ranges.iter().copied()));
                    ranges.extend(flight.texture_back_ranges.iter().copied());
                    if flight.recycled_lists == 0 {
                        *lists += flight.order.len().max(1);
                    }
                    *recycled += flight.recycled_lists;
                    if late_recycle() == 2 && flight.has_readbacks {
                        for &i in &flight.order {
                            let deferred = flight.lists[i].host().deferred();
                            join_ranges(
                                readbacks,
                                deferred
                                    .backs
                                    .iter()
                                    .filter_map(|&(_, dst, layout)| readback_range(dst, layout))
                                    .chain(deferred.texture_backs.iter().map(crate::texback::Back::range)),
                            );
                        }
                    }
                }
                join_ranges(written, ranges);
                *settling = false;
                break;
            }
        }
        if counted {
            self.log_messages();
            submitting(0, 0);
            // What was settled may be what a queue stands at, and the
            // caller may not be one that looks (a read-back, a present).
            if why != WHY_CARD_DONE {
                line().poke = true;
                LINE_MOVED.notify_one();
            }
        }
        working(was_working);
    }

    /// Snapshot the last overlapping writer before settling.
    fn trace_read_dependency(&self, block: &LateBlock) -> Option<LateReadDependency> {
        if !late_read_trace() {
            return None;
        }
        let line = line();
        for item in line.line.iter().rev() {
            let Late::Run(flight) = item else { continue };
            let readback = flight.order.iter().find_map(|&i| {
                flight.lists[i].host().deferred().backs.iter().find_map(|&(_, dst, layout)| {
                    readback_range(dst, layout).filter(|&range| block.overlaps(range))
                })
            });
            let writer = readback.map(|range| ("readback", range)).or_else(|| {
                flight.back.iter().flat_map(|(_, ranges)| ranges).copied()
                    .find(|&range| block.overlaps(range)).map(|range| ("shader", range))
            });
            if let Some((source, range)) = writer {
                let origins = flight.write_trace.iter().filter(|&&(range, _)| block.overlaps(range))
                    .fold(0, |mask, &(_, origin)| mask | match origin {
                        WriteOrigin::RootUav => 1,
                        WriteOrigin::ViewUav => 2,
                        WriteOrigin::FlatMemory | WriteOrigin::PlacedCopy => 4,
                    });
                // SAFETY: a query of the submit queue's fence.
                let completed = unsafe { self.fence.GetCompletedValue() };
                return (completed != u64::MAX).then_some(LateReadDependency {
                    fence: flight.fence, target: line.target, completed, source, range, origins,
                });
            }
        }
        None
    }

    /// [`Host::execute`], or with `late` the first half of
    /// [`Host::execute_late`]: the lists are prepared and sent, and what is
    /// to be done once they have run comes back with the submission lock
    /// still held.
    fn submit<'a>(
        &'a self,
        runs: &[&HostList],
        parts: &[usize],
        late: bool,
    ) -> Option<(std::sync::MutexGuard<'a, u64>, Sent)> {
        #[cfg(feature = "xess")]
        crate::xess::xell::on_render_submit_begin();
        #[cfg(feature = "diagnostics")]
        let called = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_begins();
        // One submission at a time from preparation to copy-back: snapshots
        // and the ranges shaders write are per host copy, not per submission.
        let mut submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        let was_working = working(true);
        submitting(1, runs.len());
        for list in runs {
            list.take_given();
            list.take_coming();
        }
        // Flights in the air ([`late`]): attempt GPU-side `card_steps` for
        // blocked `Step::Fill` (and stage-2 `Step::Copy`) before falling back
        // to synchronous `settle()`.
        let t_cs = std::time::Instant::now();
        let own = if late { self.card_steps(runs) } else { None };
        if late {
            crate::profiler::add(
                crate::profiler::Metric::WorkerCardStepsUs,
                t_cs.elapsed().as_micros() as u64,
            );
        }
        if !late {
            SYNC_ORIGINS[3].fetch_add(1, Ordering::Relaxed);
            self.settle(&mut submitted, WHY_SYNC);
        } else if own.is_none() {
            while let Some(block) = late_blocked(runs) {
                let why = block.why;
                if relay_exact() && why == WHY_READ {
                    // Only until the flights that may write what is read have
                    // landed: their copy-back's end, not the card's other work.
                    relay_wait(why, |line| {
                        blocked_by(&line.written, runs, false).is_none()
                            && !card_steps::copied_read(&card_steps::copies(line), runs)
                    });
                    break;
                } else {
                    let fills = (!relay() && block.kind == "fill").then_some(runs);
                    let dependency = if why == WHY_READ { self.trace_read_dependency(&block) } else { None };
                    if let Some(LateReadDependency { fence, target, completed, source, range: (from, to), origins }) = dependency {
                        let started = std::time::Instant::now();
                        let mut timing = LateSettleTiming { accesses: block.accesses, ..LateSettleTiming::default() };
                        self.settle_with_timing(&mut submitted, why, Some(&mut timing), fills);
                        let [(a, b), (c, d)] = block.accesses;
                        tracing::info!(
                            "[LATE READ] {} {} range={:#x}..{:#x} writer={} target={} completed={} settle_ms={:.2} access={:#x}..{:#x} dst={:#x}..{:#x} root_uav={} view_uav={} flat_memory={} fence_ms={:.2} back_ms={:.2} compared_pieces={} changed_pieces={} unchecked_pieces={}",
                            block.kind, source, from, to, fence, target, completed, started.elapsed().as_secs_f64() * 1000.0,
                            a, b, c, d, origins & 1 != 0, origins & 2 != 0, origins & 4 != 0,
                            timing.fence_us as f64 / 1000.0, timing.back_us as f64 / 1000.0,
                            timing.compared_pieces, timing.changed_pieces, timing.unchecked_pieces,
                        );
                    } else {
                        self.settle_with_timing(&mut submitted, why, None, fills);
                    }
                    if fills.is_none() {
                        break;
                    }
                }
            }
        }
        // Prepend `own.list` ahead of the submission's lists when `card_steps`
        // moved blocked fills/copies onto the GPU.
        let with: Vec<&HostList>;
        let runs = match &own {
            Some(own) => {
                with = std::iter::once(own.list()).chain(runs.iter().copied()).collect();
                &with[..]
            }
            None => runs,
        };
        let parts: Vec<usize> = parts.iter().map(|&n| n + usize::from(own.is_some())).collect();
        let behind = late && flying();
        // Before this submission counts as started: what the sweep lets go
        // of is named by no list, and nothing runs now (behind flights the
        // sweep waits for a submission that finds none in the air: there is
        // one at every present).
        let t_pre = std::time::Instant::now();
        static SWEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if !behind {
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        } else if late_free_present() && now_ms() > SWEPT.load(Ordering::Relaxed) + 1500 {
            // With the present sent ahead nothing else brings a moment
            // with nothing in the air: one is made for the sweep.
            SYNC_ORIGINS[2].fetch_add(1, Ordering::Relaxed);
            self.settle(&mut submitted, WHY_SYNC);
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        }
        let t_after_sweep = std::time::Instant::now();
        crate::profiler::add(
            crate::profiler::Metric::WorkerSweepUs,
            (t_after_sweep - t_pre).as_micros() as u64,
        );
        let behind = late && flying();
        // Descriptors copied directly into placed shader-visible heaps as plain
        // bytes, before command lists that index those slots are submitted.
        crate::descriptor::sync_heaps();
        // The slots that waited for a texture's host copy, before the
        // lists that may read them run.
        crate::descriptor::make_waiting();
        crate::profiler::add(
            crate::profiler::Metric::WorkerPreSubmitUs,
            t_pre.elapsed().as_micros() as u64,
        );
        let weight = 1 + parts.len() as u64;
        let this_submission = STARTED.fetch_add(weight, Ordering::AcqRel) + weight;
        // The ranges shaders write are counted for it (with the relay).
        crate::shadow::preparing(this_submission);
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let lock = (started - called).as_micros() as u64;
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::Submissions, 1);
        let mut lists: Vec<Option<ID3D12CommandList>> = Vec::with_capacity(2 * runs.len());
        // Where each run's lists start in `lists`.
        let mut firsts = Vec::with_capacity(runs.len());
        let mut batch = Batch::default();
        // The time a settle of flights takes inside this preparing: the
        // wait for the card and the copy-back have their own places on the
        // frame line (run 92 showed them twice, "preparing" 250 ms for 135).
        let mut settled = std::time::Duration::ZERO;
        let ask_once = crate::watch::once();
        if behind {
            let refreshes = Batch::planned_refreshes(runs);
            let ranges = if ask_once {
                let ranges = Batch::watched_ranges(&refreshes);
                crate::watch::ask_once(&ranges);
                Some(ranges)
            } else {
                None
            };
            if stale_under_flights(&refreshes) {
                let settling = std::time::Instant::now();
                self.settle(&mut submitted, WHY_STALE);
                settled += settling.elapsed();
                if let Some(ranges) = ranges {
                    crate::watch::ask_once(&ranges);
                }
            }
        } else if ask_once {
            let mut spans: crate::turbo::FastMap<usize, (usize, usize)> =
                crate::turbo::FastMap::default();
            for list in runs {
                for step in &list.deferred().copies {
                    if let Step::Refresh(shadow, address, len) = step
                        && shadow.kernel_watched()
                    {
                        let span = spans
                            .entry(std::sync::Arc::as_ptr(shadow) as usize)
                            .or_insert((*address, *address + *len));
                        *span = (span.0.min(*address), span.1.max(*address + *len));
                    }
                }
            }
            let ranges: Vec<(usize, usize)> = spans.into_values().collect();
            crate::watch::ask_once(&ranges);
        }
        let mut live_buffers: crate::turbo::FastMap<usize, u32> = crate::turbo::FastMap::default();
        let single_submit = !late && world_single_submit_active(runs.len());
        #[cfg(feature = "diagnostics")]
        let split_groups = single_submit || (!late && timing());
        #[cfg(not(feature = "diagnostics"))]
        let split_groups = single_submit;
        let t_def = std::time::Instant::now();
        crate::profiler::add(
            crate::profiler::Metric::PrepStaleUs,
            (t_def - started).saturating_sub(settled).as_micros() as u64,
        );
        if !parts.is_empty() {
            batch.refresh_front_joined(runs, &parts);
        }
        let mut used_preludes = Vec::new();
        let mut texture_uploads = Vec::with_capacity(runs.len());
        let mut writes_collector = SubmissionWrites::default();
        for list in runs {
            texture_uploads.push(
                list.run_deferred(
                    &mut batch,
                    |i| own.as_ref().is_some_and(|taken| taken.takes(list, i)),
                    &mut writes_collector,
                ),
            );
        }
        let t_prel = std::time::Instant::now();
        crate::profiler::add(
            crate::profiler::Metric::PrepDeferredUs,
            (t_prel - t_def).as_micros() as u64,
        );
        // Hoist non-aliasing texture uploads to a single head prelude so earlier
        // command lists in the same submission never sample uncopied placed mips.
        let mut head_uploads = Vec::new();
        if !split_groups {
            let mut seen_copies: crate::turbo::FastSet<usize> = crate::turbo::FastSet::default();
            for list_uploads in &mut texture_uploads {
                if list_uploads.is_empty() {
                    continue;
                }
                let mut remain = Vec::new();
                for upload in list_uploads.drain(..) {
                    let key = std::sync::Arc::as_ptr(&upload.copy) as usize;
                    if seen_copies.insert(key) {
                        head_uploads.push(upload);
                    } else {
                        remain.push(upload);
                    }
                }
                *list_uploads = remain;
            }
        }
        if let Some((cmd_list, prelude)) = HostList::upload_prelude(&head_uploads) {
            lists.push(Some(cmd_list));
            used_preludes.push(prelude);
        }
        for (list, uploads) in runs.iter().zip(&texture_uploads) {
            firsts.push(lists.len());
            if split_groups {
                // Separate `ExecuteCommandLists` per list decays read-only states to `COMMON`.
                live_buffers.clear();
            }
            if let Some((cmd_list, prelude)) = list.prelude(&mut live_buffers, uploads) {
                lists.push(Some(cmd_list));
                used_preludes.push(prelude);
            }
            lists.push(Some(list.list.clone().into()));
        }
        let t_flush = std::time::Instant::now();
        crate::profiler::add(
            crate::profiler::Metric::PrepPreludeUs,
            (t_flush - t_prel).as_micros() as u64,
        );
        batch.flush();
        let t_tiled = std::time::Instant::now();
        crate::profiler::add(
            crate::profiler::Metric::PrepDeferredUs,
            (t_tiled - t_flush).as_micros() as u64,
        );
        let mut tiled_commits: Vec<(std::sync::Arc<crate::resource::HostTexture>, u32, u64)> = Vec::new();
        let mut uploaded_mips: Vec<(std::sync::Arc<crate::resource::HostTexture>, u32)> = Vec::new();
        let tiled_on = crate::tiles::wanted();
        let tiled_room = if tiled_on {
            crate::resource::room(self.video_memory())
        } else {
            true
        };
        for upload in head_uploads.iter().chain(texture_uploads.iter().flatten()) {
            if let Some(tiled) = upload.copy.tiled.as_ref() {
                let (changed, shown, waiting) = tiled.uploaded_on(
                    &self.queue,
                    &self.device,
                    &upload.copy.texture,
                    upload.held_host_mips(),
                    tiled_room,
                );
                if shown != u32::MAX {
                    let first_ready = shown.saturating_add(upload.copy.base);
                    uploaded_mips.push((upload.copy.clone(), first_ready));
                    if changed || tiled.first_shown() != Some(shown) {
                        tiled_commits.push((upload.copy.clone(), shown, upload.memory_start()));
                    }
                }
                if waiting {
                    crate::tiles::STATS[9].fetch_add(1, Ordering::Relaxed);
                    crate::descriptor::host::levels_waiting(upload.memory_start());
                }
            } else {
                uploaded_mips.push((upload.copy.clone(), upload.first_mip()));
            }
        }
        let mut pending_mirrors = Vec::new();
        let mut texture_back_ranges = Vec::new();
        let mut writes = Vec::new();
        for list in runs {
            let mut deferred = list.deferred();
            if tiled_on {
                for write in &mut deferred.card_tile_writes {
                    write.ran = true;
                    if let Some(tiled) = write.copy.tiled.as_ref() {
                        let (changed, shown) = tiled.card_wrote_on(
                            &self.queue,
                            &self.device,
                            &write.copy.texture,
                            write.levels,
                        );
                        if shown != u32::MAX && (changed || tiled.first_shown() != Some(shown)) {
                            tiled_commits.push((write.copy.clone(), shown, write.memory));
                        }
                    }
                }
            }
            if !deferred.direct_uploads.is_empty() {
                uploaded_mips.extend(deferred.direct_uploads.iter().cloned());
            }
            if !deferred.pending_mirrors.is_empty() {
                pending_mirrors.append(&mut deferred.pending_mirrors);
            }
            if late {
                texture_back_ranges
                    .extend(deferred.texture_backs.iter().map(crate::texback::Back::range));
                writes.extend_from_slice(&deferred.writes);
            }
        }
        crate::watch::ask_once_end();
        let t_snap = std::time::Instant::now();
        crate::profiler::add(
            crate::profiler::Metric::PrepTiledUs,
            (t_snap - t_tiled).as_micros() as u64,
        );
        // The snapshots of the ranges shaders may write, if they were left
        // for now (`crate::shadow::wide_back`): the refreshes are done, the
        // lists have not gone to the card.
        {
            crate::shadow::take_snapshots();
            let snap_us = t_snap.elapsed().as_micros() as u64;
            crate::profiler::add(crate::profiler::Metric::PrepSnapUs, snap_us);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::SnapshotUs, snap_us);
        }
        // Copies in the card's memory: what changed on their CPU side goes
        // up ahead of the lists (coalesced into the same `ExecuteCommandLists`
        // slice when not in single-submit anti-TDR mode), and a compare of
        // what the shaders may write follows them in the same submission.
        let flown = late && relay();
        if flown && self.card_results_low() {
            let settling = std::time::Instant::now();
            self.settle(&mut submitted, WHY_MOST);
            settled += settling.elapsed();
        }
        track_in_flight_textures(this_submission, tiled_commits, uploaded_mips, pending_mirrors);
        let coalesce_sync = !split_groups;
        let t_card = std::time::Instant::now();
        let (card, mut card_order) =
            self.card_before(&writes_collector.all, flown, coalesce_sync);
        if let Some(sync) = card.as_ref().and_then(|c| c.sync.clone()) {
            lists.insert(0, Some(sync));
            firsts.iter_mut().for_each(|f| *f += 1);
        }
        if let Some(check) = card.as_ref().and_then(|c| c.check.clone()) {
            lists.push(Some(check));
        }
        crate::profiler::add(
            crate::profiler::Metric::PrepCardBeforeUs,
            t_card.elapsed().as_micros() as u64,
        );
        let prepared = std::time::Instant::now();
        if late {
            crate::profiler::note_lists_submitted(runs.len() as u64, false);
            *submitted += 1;
            let t_exec = std::time::Instant::now();
            // SAFETY: closed lists; the fence is ours. `card_order` stays held
            // across `ExecuteCommandLists` so `relay_card_back` stays strictly
            // ordered with `card.sync`, then drops immediately.
            let signalled = unsafe {
                self.queue.ExecuteCommandLists(&lists);
                drop(card_order.take());
                self.queue.Signal(&self.fence, *submitted)
            };
            let t_post = std::time::Instant::now();
            crate::profiler::add(
                crate::profiler::Metric::WorkerExecListsUs,
                (t_post - t_exec).as_micros() as u64,
            );
            self.card_sent();
            if let Err(e) = signalled {
                fail(format_args!("a submission sent ahead could not be followed by a signal ({e})"));
            }
            for prelude in used_preludes {
                retire(PooledPrelude(Some(prelude)));
            }
            for upload in head_uploads.iter().chain(texture_uploads.iter().flatten()) {
                upload.submitted(*submitted);
            }
            let back = writes_collector.all;
            let mirrors = place::placed_mirrors(runs);
            let prep_us = (prepared - started).saturating_sub(settled).as_micros() as u64;
            SUBMISSION_US[0].fetch_add(prep_us, Ordering::Relaxed);
            crate::profiler::add(crate::profiler::Metric::CpuPrepUs, prep_us);
            crate::profiler::add(
                crate::profiler::Metric::WorkerPostSubmitUs,
                t_post.elapsed().as_micros() as u64,
            );
            submitting(0, 0);
            #[cfg(feature = "diagnostics")]
            crate::copystat::submission_ends(lock);
            let sent = Sent {
                number: this_submission,
                card,
                back,
                mirrors,
                own,
                texture_back_ranges,
                writes,
            };
            working(was_working);
            return Some((submitted, sent));
        }
        // Split into per-list groups for world-entry single-submit (TDR protection)
        // or diagnostics per-list GPU timing (`VICTORY_GPU_TIMING`).
        let groups: Vec<(usize, &[Option<ID3D12CommandList>])> = if split_groups {
            firsts
                .iter()
                .zip(firsts.iter().skip(1).chain([&lists.len()]))
                .enumerate()
                .filter_map(|(run_idx, (&a, &b))| (a < b).then_some((run_idx, &lists[a..b])))
                .collect()
        } else if !lists.is_empty() {
            vec![(0, &lists[..])]
        } else {
            Vec::new()
        };
        submitting(2, runs.len());
        crate::profiler::note_lists_submitted(runs.len() as u64, single_submit);
        let wait_each = !single_submit || world_single_wait();
        let last_group = groups.len().saturating_sub(1);
        for (g_idx, &(run_idx, group)) in groups.iter().enumerate() {
            if single_submit {
                SINGLE_SUBMIT_GROUPS.fetch_add(1, Ordering::Relaxed);
            }
            *submitted += 1;
            let upload_end = if split_groups { run_idx + 1 } else { runs.len() };
            if !split_groups {
                for upload in &head_uploads {
                    upload.submitted(*submitted);
                }
            }
            for upload in texture_uploads[run_idx..upload_end].iter().flatten() {
                upload.submitted(*submitted);
            }
            let started = std::time::Instant::now();
            // SAFETY: closed lists; the fence and event are ours.
            unsafe {
                self.queue.ExecuteCommandLists(group);
                drop(card_order.take());
                self.card_sent();
                if single_submit && self.messages.is_some() {
                    self.log_messages();
                }
                if let Err(e) = self.queue.Signal(&self.fence, *submitted) {
                    fail(format_args!("could not signal submission fence {} ({e})", *submitted));
                }
            }
            if wait_each || g_idx == last_group {
                working(false);
                let idx = single_submit.then_some(run_idx);
                let group_runs = || if split_groups { vec![runs[run_idx]] } else { runs.to_vec() };
                if let Err(e) = self.wait_submission_or_dump(*submitted, "execute", idx, group_runs) {
                    let group_runs = group_runs();
                    fail(format_args!(
                        "could not confirm submission fence {} ({e}){}{}",
                        *submitted,
                        self.removal_data(&group_runs),
                        last_notes(&group_runs)
                    ));
                }
                stood(started);
                working(true);
            }
            let elapsed = started.elapsed();
            if elapsed > std::time::Duration::from_millis(400) {
                note_slow_gpu_submission(elapsed.as_millis() as u64);
                // Early per-list TDR check for pinpoint DRED + Intel Breadcrumbs attribution.
                // SAFETY: plain device status query.
                if single_submit && unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    let one = [runs[run_idx]];
                    fail(format_args!(
                        "host GPU device removed during single-list submission (list {run_idx} of {}){}{}",
                        runs.len(),
                        self.removal_data(&one),
                        last_notes(&one)
                    ));
                }
            }
            // With timing on each group is one of `runs` (and the compare
            // of copies in the card's memory, with the last): every
            // command's time on the card goes to the sums by pipeline.
            #[cfg(feature = "diagnostics")]
            if timing() {
                // SAFETY: a plain query.
                let frequency = unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1);
                for (ms, op) in runs[run_idx].slowest(frequency, usize::MAX) {
                    crate::copystat::command_took(&op, ms);
                }
            }
            // A submission of one list was never named here (`groups.len()
            // > 1` was the test): the two 50 ms lists of the gameplay
            // frame, each a submission of its own, printed nothing.
            #[cfg(feature = "diagnostics")]
            if timing() && elapsed > std::time::Duration::from_millis(50) {
                // SAFETY: a plain query.
                let frequency = unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1);
                let commands = runs[run_idx].notes.lock().unwrap_or_else(|e| e.into_inner()).len();
                tracing::warn!(ms = elapsed.as_millis(), commands, "slow host list");
                for (ms, op) in runs[run_idx].slowest(frequency, 6) {
                    tracing::warn!("slow list command, {ms:.1} ms: {op}");
                }
            }
            let _ = (run_idx, elapsed);
        }
        drop(card_order);
        let _ = &firsts;
        let gpu = prepared.elapsed();
        let prep_us = (prepared - started).as_micros() as u64;
        let gpu_us = gpu.as_micros() as u64;
        SUBMISSION_US[0].fetch_add(prep_us, Ordering::Relaxed);
        SUBMISSION_US[1].fetch_add(gpu_us, Ordering::Relaxed);
        crate::profiler::add(crate::profiler::Metric::CpuPrepUs, prep_us);
        crate::profiler::add(crate::profiler::Metric::GpuWaitUs, gpu_us);
        #[cfg(feature = "diagnostics")]
        crate::copystat::card_waited(gpu.as_micros() as u64, || {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone())
                .collect();
            let text = format!("{} lists, pipelines {pipelines:?}", runs.len());
            text.chars().take(1200).collect()
        });
        // The host resets a device whose submission runs for about 2 s.
        if gpu > std::time::Duration::from_millis(250) {
            if gpu > std::time::Duration::from_millis(400) {
                note_slow_gpu_submission(gpu.as_millis() as u64);
            }
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone())
                .collect();
            tracing::warn!(
                ms = gpu.as_millis(),
                lists = runs.len(),
                single_submit,
                ?pipelines,
                "slow host submission"
            );
        }
        // SAFETY: a plain query.
        if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
            fail(format_args!(
                "host GPU device removed after a submission of {} lists{}{}",
                runs.len(),
                self.removal_data(runs),
                last_notes(runs)
            ));
        }
        submitting(3, runs.len());
        // What shaders wrote goes back before the bottom-of-pipe writes,
        // which tell the title the GPU is done; each range once per
        // submission, however many dispatches declared it (the world's
        // passes declare the same big ranges dozens of times).
        let copying = std::time::Instant::now();
        // For copies in the card's memory the compare has run there: the
        // pieces that differ are fetched and merged.
        if let Some(card) = &card {
            self.card_back(card, &mut submitted, &mut crate::turbo::FastSet::default(), None);
        }
        let back = declared_writes(runs);
        hand_back(&back);
        if let Some(card) = card {
            self.card_done(card);
        }
        #[cfg(feature = "diagnostics")]
        if !back.is_empty() {
            crate::copystat::add(crate::copystat::C::BackSubmissions, 1);
        }
        // Nothing of this submission goes back to the title: no range of
        // shader writes, no value written when it is done. The wait for
        // such a one is only for order and for what the card still holds.
        #[cfg(feature = "diagnostics")]
        if back.is_empty() && runs.iter().all(|l| l.deferred().writes.is_empty()) {
            use crate::copystat::{C, add};
            add(C::NothingBack, 1);
            add(C::NothingBackUs, gpu.as_micros() as u64);
        }
        let back_us = copying.elapsed().as_micros() as u64;
        COPY_BACK[0].fetch_add(back_us, Ordering::Relaxed);
        crate::profiler::add(crate::profiler::Metric::CopyBackUs, back_us);
        for list in runs {
            // Read backs first: a value written at the bottom of the pipe
            // may be what tells the title that they are there.
            read_backs(list);
            for &(at, what, bytes) in &list.deferred().writes {
                what.write(at as *mut u8, bytes);
            }
        }
        FINISHED.store(this_submission, Ordering::Release);
        finish_textures(this_submission);
        bury(this_submission);
        for prelude in used_preludes {
            retire(PooledPrelude(Some(prelude)));
        }
        self.log_messages();
        submitting(0, 0);
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_ends(lock);
        // With the relay: nothing is in the air now, so no fetch still to
        // be merged is older than the sends to card copies so far, and
        // their notes can go.
        if relay() {
            crate::shadow::relay_fetched(*QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        }
        working(was_working);
        None
    }

    /// With `VICTORY_D3D12_DRED`: the faulting address and the allocations
    /// it lies in (by the names we give them) or the title memory copy just
    /// below it; for each list that did not finish, the command it stopped
    /// at and what the draws and dispatches in flight there run (or, in
    /// lists that never started, the pipelines they bind).
    fn removal_data(&self, runs: &[&HostList]) -> String {
        let Ok(dred) = self.device.cast::<ID3D12DeviceRemovedExtendedData1>() else {
            return String::new();
        };
        let mut text = String::new();
        let mut fault_va = None;
        // SAFETY: the outputs are the runtime's, valid while the device
        // lives; nodes are walked as linked, histories have their counts.
        unsafe {
            if let Ok(fault) = dred.GetPageFaultAllocationOutput1()
                && fault.PageFaultVA != 0
            {
                let va = fault.PageFaultVA;
                fault_va = Some(va);
                text.push_str(&format!("; page fault at {va:#x}"));
                for (what, head) in [
                    ("inside", fault.pHeadExistingAllocationNode),
                    ("inside freed", fault.pHeadRecentFreedAllocationNode),
                ] {
                    let mut names = Vec::new();
                    let mut node = head;
                    while let Some(n) = node.as_ref()
                        && names.len() < 8
                    {
                        let name = if n.ObjectNameW.is_null() {
                            "unnamed".to_owned()
                        } else {
                            n.ObjectNameW.to_string().unwrap_or_default()
                        };
                        names.push(format!("{name} (type {})", n.AllocationType.0));
                        node = n.pNext;
                    }
                    if !names.is_empty() {
                        text.push_str(&format!("; {what} {names:?}"));
                    }
                }
                text.push_str(&crate::shadow::near(va));
                text.push_str(&crate::descriptor::host::near_heaps(va));
            }
            // The plain output: the extended one (with marker texts) came
            // back without stopped lists on this host.
            let crumbs = match dred.GetAutoBreadcrumbsOutput() {
                Ok(crumbs) => crumbs,
                Err(e) => {
                    text.push_str(&format!("; no breadcrumbs ({e})"));
                    return text;
                }
            };
            // Every list's progress (done/count), in the runtime's order.
            let mut progress = Vec::new();
            let mut node = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = node.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                let ours = p.pCommandList.as_ref().map(|l| l.as_raw());
                let index = runs.iter().position(|r| Some(r.list.as_raw()) == ours);
                progress.push(format!("{done}/{} {index:?}", p.BreadcrumbCount));
                node = p.pNext;
            }
            text.push_str(&format!("; breadcrumbs (done/count, list) {progress:?}"));
            let mut plain = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = plain.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                if done < p.BreadcrumbCount && !p.pCommandHistory.is_null() {
                    let history =
                        std::slice::from_raw_parts(p.pCommandHistory, p.BreadcrumbCount as usize);
                    text.push_str(&format!(
                        "; a list stopped at command {done} of {} (op {})",
                        p.BreadcrumbCount, history[done as usize].0
                    ));
                    let list = p.pCommandList.as_ref().map(|l| l.as_raw());
                    let run = runs.iter().find(|r| Some(r.list.as_raw()) == list);
                    // The k-th marker command is the k-th note.
                    #[cfg(feature = "diagnostics")]
                    let markers: Vec<(u32, String)> = run.map_or_else(Vec::new, |r| {
                        let notes = r.notes.lock().unwrap_or_else(|e| e.into_inner());
                        history
                            .iter()
                            .enumerate()
                            .filter(|(_, op)| **op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
                            .zip(notes.iter())
                            .map(|((at, _), (note, range))| {
                                let place = fault_va.zip(*range).map(|(va, r)| fault_in(va, r));
                                (at as u32, format!("{note}{}", place.unwrap_or_default()))
                            })
                            .collect()
                    });
                    #[cfg(not(feature = "diagnostics"))]
                    let markers: Vec<(u32, String)> = run.map_or_else(Vec::new, |r| {
                        let notes = r.dred_markers.lock().unwrap_or_else(|e| e.into_inner());
                        history
                            .iter()
                            .enumerate()
                            .filter(|(_, op)| **op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
                            .zip(notes.iter())
                            .map(|((at, _), note)| (at as u32, note.clone()))
                            .collect()
                    });
                    #[cfg(not(feature = "diagnostics"))]
                    let _ = fault_va;
                    if done > 0 {
                        text.push_str(&in_flight(history, &markers, done as usize));
                    } else if let Some(r) = run {
                        let pipelines = r.pipelines.lock().unwrap_or_else(|e| e.into_inner());
                        text.push_str(&format!(", its pipelines {pipelines:?}"));
                    }
                }
                plain = p.pNext;
            }
        }
        // Pair D3D12 DRED with Intel Breadcrumbs decoded GPU crash dump (`igdext64.dll`).
        if let Some(ext) = &self.intel_ext
            && let Some(intel_dump) = ext.collect_crash_dump(None)
        {
            text.push_str(&intel_dump);
        }
        text
    }

    /// Moves the debug layer's messages into our log; returns the first
    /// error among them.
    pub(crate) fn log_messages(&self) -> Option<String> {
        let Some(queue) = &self.messages else {
            return None;
        };
        let mut first_error = None;
        // SAFETY: each message is read into a buffer of the size the queue
        // reports, then the queue is emptied.
        unsafe {
            for i in 0..queue.GetNumStoredMessages() {
                let mut size = 0;
                if queue.GetMessage(i, None, &mut size).is_err() || size == 0 {
                    continue;
                }
                let mut buffer = vec![0u64; size.div_ceil(8)];
                let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(message), &mut size).is_ok() {
                    let m = &*message;
                    let text = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength);
                    let text = String::from_utf8_lossy(text);
                    let text = text.trim_end_matches('\0');
                    tracing::warn!(id = m.ID.0, severity = m.Severity.0, "D3D12: {text}");
                    if m.Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 && first_error.is_none() {
                        first_error = Some(text.to_owned());
                    }
                }
            }
            queue.ClearStoredMessages();
        }
        first_error
    }

    /// A host render target view of `resource`, valid until it is recorded.
    pub(crate) fn rtv(
        &self,
        resource: Option<&ID3D12Resource>,
        desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next_rtv.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        // SAFETY: a slot of our heap and a live resource, or none with a
        // description (a typed null view).
        unsafe {
            let mut handle = self.rtvs.GetCPUDescriptorHandleForHeapStart();
            handle.ptr += (slot * self.rtv_size) as usize;
            self.device
                .CreateRenderTargetView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }

    /// A host depth view of `resource`, valid until it is recorded.
    pub(crate) fn dsv(
        &self,
        resource: &ID3D12Resource,
        desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next_dsv.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        // SAFETY: a slot of our heap and a live resource.
        unsafe {
            let mut handle = self.dsvs.GetCPUDescriptorHandleForHeapStart();
            handle.ptr += (slot * self.dsv_size) as usize;
            self.device
                .CreateDepthStencilView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }
}

impl HostList {
    /// The timestamp heap and its read-back buffer (diagnostics, timing on).
    #[cfg(feature = "diagnostics")]
    fn stamps(&self) -> Option<&(ID3D12QueryHeap, ID3D12Resource)> {
        if !timing() {
            return None;
        }
        self.stamps
            .get_or_init(|| {
                let device = &host()?.device;
                let mut heap: Option<ID3D12QueryHeap> = None;
                let mut back: Option<ID3D12Resource> = None;
                let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: u64::from(STAMPS) * 8,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                // SAFETY: plain object creation.
                unsafe {
                    device
                        .CreateQueryHeap(
                            &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: STAMPS, NodeMask: 0 },
                            &mut heap,
                        )
                        .ok()?;
                    device
                        .CreateCommittedResource(
                            &readback,
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut back,
                        )
                        .ok()?;
                }
                Some((heap?, back?))
            })
            .as_ref()
    }

    /// The noted commands that took longest on the GPU, longest first, as
    /// (milliseconds, text) (diagnostics, timing on, after the list ran).
    #[cfg(feature = "diagnostics")]
    fn slowest(&self, frequency: u64, n: usize) -> Vec<(f64, String)> {
        let notes = self.notes.lock().unwrap_or_else(|e| e.into_inner());
        let (Some((_, back)), count) = (self.stamps(), notes.len().min(STAMPS as usize - 1)) else {
            return Vec::new();
        };
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: (count + 1) * 8 };
        // SAFETY: a read-back buffer the finished list resolved into.
        let stamps: Vec<u64> = unsafe {
            if back.Map(0, Some(&range), Some(&mut data)).is_err() {
                return Vec::new();
            }
            let s = std::slice::from_raw_parts(data.cast::<u64>(), count + 1).to_vec();
            back.Unmap(0, None);
            s
        };
        let mut times: Vec<(f64, String)> = (0..count)
            .map(|i| {
                let ticks = stamps[i + 1].saturating_sub(stamps[i]);
                (ticks as f64 * 1e3 / frequency.max(1) as f64, notes[i].0.chars().take(300).collect())
            })
            .collect();
        times.sort_by(|a, b| b.0.total_cmp(&a.0));
        times.truncate(n);
        times
    }

    /// Starts finding heap-buffer refreshes on `victory-aside` for `host_id`
    /// at the current step position.
    pub(crate) fn refreshes_coming(
        &self,
        host_id: u64,
        work: impl FnOnce() -> Vec<aside::Refresh> + Send + 'static,
    ) {
        self.take_coming();
        let at = self.deferred().copies.len();
        let coming = aside::sweep(host_id, work);
        *self.coming.lock().unwrap_or_else(|e| e.into_inner()) = Some((host_id, at, coming));
    }

    /// Records that this list picks views from `host_id` starting at the
    /// current step position.
    pub(crate) fn picks_from(&self, host_id: u64) {
        let at = self.deferred().copies.len();
        self.picks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert((host_id, at));
    }

    /// Places submission-time heap-buffer refreshes when this list picks views
    /// from a heap (`VICTORY_SWEEP_FIRST`).
    fn take_given(&self) {
        let Some((host_id, at)) = self.picks.lock().unwrap_or_else(|e| e.into_inner()).take() else {
            return;
        };
        let own = {
            let mut coming = self.coming.lock().unwrap_or_else(|e| e.into_inner());
            if coming.as_ref().is_some_and(|(id, _, _)| *id == host_id) {
                coming.take()
            } else {
                None
            }
        };
        let given = aside::given(host_id, own.as_ref().map(|own| &own.2));
        self.put_refreshes(at, &given);
    }

    /// Splices refreshes found for this list at `at`.
    fn put_refreshes(&self, at: usize, found: &[aside::Refresh]) {
        if found.is_empty() {
            return;
        }
        for (shadow, _, _) in found {
            place::note_shadow(shadow, false);
        }
        put_among(&mut self.deferred(), at, found);
    }

    /// Waits for any pending `coming` refreshes and splices them at their recorded step.
    fn take_coming(&self) {
        let Some((_, at, coming)) = self.coming.lock().unwrap_or_else(|e| e.into_inner()).take() else {
            return;
        };
        let found = coming.wait();
        self.put_refreshes(at, &found);
    }

    pub(crate) fn close(&self) {
        self.end_render_pass();
        self.flush_pending_clears();
        self.flush_buffer_barriers();
        self.twins_to_depth();
        self.textures_back();
        #[cfg(feature = "diagnostics")]
        if let Some((heap, back)) = self.stamps() {
            let count = (self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32).min(STAMPS - 1);
            // SAFETY: an open list, our heap and read-back buffer.
            unsafe {
                self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, count);
                self.list.ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1, back, 0);
            }
        }
        let prof_count = self.prof_events.lock().unwrap_or_else(|e| e.into_inner()).next_slot;
        if prof_count > 0
            && let Some((heap, back)) = self.prof_stamps.get().and_then(Option::as_ref)
        {
            // SAFETY: an open list, our timestamp query heap, and 8-byte/slot read-back buffer.
            unsafe {
                self.list.ResolveQueryData(
                    heap,
                    D3D12_QUERY_TYPE_TIMESTAMP,
                    0,
                    u32::from(prof_count),
                    back,
                    0,
                );
            }
        }
        // Eliminate parasitic `BUFFER_READ -> COMMON` barriers: read-only
        // states (`GENERIC_READ`) implicitly decay to `COMMON` at
        // `ExecuteCommandLists` end (keeping `copy_queue` in `relay_card_back`
        // 100% compliant) while allowing subsequent lists in the same
        // submission and `work.check` SRVs to read directly with zero barriers.
        // Buffers left in `BUFFER_WRITE` (`UNORDERED_ACCESS`) or `COPY_DEST`
        // transition directly to `BUFFER_READ` (`GENERIC_READ`), never to `COMMON`.
        let back: Vec<D3D12_RESOURCE_BARRIER> = self
            .buffers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .lasts()
            .filter(|&(_, last)| last != BUFFER_READ)
            .map(|(b, last)| {
                transition(
                    b,
                    D3D12_RESOURCE_STATES(last as i32),
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                )
            })
            .collect();
        if !back.is_empty() {
            // SAFETY: an open list and buffers the list holds.
            unsafe { self.list.ResourceBarrier(&back) };
        }
        self.compaction
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .transition_to_common(&self.list);
        if let Some(ext) = host().and_then(|h| h.intel_ext())
            && ext.breadcrumbs_enabled()
        {
            let pcount = self
                .pipelines
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .len();
            ext.set_event_marker(
                &self.list,
                crate::igdext::INTC_EVENT_MARKER_END,
                &format!("host-list-end:p={pcount}"),
            );
        }
        #[cfg(not(feature = "diagnostics"))]
        if let Some(bc) = self.live_bc.get().and_then(|o| o.as_ref()) {
            let count = self
                .dred_markers
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .len() as u32;
            if count > 0 {
                let params = [D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
                    Dest: bc.gpu_va + 4,
                    Value: count,
                }];
                let modes = [D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT];
                bc.write(&params, &modes);
            }
        }
        if !aside::sweep_first() || self.picks.lock().unwrap_or_else(|e| e.into_inner()).is_none() {
            self.take_coming();
        }
        // SAFETY: our list.
        if let Err(e) = unsafe { self.list.Close() } {
            fail(format_args!(
                "a host command list did not close ({e}): a command recorded into it was invalid"
            ));
        }
    }

    /// Takes the list's deferred uploads/kept objects/steps so `recycle_landed`
    /// can reset the command list immediately while retiring held resources
    /// through `bury_lag`.
    pub(crate) fn take_held(&self) -> Deferred {
        std::mem::take(&mut *self.deferred())
    }

    #[cfg(test)]
    pub(crate) fn reset_count(&self) -> u32 {
        self.reset_count.load(Ordering::Relaxed)
    }

    /// Only after the list's last submission finished (every one is waited
    /// for).
    pub(crate) fn reset(&self) {
        *self.coming.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *self.picks.lock().unwrap_or_else(|e| e.into_inner()) = None;
        #[cfg(test)]
        self.reset_count.fetch_add(1, Ordering::Relaxed);
        self.harvest_prof_stamps();
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        self._alive.used();
        crate::kept::clear_table(&mut self.states.lock().unwrap_or_else(|e| e.into_inner()));
        self.buffers.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.reset_render_pass();
        crate::kept::clear_table(&mut self.twins.lock().unwrap_or_else(|e| e.into_inner()));
        self.has_twins.store(false, Ordering::Relaxed);
        self.has_placed_writes.store(false, Ordering::Relaxed);
        self.texture_state_epoch.fetch_add(1, Ordering::Release);
        self.plane_bindings_dirty.store(false, Ordering::Relaxed);
        self.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.ops.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.compaction
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reset();
        {
            let dropped = {
                let mut slot = self
                    .place_between
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if let Some((_, cap, used)) = slot.as_mut() {
                    *used = false;
                    if *cap > place::PLACE_BETWEEN_MAX_KEPT || crate::residency::vram_critical() {
                        slot.take()
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            drop(dropped);
        }
        #[cfg(feature = "diagnostics")]
        self.notes.lock().unwrap_or_else(|e| e.into_inner()).clear();
        #[cfg(not(feature = "diagnostics"))]
        {
            self.dred_markers.lock().unwrap_or_else(|e| e.into_inner()).clear();
            self.prelude_moves.lock().unwrap_or_else(|e| e.into_inner()).clear();
            let next = self.bc_gen.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
            if next == 0 {
                self.bc_gen.store(1, Ordering::Relaxed);
            }
        }
        {
            let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            (scratch.current, scratch.used) = (0, 0);
            // Every submission of the list has run: nothing reads its
            // scratch memory any more, and the next list to ask takes it.
            if scratch_pool() {
                give_chunks(std::mem::take(&mut scratch.chunks));
            }
        }
        let d3d_started = std::time::Instant::now();
        // SAFETY: the list is not executing.
        let reset = unsafe {
            self.allocator
                .Reset()
                .and_then(|()| self.list.Reset(&self.allocator, None))
        };
        let d3d_reset_us = d3d_started.elapsed().as_micros() as u64;
        if let Err(e) = reset {
            fail(format_args!("a host command list did not reset ({e})"));
        }
        let clear_started = std::time::Instant::now();
        self.deferred().clear_in_place();
        let clear_held_us = clear_started.elapsed().as_micros() as u64;
        LAST_RESET_PHASES.with(|cell| cell.set((d3d_reset_us, clear_held_us)));
        if let Some(ext) = host().and_then(|h| h.intel_ext())
            && ext.breadcrumbs_enabled()
        {
            let sub = STARTED.load(Ordering::Relaxed);
            ext.set_event_marker(
                &self.list,
                crate::igdext::INTC_EVENT_MARKER_BEGIN,
                &format!("host-list-reset:sub={sub}"),
            );
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::ResetNs, started.elapsed().as_nanos() as u64);
    }

    pub(crate) fn take_last_reset_phases() -> (u64, u64) {
        LAST_RESET_PHASES.with(|cell| cell.replace((0, 0)))
    }
}

thread_local! {
    static LAST_RESET_PHASES: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
}

impl HostList {

    /// Marks a texture's host copy as initialized (after a full Clear or full Copy).
    pub(crate) fn mark_initialized(&self, resource: crate::object::This) {
        if let Some(copy) = crate::resource::made_copy(resource)
            && !self.deferred().texture_mips.contains_key(&(copy.texture.as_raw() as usize))
        {
            copy.needs_init.store(false, Ordering::Release);
        }
    }

    /// Initializes an uninitialized placed/aliased RT/DS/UAV texture via
    /// `DiscardResource` (must be called after transitioning to a writable state).
    pub(crate) fn init_if_needed(&self, resource: crate::object::This) {
        if let Some(copy) = crate::resource::made_copy(resource)
            && !self.deferred().texture_mips.contains_key(&(copy.texture.as_raw() as usize))
            && copy.needs_init.swap(false, Ordering::AcqRel)
        {
            // SAFETY: open list and live texture in writable state.
            unsafe { self.list.DiscardResource(&copy.texture, None) };
        }
    }

    /// Emits an aliasing barrier before the first copy into a reused placed
    /// pool texture so ULC compression metadata is cleanly initialized.
    ///
    /// Note: `DiscardResource` is NOT called here because the destination is in
    /// `COPY_DEST` (D3D12 only allows `DiscardResource` in `RENDER_TARGET`,
    /// `DEPTH_WRITE`, or `UNORDERED_ACCESS`).
    pub(crate) fn init_placed_for_upload(&self, resource: crate::object::This, _partial: bool) {
        if let Some(copy) = crate::resource::made_copy(resource)
            && copy.needs_init.swap(false, Ordering::AcqRel)
        {
            Self::alias_for_upload(&self.list, &copy.texture);
        }
    }

    fn alias_for_upload(list: &ID3D12GraphicsCommandList, texture: &ID3D12Resource) {
        let barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                    pResourceBefore: std::mem::ManuallyDrop::new(None),
                    // SAFETY: borrowed pointer the barrier never releases.
                    pResourceAfter: std::mem::ManuallyDrop::new(unsafe {
                        std::mem::transmute_copy(texture)
                    }),
                }),
            },
        };
        // SAFETY: open list and live placed texture.
        unsafe {
            list.ResourceBarrier(&[barrier]);
        }
    }

    /// Batches multiple title-texture state transitions (e.g. Render Pass RT/DS
    /// edge transitions) plus any pending buffer barriers into a single
    /// `ResourceBarrier` call. Returns `true` if any texture changed state.
    #[allow(dead_code)]
    pub(crate) fn ensure_states_batched(&self, items: &[(crate::object::This, u32)]) -> bool {
        self.ensure_states_and_buffers_batched(items)
    }

    /// Collects BOTH pending buffer barriers AND texture transitions into ONE
    /// `ResourceBarrier` call, closing any open render pass first if barriers
    /// are emitted. Returns `true` iff any texture state transitioned.
    pub(crate) fn ensure_states_and_buffers_batched(
        &self,
        tex_items: &[(crate::object::This, u32)],
    ) -> bool {
        self.flush_conflicting_clears(tex_items);
        let buf_pending = if self.has_pending_buffer_barriers.load(Ordering::Acquire) {
            let mut buffers = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
            self.has_pending_buffer_barriers.store(false, Ordering::Release);
            buffers.take_pending_barriers()
        } else {
            Vec::new()
        };
        if tex_items.is_empty() && buf_pending.is_empty() {
            return false;
        }
        let mut tex_changed = false;
        let mut barriers = Vec::with_capacity(tex_items.len() + buf_pending.len());
        for &(resource, wanted) in tex_items {
            if let Some((texture, before)) = self.transition(resource, wanted) {
                let legal = legal_state(&texture, wanted);
                barriers.push(transition(
                    &texture,
                    D3D12_RESOURCE_STATES(before as i32),
                    D3D12_RESOURCE_STATES(legal as i32),
                ));
                tex_changed = true;
            }
        }
        if !buf_pending.is_empty() {
            BUFFER_BARRIER_BATCHES.fetch_add(1, Ordering::Relaxed);
            BUFFER_BARRIERS_EMITTED.fetch_add(buf_pending.len() as u64, Ordering::Relaxed);
            for (buf, before, after) in &buf_pending {
                barriers.push(transition(
                    buf,
                    D3D12_RESOURCE_STATES(*before as i32),
                    D3D12_RESOURCE_STATES(*after as i32),
                ));
            }
        }
        if !barriers.is_empty() {
            self.end_render_pass();
            // SAFETY: open list and live textures/buffers retained by `self.states` and `buf_pending`.
            unsafe { self.list.ResourceBarrier(&barriers) };
        }
        tex_changed
    }

    /// Monotonic epoch bumped on every texture state transition on this list.
    pub(crate) fn texture_state_epoch(&self) -> u64 {
        self.texture_state_epoch.load(Ordering::Acquire)
    }

    /// Moves a title texture's host copy to `wanted` (a host state) in this
    /// list: the host texture and the state it leaves, if that is a change.
    /// The list's first use of a texture records nothing: its prelude brings
    /// the texture there at submission.
    pub(crate) fn transition(
        &self,
        resource: crate::object::This,
        wanted: u32,
    ) -> Option<(ID3D12Resource, u32)> {
        const READ_OR_UAV_STATES: u32 = 0x8 | 0x40 | 0x80 | 0x800 | 0x2000;
        const DEPTH_READ_STATE: u32 = 0x20;
        let copy = crate::resource::host_copy(resource)?;
        let wanted = legal_state(&copy.texture, wanted);
        if wanted & READ_OR_UAV_STATES != 0 {
            copy.note_read();
        }
        if wanted & DEPTH_READ_STATE != 0 {
            copy.note_bound_without_clear();
        }
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        let moved = match states.entry(std::sync::Arc::as_ptr(&copy) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((wanted, wanted, copy));
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let before = std::mem::replace(&mut o.get_mut().1, wanted);
                (before != wanted).then(|| (copy.texture.clone(), before))
            }
        };
        if moved.is_some() {
            self.texture_state_epoch.fetch_add(1, Ordering::Release);
        }
        moved
    }

    /// Batches multiple host texture transitions into a single `ResourceBarrier`.
    fn settle_many(&self, items: &[(&std::sync::Arc<crate::resource::HostTexture>, u32)]) {
        if items.is_empty() {
            return;
        }
        const READ_OR_UAV_STATES: u32 = 0x8 | 0x40 | 0x80 | 0x800 | 0x2000;
        const DEPTH_READ_STATE: u32 = 0x20;
        for &(copy, wanted) in items {
            let wanted = legal_state(&copy.texture, wanted);
            if wanted & READ_OR_UAV_STATES != 0 {
                copy.note_read();
            }
            if wanted & DEPTH_READ_STATE != 0 {
                copy.note_bound_without_clear();
            }
            self.flush_pending_clears_for_raw(copy.texture.as_raw() as usize);
        }
        let mut transitions: Vec<(ID3D12Resource, u32, u32)> = Vec::with_capacity(items.len());
        {
            let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
            for &(copy, wanted) in items {
                let wanted = legal_state(&copy.texture, wanted);
                let before = match states.entry(std::sync::Arc::as_ptr(copy) as usize) {
                    std::collections::hash_map::Entry::Vacant(v) => {
                        v.insert((wanted, wanted, copy.clone()));
                        None
                    }
                    std::collections::hash_map::Entry::Occupied(mut o) => {
                        let before = std::mem::replace(&mut o.get_mut().1, wanted);
                        (before != wanted).then_some(before)
                    }
                };
                if let Some(before) = before {
                    transitions.push((copy.texture.clone(), before, wanted));
                }
            }
        }
        if !transitions.is_empty() {
            self.texture_state_epoch.fetch_add(1, Ordering::Release);
            let barriers: Vec<D3D12_RESOURCE_BARRIER> = transitions
                .iter()
                .map(|(tex, before, after)| {
                    transition(
                        tex,
                        D3D12_RESOURCE_STATES(*before as i32),
                        D3D12_RESOURCE_STATES(*after as i32),
                    )
                })
                .collect();
            self.end_render_pass();
            self.flush_buffer_barriers();
            // SAFETY: an open list and live textures retained by `self.states`.
            unsafe { self.list.ResourceBarrier(&barriers) };
        }
    }

    /// Moves host texture `copy` to `wanted` (a host state) in this list,
    /// as [`HostList::transition`] does a title resource's host copy, and
    /// records the barrier: for textures that are not a title resource's
    /// host copy (colour twins) and for the copies between the two.
    fn settle(&self, copy: &std::sync::Arc<crate::resource::HostTexture>, wanted: u32) {
        self.settle_many(&[(copy, wanted)]);
    }

    /// A use of title texture `resource` about to be recorded, if it is a
    /// depth texture with a colour twin (false if it is not): of the twin
    /// (`colour`: unordered access) or of the depth texture (depth target,
    /// clear, shader read, copy, resolve), writing it or only reading. The
    /// side used is first brought up to date: by a copy recorded here if
    /// this list wrote the other side since, by the list's prelude if the
    /// list uses the side as it finds it. The twin is left in the
    /// unordered access state; the caller moves the depth texture to the
    /// state its use needs, as for any texture. A twin still ahead when the
    /// list closes is copied then (`twins_to_depth`).
    /// shortcut: every depth target bound for a draw counts as written
    /// (also when the draw only tests), and every unordered access view a
    /// shader names as written; views a shader picks from the heap by a
    /// computed index are not seen here at all.
    pub(crate) fn twin_use(
        &self,
        resource: crate::object::This,
        colour: bool,
        write: bool,
    ) -> bool {
        const UNORDERED_ACCESS: u32 = 0x8;
        // Asked for every texture a draw reads: most have no twin.
        let Some(twin) = crate::resource::twin(resource) else {
            return false;
        };
        let Some(depth) = crate::resource::host_copy(resource) else {
            return false;
        };
        let side = usize::from(colour);
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        let u = twins
            .entry(std::sync::Arc::as_ptr(&twin) as usize)
            .or_insert_with(|| {
                self.has_twins.store(true, Ordering::Release);
                TwinUse {
                    depth: depth.clone(),
                    twin: twin.clone(),
                    needs: [false; 2],
                    behind: [None; 2],
                    writing: false,
                }
            });
        let copy = match u.behind[side] {
            Some(behind) => behind,
            None => {
                u.needs[side] = true;
                false
            }
        };
        u.behind[side] = Some(false);
        match (write, colour) {
            // Shaders write the twin when the draw or dispatch runs: what
            // the same one reads of the depth texture is prepared before
            // (`twins_written`).
            (true, true) => u.writing = true,
            (true, false) => u.behind[1] = Some(true),
            (false, _) => {}
        }
        drop(twins);
        if copy {
            self.twin_copy(&depth, &twin, colour);
            if !colour && self.pass_plane(&depth, &twin) {
                self.plane_bindings_dirty.store(true, Ordering::Relaxed);
            }
        } else if colour {
            self.settle(&twin.colour, UNORDERED_ACCESS);
        }
        // The depth plane's twin is written through unordered access too.
        if colour && let Some(plane) = &twin.plane {
            self.settle(plane, UNORDERED_ACCESS);
        }
        true
    }

    pub(crate) fn take_plane_bindings_dirty(&self) -> bool {
        self.plane_bindings_dirty.swap(false, Ordering::Relaxed)
    }

    /// Records the pass that draws the twin of the depth plane of `depth`
    /// into the plane, if `twin` has one, with the moves to the states the
    /// pass needs; the twin is left in the unordered access state.
    fn pass_plane(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &crate::resource::Twin,
    ) -> bool {
        const UNORDERED_ACCESS: u32 = 0x8;
        const DEPTH_WRITE: u32 = 0x10;
        const PIXEL_SHADER_RESOURCE: u32 = 0x80;
        let Some(plane) = &twin.plane else { return false };
        self.end_render_pass();
        self.settle_many(&[(depth, DEPTH_WRITE), (plane, PIXEL_SHADER_RESOURCE)]);
        let recorded = record_plane_pass(self, &depth.texture, &plane.texture);
        self.settle(plane, UNORDERED_ACCESS);
        recorded
    }

    /// Records the copy of a depth texture into its colour twin (`colour`)
    /// or of the twin into the depth texture, with the moves to the copy
    /// states. The twin is left in the unordered access state.
    fn twin_copy(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &crate::resource::Twin,
        colour: bool,
    ) {
        const UNORDERED_ACCESS: u32 = 0x8;
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        let (from, to) = if colour {
            (depth, &twin.colour)
        } else {
            (&twin.colour, depth)
        };
        self.end_render_pass();
        self.settle_many(&[(from, COPY_SOURCE), (to, COPY_DEST)]);
        self.note_dred(|| format!("twin_copy colour={colour} through={}", twin.through.is_some()));
        record_twin_copy(&self.list, &depth.texture, twin, colour);
        self.settle(&twin.colour, UNORDERED_ACCESS);
    }

    /// Before the list closes: the depth textures whose twins it wrote last
    /// are given what was written, and left readable by shaders. Shaders
    /// that pick a view from the heap by a computed index are not seen by
    /// `twin_use` and read the depth texture in lists that never name it
    /// (in a captured frame of the title no table names a shadow
    /// map for reading but the pass that fills the next one).
    fn twins_to_depth(&self) {
        if !self.has_twins.load(Ordering::Acquire) {
            return;
        }
        const SHADER_RESOURCE: u32 = 0x40 | 0x80;
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        let written: Vec<_> = twins
            .values_mut()
            .filter(|u| u.behind[0] == Some(true))
            .map(|u| {
                u.behind[0] = Some(false);
                (u.depth.clone(), u.twin.clone())
            })
            .collect();
        drop(twins);
        for (depth, twin) in &written {
            self.twin_copy(depth, twin, false);
            // Nothing of the title's is recorded after this: the pass may
            // leave its own pipeline and target set.
            self.pass_plane(depth, twin);
            self.settle(depth, SHADER_RESOURCE);
        }
    }

    pub(crate) fn texture_written(&self, resource: crate::object::This) {
        if !crate::texback::wanted(resource) {
            return;
        }
        let mut deferred = self.deferred();
        if !deferred.back_wanted.iter().any(|target| target.owner() == resource as usize)
            && let Some(target) = crate::texback::Target::new(resource)
        {
            deferred.back_wanted.push(target);
        }
    }

    fn textures_back(&self) {
        const COPY_SOURCE: u32 = 0x800;
        let wanted = std::mem::take(&mut self.deferred().back_wanted);
        if wanted.is_empty() {
            return;
        }
        let items: Vec<_> = wanted.iter().map(|t| (&t.copy, COPY_SOURCE)).collect();
        self.settle_many(&items);
        for target in wanted {
            target.copy.note_read();
            if let Some(back) = crate::texback::record(&self.list, target) {
                self.deferred().texture_backs.push(back);
            }
        }
    }

    /// The draw or dispatch just prepared is recorded: the twins it writes
    /// now hold what their depth textures lack.
    pub(crate) fn twins_written(&self) {
        if !self.has_twins.load(Ordering::Acquire) {
            return;
        }
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        for u in twins.values_mut().filter(|u| u.writing) {
            u.writing = false;
            u.behind[0] = Some(true);
        }
    }

    /// The uses of host copies that follow belong to a new command (draw,
    /// dispatch, argument clamp): see [`BufferStates`].
    pub(crate) fn begin_command(&self) {
        self.buffers.lock().unwrap_or_else(|e| e.into_inner()).next_command();
    }

    /// Moves a host copy of title memory to `wanted` ([`BUFFER_READ`] or
    /// [`BUFFER_WRITE`]) in this list: see [`BufferStates`].
    pub(crate) fn buffer_state(&self, buffer: &ID3D12Resource, wanted: u32) {
        let key = buffer.as_raw() as usize;
        if !batch_buffer_barriers_enabled() {
            let before = {
                let mut buffers = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
                buffers.update(key, buffer.clone(), wanted)
            };
            if let Some(before) = before {
                BUFFER_BARRIERS_QUEUED.fetch_add(1, Ordering::Relaxed);
                self.emit_buffer_barriers(std::slice::from_ref(&(buffer.clone(), before, wanted)));
            }
            return;
        }
        let (flushed, still_pending, coalesced) = {
            let mut buffers = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
            let prev_len = buffers.pending_barriers.len();
            let flushed = buffers.queue_transition(key, buffer.clone(), wanted);
            let cur_len = buffers.pending_barriers.len();
            let coalesced = flushed.is_none() && cur_len <= prev_len;
            let pending = cur_len > 0;
            self.has_pending_buffer_barriers.store(pending, Ordering::Release);
            (flushed, pending, coalesced)
        };
        let _ = still_pending;
        BUFFER_BARRIERS_QUEUED.fetch_add(1, Ordering::Relaxed);
        if coalesced {
            BUFFER_BARRIERS_COALESCED.fetch_add(1, Ordering::Relaxed);
        }
        if let Some(flushed) = flushed
            && !flushed.is_empty()
        {
            self.emit_buffer_barriers(&flushed);
        }
    }

    /// Flushes any queued buffer state transitions in a single `ResourceBarrier`
    /// call (1 ns atomic check on the common empty path), ending an active
    /// render pass first when non-empty.
    pub(crate) fn flush_buffer_barriers(&self) {
        if !self.has_pending_buffer_barriers.load(Ordering::Acquire) {
            return;
        }
        let pending = {
            let mut buffers = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
            self.has_pending_buffer_barriers.store(false, Ordering::Release);
            buffers.take_pending_barriers()
        };
        if !pending.is_empty() {
            self.emit_buffer_barriers(&pending);
        }
    }

    fn emit_buffer_barriers(&self, pending: &[(ID3D12Resource, u32, u32)]) {
        if pending.is_empty() {
            return;
        }
        self.end_render_pass();
        BUFFER_BARRIER_BATCHES.fetch_add(1, Ordering::Relaxed);
        BUFFER_BARRIERS_EMITTED.fetch_add(pending.len() as u64, Ordering::Relaxed);
        if pending.len() <= 16 {
            let mut stack: [std::mem::MaybeUninit<D3D12_RESOURCE_BARRIER>; 16] =
                [const { std::mem::MaybeUninit::uninit() }; 16];
            for (i, (buf, before, after)) in pending.iter().enumerate() {
                stack[i].write(transition(
                    buf,
                    D3D12_RESOURCE_STATES(*before as i32),
                    D3D12_RESOURCE_STATES(*after as i32),
                ));
            }
            // SAFETY: initialized `pending.len()` elements; open list and live buffers.
            unsafe {
                let slice = std::slice::from_raw_parts(stack.as_ptr().cast(), pending.len());
                self.list.ResourceBarrier(slice);
            }
        } else {
            let barriers: Vec<D3D12_RESOURCE_BARRIER> = pending
                .iter()
                .map(|(buf, before, after)| {
                    transition(
                        buf,
                        D3D12_RESOURCE_STATES(*before as i32),
                        D3D12_RESOURCE_STATES(*after as i32),
                    )
                })
                .collect();
            // SAFETY: open list and live buffers.
            unsafe { self.list.ResourceBarrier(&barriers) };
        }
    }

    /// At submission: the list that moves each texture this list uses from
    /// its real state to the one the list starts with; the textures' real
    /// states become those the list ends with. For depth textures with a
    /// colour twin it first copies the side the list uses as it finds it
    /// from the other, if a list submitted earlier left it behind.
    fn prelude(
        &self,
        live_buffers: &mut crate::turbo::FastMap<usize, u32>,
        uploads: &[crate::texture::TextureUpload],
    ) -> Option<(ID3D12CommandList, Prelude)> {
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        const COMMON: u32 = 0;
        let host_state = |state: u32| D3D12_RESOURCE_STATES(state as i32);
        let upload_states: Vec<_> = uploads.iter()
            .map(|upload| host_state(upload.copy.state.load(Ordering::Relaxed)))
            .collect();
        let states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        // The copies (depth texture, twin, whether into the twin); the
        // sides are then as this list leaves them.
        let mut syncs = Vec::new();
        let twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        for u in twins.values() {
            let real = u.twin.behind.load(Ordering::Relaxed);
            let mut behind = [real & 1 != 0, real & 2 != 0];
            for side in [0, 1] {
                if u.needs[side] && behind[side] {
                    syncs.push((u.depth.clone(), u.twin.clone(), side == 1));
                    behind = [false; 2];
                }
            }
            let left = [0, 1].map(|side| u.behind[side].unwrap_or(behind[side]));
            let left = u32::from(left[0]) | (u32::from(left[1]) << 1);
            u.twin.behind.store(left, Ordering::Relaxed);
        }
        drop(twins);
        // A copy runs with its textures in the copy states: each moves
        // there from its real state, and from there to the state the list
        // starts with (back to its real state if the list does not use it).
        let mut to_copy = Vec::new();
        let mut barriers = Vec::new();
        let mut copying = (!syncs.is_empty()).then(crate::turbo::FastMap::default);
        for (depth, twin, colour) in &syncs {
            let (from, to) = if *colour {
                (depth, &twin.colour)
            } else {
                (&twin.colour, depth)
            };
            for (texture, state) in [(from, COPY_SOURCE), (to, COPY_DEST)] {
                let key = std::sync::Arc::as_ptr(texture) as usize;
                let real = texture.state.load(Ordering::Relaxed);
                if let Some(map) = copying.as_mut() {
                    map.insert(key, state);
                }
                if real != state {
                    to_copy.push(transition(
                        &texture.texture,
                        host_state(real),
                        host_state(state),
                    ));
                    if !states.contains_key(&key) {
                        barriers.push(transition(
                            &texture.texture,
                            host_state(state),
                            host_state(real),
                        ));
                    }
                }
            }
        }
        #[cfg(not(feature = "diagnostics"))]
        let mut recorded_moves = if dred_markers_on() {
            Vec::with_capacity(states.len())
        } else {
            Vec::new()
        };
        barriers.extend(states.iter().filter_map(|(key, (first, last, copy))| {
            let real = copy.state.swap(*last, Ordering::Relaxed);
            let real = copying
                .as_ref()
                .and_then(|map| map.get(key).copied())
                .unwrap_or(real);
            #[cfg(not(feature = "diagnostics"))]
            if dred_markers_on() {
                recorded_moves.push((*key, real, *first, *last));
            }
            (real != *first)
                .then(|| transition(&copy.texture, host_state(real), host_state(*first)))
        }));
        #[cfg(not(feature = "diagnostics"))]
        if dred_markers_on() {
            *self.prelude_moves.lock().unwrap_or_else(|e| e.into_inner()) = recorded_moves;
        }
        drop(states);
        {
            let buffers = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
            for (key, b, first, transitioned) in buffers.first_entries() {
                let real = live_buffers.get(&key).copied().unwrap_or(COMMON);
                // After this list closes, `HostList::close` leaves every buffer
                // in `BUFFER_READ` (`GENERIC_READ`), which implicitly decays to
                // `COMMON` at the end of `ExecuteCommandLists`.
                live_buffers.insert(key, BUFFER_READ);
                if real == first {
                    continue;
                }
                // A buffer starting in `COMMON` that is only read (`BUFFER_READ`)
                // with no intra-list transitions relies on D3D12 implicit
                // promotion with zero barrier overhead.
                if real == COMMON && !transitioned && first == BUFFER_READ {
                    continue;
                }
                barriers.push(transition(b, host_state(real), host_state(first)));
            }
        }
        if barriers.is_empty() && syncs.is_empty() && uploads.is_empty() {
            return None;
        }
        let prelude = take_prelude().unwrap_or_else(|| fail(format_args!("no host list for a state prelude")));
        let (allocator, list) = &prelude;
        // SAFETY: the prelude is not executing (either retired or freshly made);
        // the textures are live.
        let recorded = unsafe {
            allocator.Reset().and_then(|()| {
                list.Reset(allocator, None)?;
                Self::record_texture_uploads(list, uploads, &upload_states);
                if !to_copy.is_empty() {
                    list.ResourceBarrier(&to_copy);
                }
                for (depth, twin, colour) in &syncs {
                    record_twin_copy(list, &depth.texture, twin, *colour);
                }
                if !barriers.is_empty() {
                    list.ResourceBarrier(&barriers);
                }
                list.Close()
            })
        };
        if let Err(e) = recorded {
            fail(format_args!("a host state prelude did not record ({e})"));
        }
        Some((list.clone().into(), prelude))
    }

    fn upload_prelude(
        uploads: &[crate::texture::TextureUpload],
    ) -> Option<(ID3D12CommandList, Prelude)> {
        if uploads.is_empty() {
            return None;
        }
        let host_state = |state: u32| D3D12_RESOURCE_STATES(state as i32);
        let upload_states: Vec<_> = uploads
            .iter()
            .map(|upload| host_state(upload.copy.state.load(Ordering::Relaxed)))
            .collect();
        let prelude =
            take_prelude().unwrap_or_else(|| fail(format_args!("no host list for a texture upload prelude")));
        let (allocator, list) = &prelude;
        // SAFETY: the prelude is not executing; all uploaded textures are live.
        let recorded = unsafe {
            allocator.Reset().and_then(|()| {
                list.Reset(allocator, None)?;
                Self::record_texture_uploads(list, uploads, &upload_states);
                list.Close()
            })
        };
        if let Err(e) = recorded {
            fail(format_args!("a host texture upload prelude did not record ({e})"));
        }
        Some((list.clone().into(), prelude))
    }

    /// Batches texture upload transitions into ONE `-> COPY_DEST` barrier slice
    /// before copies and ONE `COPY_DEST -> real` barrier slice after copies
    /// (splitting into sub-batches only if the same texture appears twice).
    fn record_texture_uploads(
        list: &ID3D12GraphicsCommandList,
        uploads: &[crate::texture::TextureUpload],
        upload_states: &[D3D12_RESOURCE_STATES],
    ) {
        if uploads.is_empty() {
            return;
        }
        let mut start = 0usize;
        let mut seen: crate::turbo::FastSet<usize> = crate::turbo::FastSet::default();
        while start < uploads.len() {
            seen.clear();
            let mut end = start;
            while end < uploads.len() {
                let raw = uploads[end].copy.texture.as_raw() as usize;
                if !seen.insert(raw) {
                    break;
                }
                end += 1;
            }
            Self::record_texture_upload_batch(list, &uploads[start..end], &upload_states[start..end]);
            start = end;
        }
    }

    fn record_texture_upload_batch(
        list: &ID3D12GraphicsCommandList,
        uploads: &[crate::texture::TextureUpload],
        upload_states: &[D3D12_RESOURCE_STATES],
    ) {
        let mut cur_states: Vec<D3D12_RESOURCE_STATES> = upload_states.to_vec();
        let mut alias_barriers: Vec<D3D12_RESOURCE_BARRIER> = Vec::new();
        let mut discard_targets: Vec<(usize, D3D12_RESOURCE_STATES)> = Vec::new();
        for (i, upload) in uploads.iter().enumerate() {
            if upload.copy.needs_init.swap(false, Ordering::AcqRel) {
                let texture = &upload.copy.texture;
                alias_barriers.push(D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                            pResourceBefore: std::mem::ManuallyDrop::new(None),
                            // SAFETY: borrowed pointer the barrier never releases.
                            pResourceAfter: std::mem::ManuallyDrop::new(unsafe {
                                std::mem::transmute_copy(texture)
                            }),
                        }),
                    },
                });
                if upload.partial() {
                    // SAFETY: a live texture.
                    let flags = unsafe { texture.GetDesc() }.Flags;
                    let writable = if flags.contains(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) {
                        Some(D3D12_RESOURCE_STATE_RENDER_TARGET)
                    } else if flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) {
                        Some(D3D12_RESOURCE_STATE_DEPTH_WRITE)
                    } else {
                        None
                    };
                    if let Some(writable) = writable {
                        discard_targets.push((i, writable));
                    }
                }
            }
        }
        // SAFETY: open prelude list; all uploaded textures are distinct in this batch and live.
        unsafe {
            if discard_targets.is_empty() {
                let to_copy_dest_iter = uploads
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| cur_states[i] != D3D12_RESOURCE_STATE_COPY_DEST)
                    .map(|(i, upload)| {
                        transition(
                            &upload.copy.texture,
                            cur_states[i],
                            D3D12_RESOURCE_STATE_COPY_DEST,
                        )
                    });
                if alias_barriers.is_empty() {
                    let to_copy_dest: Vec<D3D12_RESOURCE_BARRIER> = to_copy_dest_iter.collect();
                    if !to_copy_dest.is_empty() {
                        list.ResourceBarrier(&to_copy_dest);
                    }
                } else {
                    alias_barriers.extend(to_copy_dest_iter);
                    list.ResourceBarrier(&alias_barriers);
                }
            } else {
                if !alias_barriers.is_empty() {
                    list.ResourceBarrier(&alias_barriers);
                }
                let mut to_writable = Vec::with_capacity(discard_targets.len());
                for &(i, writable) in &discard_targets {
                    if cur_states[i] != writable {
                        to_writable.push(transition(&uploads[i].copy.texture, cur_states[i], writable));
                        cur_states[i] = writable;
                    }
                }
                if !to_writable.is_empty() {
                    list.ResourceBarrier(&to_writable);
                }
                for &(i, _) in &discard_targets {
                    list.DiscardResource(&uploads[i].copy.texture, None);
                }
                let to_copy_dest: Vec<D3D12_RESOURCE_BARRIER> = uploads
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| cur_states[i] != D3D12_RESOURCE_STATE_COPY_DEST)
                    .map(|(i, upload)| {
                        transition(
                            &upload.copy.texture,
                            cur_states[i],
                            D3D12_RESOURCE_STATE_COPY_DEST,
                        )
                    })
                    .collect();
                if !to_copy_dest.is_empty() {
                    list.ResourceBarrier(&to_copy_dest);
                }
            }
            for upload in uploads {
                upload.record(list);
            }
            let to_real: Vec<D3D12_RESOURCE_BARRIER> = uploads
                .iter()
                .zip(upload_states.iter().copied())
                .filter(|&(_, real)| real != D3D12_RESOURCE_STATE_COPY_DEST)
                .map(|(upload, real)| {
                    transition(
                        &upload.copy.texture,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        real,
                    )
                })
                .collect();
            if !to_real.is_empty() {
                list.ResourceBarrier(&to_real);
            }
        }
    }

    /// Notes what the command about to be recorded does, as a marker
    /// command whose text the list keeps (diagnostics, with device-removed
    /// data on): the report pairs the breadcrumbs' marker commands with the
    /// texts in order and names the commands a fault stopped among.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_op(&self, what: impl FnOnce() -> String) {
        self.note(what, None);
    }

    /// As [`HostList::note_op`], for a copy that reads the host GPU range
    /// `(address, bytes)`: the report places the faulting address in it.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_read(&self, what: impl FnOnce() -> String, range: (u64, u64)) {
        self.note(what, Some(range));
    }

    #[cfg(feature = "diagnostics")]
    fn note(&self, what: impl FnOnce() -> String, range: Option<(u64, u64)>) {
        if !dred_on() {
            crate::capture::op(std::ptr::from_ref(self) as usize, what);
            return;
        }
        {
            let started = std::time::Instant::now();
            let at = self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32;
            if let Some((heap, _)) = self.stamps() && at < STAMPS - 1 {
                // SAFETY: an open list and our query heap.
                unsafe { self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, at) };
            }
            let what = what();
            crate::capture::op(std::ptr::from_ref(self) as usize, || what.clone());
            let text: Vec<u16> = what.encode_utf16().chain([0]).collect();
            const UNICODE: u32 = 0;
            // SAFETY: an open list; the marker is copied when recorded.
            unsafe {
                self.list.SetMarker(UNICODE, Some(text.as_ptr().cast()), 2 * text.len() as u32)
            };
            if let Some(ext) = host().and_then(|h| h.intel_ext())
                && ext.breadcrumbs_enabled()
            {
                ext.set_event_marker(&self.list, crate::igdext::INTC_EVENT_MARKER, &what);
            }
            self.notes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((what, range));
            crate::copystat::add(crate::copystat::C::NoteNs, started.elapsed().as_nanos() as u64);
        }
    }

    fn prof_stamps_pair(&self) -> Option<&(ID3D12QueryHeap, ID3D12Resource)> {
        self.prof_stamps
            .get_or_init(|| {
                let device = &host()?.device;
                let mut heap: Option<ID3D12QueryHeap> = None;
                let mut back: Option<ID3D12Resource> = None;
                let readback = D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_READBACK,
                    ..Default::default()
                };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: u64::from(PROF_STAMPS) * 8,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                // SAFETY: plain query heap + readback buffer creation.
                unsafe {
                    device
                        .CreateQueryHeap(
                            &D3D12_QUERY_HEAP_DESC {
                                Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                                Count: u32::from(PROF_STAMPS),
                                NodeMask: 0,
                            },
                            &mut heap,
                        )
                        .ok()?;
                    device
                        .CreateCommittedResource(
                            &readback,
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut back,
                        )
                        .ok()?;
                }
                Some((heap?, back?))
            })
            .as_ref()
    }

    /// Emits a start `EndQuery(TIMESTAMP)` on sampled/profiled frames with zero
    /// string allocations; returns `(start_slot, end_slot, key)` to pass to [`Self::prof_gpu_end`].
    pub(crate) fn prof_gpu_begin(
        &self,
        key: crate::profiler::GpuOpKey,
    ) -> Option<(u16, u16, crate::profiler::GpuOpKey)> {
        if !crate::profiler::gpu_sample_active() {
            return None;
        }
        let (heap, _) = self.prof_stamps_pair()?;
        let start = {
            let mut g = self.prof_events.lock().unwrap_or_else(|e| e.into_inner());
            if g.next_slot.saturating_add(2) > PROF_STAMPS {
                return None;
            }
            if g.next_slot == 0 {
                g.frame = crate::frame::current();
            }
            let s = g.next_slot;
            g.next_slot = s + 2;
            s
        };
        // SAFETY: an open list and valid query slot.
        unsafe { self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, u32::from(start)) };
        Some((start, start + 1, key))
    }

    pub(crate) fn prof_gpu_end(&self, token: Option<(u16, u16, crate::profiler::GpuOpKey)>) {
        let Some((s, e, key)) = token else {
            return;
        };
        let Some((heap, _)) = self.prof_stamps.get().and_then(Option::as_ref) else {
            return;
        };
        // SAFETY: an open list and valid query slot.
        unsafe { self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, u32::from(e)) };
        self.prof_events
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entries
            .push((s, e, key));
    }

    fn harvest_prof_stamps(&self) {
        let (sample_frame, count, entries) = {
            let mut g = self.prof_events.lock().unwrap_or_else(|e| e.into_inner());
            let count = g.next_slot;
            g.next_slot = 0;
            (g.frame, count, std::mem::take(&mut g.entries))
        };
        if entries.is_empty() || count == 0 {
            return;
        }
        let Some((_, back)) = self.prof_stamps.get().and_then(Option::as_ref) else {
            return;
        };
        let frequency = host().map_or(100_000_000, Host::timestamp_frequency);
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE {
            Begin: 0,
            End: usize::from(count) * 8,
        };
        // SAFETY: finished/dropped list whose resolved timestamp range is read-only here.
        let results: Vec<(crate::profiler::GpuOpKey, u64)> = unsafe {
            if back.Map(0, Some(&range), Some(&mut data)).is_err() {
                return;
            }
            let stamps = std::slice::from_raw_parts(data.cast::<u64>(), usize::from(count));
            let out = entries
                .into_iter()
                .filter_map(|(s, e, key)| {
                    let t0 = *stamps.get(usize::from(s))?;
                    let t1 = *stamps.get(usize::from(e))?;
                    let ticks = t1.saturating_sub(t0);
                    let ns = ((u128::from(ticks) * 1_000_000_000) / u128::from(frequency)) as u64;
                    Some((key, ns))
                })
                .collect();
            back.Unmap(0, None);
            out
        };
        crate::profiler::record_gpu_events(sample_frame, &results);
    }

    #[cfg(not(feature = "diagnostics"))]
    fn live_bc(&self) -> Option<&LiveBreadcrumb> {
        self.live_bc
            .get_or_init(|| LiveBreadcrumb::create(&host()?.device, &self.list))
            .as_ref()
    }

    /// Lightweight release-build DRED breadcrumb marker (`VICTORY_DRED_MARKERS`):
    /// emits a `SetMarker` and a `WriteBufferImmediate` (`MARKER_IN`/`MARKER_OUT`)
    /// right before a draw/dispatch/indirect command so both DRED and the 18 s
    /// live pre-watchdog dump name the exact hanging command. No-op in `diagnostics`
    /// builds (`note_op` already emits `SetMarker`).
    #[cfg(not(feature = "diagnostics"))]
    pub(crate) fn note_dred(&self, what: impl FnOnce() -> String) {
        if !dred_markers_on() {
            return;
        }
        let what = what();
        let text: Vec<u16> = what.encode_utf16().chain([0]).collect();
        const UNICODE: u32 = 0;
        // SAFETY: an open list; the marker bytes are copied during recording.
        unsafe {
            self.list
                .SetMarker(UNICODE, Some(text.as_ptr().cast()), 2 * text.len() as u32);
        }
        let seq = {
            let mut m = self.dred_markers.lock().unwrap_or_else(|e| e.into_inner());
            m.push(what);
            m.len() as u32
        };
        if let Some(bc) = self.live_bc() {
            if seq == 1 {
                let cur_gen = self.bc_gen.load(Ordering::Relaxed);
                let params = [
                    D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
                        Dest: bc.gpu_va + 8,
                        Value: cur_gen,
                    },
                    D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
                        Dest: bc.gpu_va,
                        Value: 1,
                    },
                    D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
                        Dest: bc.gpu_va + 4,
                        Value: 0,
                    },
                ];
                let modes = [
                    D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_IN,
                    D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_IN,
                    D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT,
                ];
                bc.write(&params, &modes);
            } else {
                let params = [
                    D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
                        Dest: bc.gpu_va,
                        Value: seq,
                    },
                    D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
                        Dest: bc.gpu_va + 4,
                        Value: seq - 1,
                    },
                ];
                let modes = [
                    D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_IN,
                    D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT,
                ];
                bc.write(&params, &modes);
            }
        }
    }

    /// Records an immediate bottom-of-pipe (`MARKER_OUT`) completion stamp for
    /// the most recent [`HostList::note_dred`] command (e.g. right after
    /// `DispatchMesh`) so `live_bc.finished` proves whether that command itself
    /// completed before any subsequent `prepare()` barriers or texture copies.
    #[cfg(not(feature = "diagnostics"))]
    pub(crate) fn note_dred_done(&self) {
        if !dred_markers_on() {
            return;
        }
        let seq = self
            .dred_markers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len() as u32;
        if seq == 0 {
            return;
        }
        if let Some(bc) = self.live_bc() {
            let params = [D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
                Dest: bc.gpu_va + 4,
                Value: seq,
            }];
            let modes = [D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT];
            bc.write(&params, &modes);
        }
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_dred(&self, _what: impl FnOnce() -> String) {}

    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_dred_done(&self) {}

    /// Whether nothing recorded since the list was opened does any work:
    /// no draw or dispatch (the first keeps its pipeline), no copy, clear,
    /// upload or resolve (they defer a step or move a texture's state), no
    /// bottom-of-pipe write. State set on the list does not count.
    pub(crate) fn untouched(&self) -> bool {
        {
            let deferred = self.deferred();
            if !(deferred.copies.is_empty()
                && deferred.uploads.is_empty()
                && deferred.kept.is_empty()
                && deferred.textures.is_empty()
                && deferred.writes.is_empty()
                && deferred.backs.is_empty()
                && deferred.back_wanted.is_empty()
                && deferred.texture_backs.is_empty())
            {
                return false;
            }
        }
        !self.render_pass_open.load(Ordering::Acquire)
            && !self.has_pending_clears.load(Ordering::Acquire)
            && !self.has_pending_buffer_barriers.load(Ordering::Acquire)
            && self.states.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
            && self.twins.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Notes a pipeline the list binds.
    pub(crate) fn used_pipeline(&self, name: &str) {
        let mut pipelines = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        if !pipelines.contains(name) {
            pipelines.insert(name.to_owned());
        }
        drop(pipelines);
        self.record_op(ListOp::pipeline(name));
    }

    /// Appends a compact GPU command record to the list's 32-entry ring buffer
    /// (zero heap allocations; only formatted on 18 s hang / device removal).
    pub(crate) fn record_op(&self, op: ListOp) {
        self.ops.lock().unwrap_or_else(|e| e.into_inner()).push(op);
    }

    fn deferred(&self) -> std::sync::MutexGuard<'_, Deferred> {
        self.deferred.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Copies `len` bytes from `src` to `dst` when the list is submitted.
    pub(crate) fn defer_copy(&self, dst: *mut u8, src: *const u8, len: usize) {
        let mut deferred = self.deferred();
        COPIES_JOINED[0].fetch_add(1, Ordering::Relaxed);
        // A copy that goes on where the one recorded just before it ended,
        // source and destination both: with `join_copies` the two are one
        // step.
        if let Some(Step::Copy(d, s, n)) = deferred.copies.last_mut()
            && continues((*d, *s, *n), (dst as usize, src as usize, len))
        {
            COPIES_JOINED[1].fetch_add(1, Ordering::Relaxed);
            if join_copies() {
                *n += len;
                return;
            }
        }
        deferred
            .copies
            .push(Step::Copy(dst as usize, src as usize, len));
        deferred.refreshed.clear();
    }

    /// Resolves `dst..dst+len` back to its owning GPU-writable scratch or upload
    /// buffer so `host/card_steps.rs` can fill it via `CopyBufferRegion` on the
    /// GPU when `src` overlaps `LINE.written`.
    fn find_fill_target(&self, dst: usize, len: usize, deferred: &Deferred) -> Option<card_steps::FillTo> {
        let end = dst.checked_add(len)?;
        {
            let s = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((chunk, size)) = s.chunks.get(s.current)
                && chunk.gpu_writable
            {
                let base = chunk.buffer.as_write_only_ptr() as usize;
                if dst >= base && end <= base.saturating_add(*size as usize) {
                    return Some(card_steps::FillTo::BufferAt(
                        chunk.buffer.resource().clone(),
                        (dst - base) as u64,
                    ));
                }
            }
            for (chunk, size) in s.chunks.iter().rev() {
                if !chunk.gpu_writable {
                    continue;
                }
                let base = chunk.buffer.as_write_only_ptr() as usize;
                if dst >= base && end <= base.saturating_add(*size as usize) {
                    return Some(card_steps::FillTo::BufferAt(
                        chunk.buffer.resource().clone(),
                        (dst - base) as u64,
                    ));
                }
            }
        }
        for u in deferred.uploads.iter().rev() {
            if u.shared && dst >= u.data && end <= u.data.saturating_add(u.size as usize) {
                return Some(card_steps::FillTo::BufferAt(
                    u.buffer.clone(),
                    (dst - u.data) as u64,
                ));
            }
        }
        None
    }

    /// Copies `len` bytes of title memory at `src` into the list's upload
    /// memory at `dst` when the list is submitted.
    pub(crate) fn defer_fill(&self, dst: *mut u8, src: *const u8, len: usize) {
        let mut deferred = self.deferred();
        let to = if card_steps::stage() > 0 && len > 0 {
            self.find_fill_target(dst as usize, len, &deferred)
        } else {
            None
        };
        deferred
            .copies
            .push(Step::Fill(dst as usize, src as usize, len, to));
    }

    /// Brings `[address, address + len)` of a buffer's host copy up to date
    /// when the list is submitted (once per range until a title copy
    /// intervenes), keeping the copy alive until the list is reset.
    pub(crate) fn defer_refresh(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        place::note_shadow(shadow, false);
        let mut deferred = self.deferred();
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        let epoch = deferred.refresh_epoch.get(&key).copied().unwrap_or(0);
        if deferred.refreshed.insert((key, address, len, epoch)) {
            if refresh_coalesce()
                && let Some(Step::Refresh(last, at, bytes)) = deferred.copies.last_mut()
                && std::sync::Arc::ptr_eq(last, shadow)
                && let Some((from, to)) = coalesced((*at, *bytes), (address, len))
            {
                (*at, *bytes) = (from, to);
            } else {
                deferred
                    .copies
                    .push(Step::Refresh(shadow.clone(), address, len));
            }
        }
    }

    /// Shaders of the list write `[address, address + len)` of a buffer's
    /// host copy: copied back into title memory once the list has run, unless
    /// `VICTORY_WC_NO_BACK=1` keeps write-combined writes on the card.
    pub(crate) fn defer_gpu_write(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
        origin: WriteOrigin,
    ) {
        place::note_shadow(shadow, true);
        let skipped = crate::wc::skip_back(address, len, shadow.carded(), shadow.watched_known());
        let mut deferred = self.deferred();
        *deferred.refresh_epoch.entry(std::sync::Arc::as_ptr(shadow) as usize).or_default() += 1;
        if skipped.is_empty() {
            deferred.copies.push(Step::GpuWrite(shadow.clone(), address, len, origin));
            return;
        }
        let end = address + len;
        let mut at = address;
        for &(from, to) in skipped.iter().chain(std::iter::once(&(end, end))) {
            if at < from {
                deferred.copies.push(Step::GpuWrite(shadow.clone(), at, from - at, origin));
            }
            at = to;
        }
        deferred.copies.push(Step::CardOwns(shadow.clone(), skipped));
    }

    /// A read back: once the list has run, `rows` rows of `row` bytes go
    /// from `buffer` (rows 256-byte pitched, see `PlacedFootprint::host_rows`)
    /// to title memory at `dst`, pitched `pitch`. The buffer lives until
    /// the list is reset.
    pub(crate) fn defer_read_back(&self, buffer: ID3D12Resource, dst: *mut u8, [row, rows, pitch]: [usize; 3]) {
        self.deferred().backs.push((buffer, dst as usize, [row, rows, pitch]));
    }

    /// Stores `what` (`bytes` of it) at `dst` once the list has run.
    pub(crate) fn defer_write(&self, dst: *mut u8, what: crate::queue::Written, bytes: usize) {
        self.deferred().writes.push((dst as usize, what, bytes));
    }

    /// A mapped upload buffer of `size` bytes, reused from the size-bucketed
    /// [`UPLOAD_POOL`] when available and returned after the list completes.
    pub(crate) fn upload(&self, host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        let shared = card_steps::stage() > 0;
        let (buffer, data, alloc) = take_upload(host, size, shared)?;
        self.deferred()
            .hold_upload(buffer.clone(), data, alloc, shared, true);
        Some((buffer, data))
    }

    /// `len` bytes of upload memory (256-byte aligned) until the list is
    /// reset: the host GPU address and the CPU pointer.
    pub(crate) fn scratch(&self, len: u64) -> Option<(u64, *mut u8)> {
        self.scratch_with_wait(len, None)
    }

    pub(crate) fn scratch_with_wait(
        &self,
        len: u64,
        wait: Option<&mut std::time::Duration>,
    ) -> Option<(u64, *mut u8)> {
        let host = host()?;
        let started = wait.as_ref().map(|_| std::time::Instant::now());
        let mut s = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        if let (Some(wait), Some(started)) = (wait, started) {
            *wait += started.elapsed();
        }
        let len = len.max(1).next_multiple_of(256);
        if len > SCRATCH_CHUNK {
            let shared = card_steps::stage() > 0;
            let (buffer, data, alloc) = take_upload(host, len, shared)?;
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            self.deferred()
                .hold_upload(buffer, data, alloc, shared, true);
            return Some((gpu, data));
        }
        // The chunk in use while `len` fits in what is left of it, else the
        // next one (a list's first chunk may be a small one).
        while s.current < s.chunks.len() && s.used + len > s.chunks[s.current].1 {
            (s.current, s.used) = (s.current + 1, 0);
        }
        if s.current == s.chunks.len() {
            let size = if scratch_pool() && s.chunks.is_empty() && len <= SCRATCH_FIRST {
                SCRATCH_FIRST
            } else {
                SCRATCH_CHUNK
            };
            let chunk = take_chunk(host, size)?;
            s.chunks.push((chunk, size));
            s.used = 0;
        }
        let at = s.used;
        s.used += len;
        let chunk = &s.chunks[s.current].0;
        // SAFETY: `at + len <= chunk.buffer.len()` inside write-only mapped chunk.
        let ptr = unsafe { chunk.buffer.as_write_only_ptr().add(at as usize) };
        Some((chunk.buffer.gpu_va() + at, ptr))
    }

    /// [`HostList::scratch`] returning the backing buffer, offset in it, and
    /// write-only CPU pointer (used by `host/place.rs`).
    fn scratch_at(&self, len: u64) -> Option<(ID3D12Resource, u64, *mut u8)> {
        let host = host()?;
        let mut s = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let len = len.max(1).next_multiple_of(256);
        if len > SCRATCH_CHUNK {
            let shared = card_steps::stage() > 0;
            let (buffer, data, alloc) = take_upload(host, len, shared)?;
            self.deferred()
                .hold_upload(buffer.clone(), data, alloc, shared, true);
            return Some((buffer, 0, data));
        }
        while s.current < s.chunks.len() && s.used + len > s.chunks[s.current].1 {
            (s.current, s.used) = (s.current + 1, 0);
        }
        if s.current == s.chunks.len() {
            let size = if scratch_pool() && s.chunks.is_empty() && len <= SCRATCH_FIRST {
                SCRATCH_FIRST
            } else {
                SCRATCH_CHUNK
            };
            let chunk = take_chunk(host, size)?;
            s.chunks.push((chunk, size));
            s.used = 0;
        }
        let at = s.used;
        s.used += len;
        let chunk = &s.chunks[s.current].0;
        // SAFETY: `at + len <= chunk.buffer.len()` inside write-only mapped chunk.
        let ptr = unsafe { chunk.buffer.as_write_only_ptr().add(at as usize) };
        Some((chunk.buffer.resource().clone(), at, ptr))
    }

    /// The bytes of scratch chunks the list holds now (after a reset:
    /// none while lists share their chunks).
    pub(crate) fn scratch_kept(&self) -> u64 {
        let scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        scratch.chunks.iter().map(|c| c.1).sum()
    }

    /// The host address of the list's indirect-work budget, zeroed at each
    /// submission of the list from the first use after a reset on.
    pub(crate) fn budget(&self) -> Option<u64> {
        let budget = self
            .budget
            .get_or_init(|| {
                if let Some(budget) = IDLE_BUDGETS.lock().unwrap_or_else(|e| e.into_inner()).pop() {
                    return Some(budget);
                }
                let (b, d) = host()?.shared_buffer(256)?;
                // SAFETY: the mapping and GPU address live as long as the owned buffer.
                Some(IndirectBudget { gpu: unsafe { b.GetGPUVirtualAddress() }, data: d as usize, _buffer: b })
            })
            .as_ref()?;
        let mut deferred = self.deferred();
        if !deferred.budget_zeroed {
            deferred.budget_zeroed = true;
            let at = budget.data;
            // SAFETY: the list's own mapped words, written before it runs.
            // The words after the budget hold what the clamp noted about the
            // list's last run (mesh dispatches: the largest group count
            // asked for, the groups asked in all): taken, then zeroed.
            deferred.copies.push(Step::Host(Box::new(move || unsafe {
                let words = at as *mut u32;
                let (largest, all) = (words.add(1).read_volatile(), words.add(2).read_volatile());
                MESH_GROUPS[0].fetch_max(u64::from(largest), Ordering::Relaxed);
                MESH_GROUPS[1].fetch_add(u64::from(all), Ordering::Relaxed);
                for k in 0..3 {
                    words.add(k).write_volatile(0);
                }
            })));
        }
        Some(budget.gpu)
    }

    pub(crate) fn recycle_indirect_landed(&mut self) {
        self.compaction.get_mut().unwrap_or_else(|e| e.into_inner()).recycle_landed();
        if let Some(Some(budget)) = self.budget.take() {
            let mut spare = IDLE_BUDGETS.lock().unwrap_or_else(|e| e.into_inner());
            if spare.len() < 256 {
                spare.push(budget);
            }
        }
    }

    pub(crate) fn trim_indirect_scratch(&self) {
        let critical = crate::residency::vram_critical();
        let dropped = {
            let mut slot = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner());
            let evict = slot.as_ref().is_some_and(|(_, cap)| {
                if critical {
                    *cap >= (256 << 10)
                } else {
                    *cap > (512 << 10)
                }
            });
            if evict { slot.take() } else { None }
        };
        drop(dropped);
    }

    /// A device-local unordered-access buffer of at least `size` bytes for
    /// clamped indirect arguments, reused across executions and resets of the
    /// list. Smaller buffers replaced mid-list stay alive until
    /// [`HostList::reset`].
    pub(crate) fn indirect_scratch(&self, size: u64) -> Option<ID3D12Resource> {
        let needed = size.max(64 << 10);
        let mut slot = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((buffer, cap)) = &*slot
            && *cap >= needed
        {
            return Some(buffer.clone());
        }
        let prev = slot.as_ref().map_or(0, |(_, cap)| *cap);
        let alloc = prev
            .saturating_mul(2)
            .max(needed)
            .next_multiple_of(64 << 10);
        let buffer = host()?.uav_buffer(alloc)?;
        name(&buffer, || format!("indirect arguments {alloc:#x}"));
        let old = slot.replace((buffer.clone(), alloc));
        drop(slot);
        if let Some((old_buf, _)) = old {
            self.keep(&old_buf);
        }
        Some(buffer)
    }

    /// Keeps `object` alive until the list is reset (deduplicated per list).
    pub(crate) fn keep(&self, object: &(impl Interface + Send)) {
        let raw = object.as_raw() as usize;
        let mut deferred = self.deferred();
        if deferred.kept_ptrs.contains(&raw) {
            return;
        }
        if let Ok(object) = object.cast::<windows::core::IUnknown>() {
            deferred.kept_ptrs.insert(raw);
            deferred.kept.push(HeldD3d12(object));
        }
    }

    /// Keeps a batch of resources alive under one lock acquisition (deduplicated per list).
    pub(crate) fn keep_batch(&self, resources: &mut Vec<ID3D12Resource>) {
        if resources.is_empty() {
            return;
        }
        let mut deferred = self.deferred();
        for resource in resources.drain(..) {
            let raw = resource.as_raw() as usize;
            if !deferred.kept_ptrs.contains(&raw)
                && let Ok(object) = resource.cast::<windows::core::IUnknown>()
            {
                deferred.kept_ptrs.insert(raw);
                deferred.kept.push(HeldD3d12(object));
            }
        }
    }

    #[cfg(feature = "xess")]
    pub(crate) fn keep_xess_generation(&self, generation: std::sync::Arc<crate::xess::sr::XeSSGeneration>) {
        let mut deferred = self.deferred();
        if !deferred.xess_generations.iter().any(|held| std::sync::Arc::ptr_eq(held, &generation)) {
            deferred.xess_generations.push(generation);
        }
    }

    /// Drops kept COM references after all submissions using this list have
    /// settled (e.g. releasing swap-chain back buffers before `ResizeBuffers`).
    pub(crate) fn clear_kept(&self) {
        let mut deferred = self.deferred();
        deferred.kept.clear();
        deferred.kept_ptrs.clear();
    }

    /// Whether this is the first time since the reset that the list asks
    /// about `key` (a texture to bring up to date).
    pub(crate) fn first_use(&self, key: usize) -> bool {
        self.deferred().textures.insert(key)
    }

    /// Runs `work` when the list is submitted, in order with its copies.
    /// `work` may write title memory (refreshes after it copy again).
    pub(crate) fn defer(&self, work: impl Fn() + Send + 'static) {
        self.deferred().copies.push(Step::Run(Box::new(work)));
        self.deferred().refreshed.clear();
    }

    /// As [`HostList::defer`], for work that writes only host memory.
    pub(crate) fn defer_host(&self, work: impl Fn() + Send + 'static) {
        self.deferred().copies.push(Step::Host(Box::new(work)));
    }

    /// Brings a texture's staging buffer up to date when the list is
    /// submitted, keeping it alive until the list is reset.
    pub(crate) fn defer_texture(
        &self,
        staging: std::sync::Arc<crate::texture::Staging>,
        copy: std::sync::Arc<crate::resource::HostTexture>,
    ) {
        self.deferred().copies.push(Step::Texture(staging, copy));
    }

    pub(crate) fn needs_texture_upload(&self, texture: &ID3D12Resource, first: u32) -> bool {
        self.deferred().texture_mips.get(&(texture.as_raw() as usize))
            .is_none_or(|&recorded| first < recorded)
    }

    pub(crate) fn note_texture_upload(&self, texture: &ID3D12Resource, first: u32) {
        self.deferred().texture_mips.insert(texture.as_raw() as usize, first);
    }

    pub(crate) fn has_texture_upload(&self, texture: &ID3D12Resource) -> bool {
        self.deferred()
            .texture_mips
            .contains_key(&(texture.as_raw() as usize))
    }

    /// Notes an in-list GPU texture write (`alias`, movie plane, GPU copy) so
    /// `copy` is marked GPU-ready up to `first` once this submission finishes.
    pub(crate) fn note_direct_texture_upload(
        &self,
        copy: std::sync::Arc<crate::resource::HostTexture>,
        first: u32,
    ) {
        let mut deferred = self.deferred();
        let ptr = copy.texture.as_raw() as usize;
        deferred
            .texture_mips
            .entry(ptr)
            .and_modify(|recorded| *recorded = (*recorded).min(first))
            .or_insert(first);
        deferred.direct_uploads.push((copy, first));
    }

    pub(crate) fn defer_card_tile_write(
        &self,
        copy: std::sync::Arc<crate::resource::HostTexture>,
        levels: u32,
        fresh: u32,
        memory: u64,
    ) {
        self.deferred().card_tile_writes.push(CardTileWrite {
            copy,
            levels,
            fresh,
            memory,
            ran: false,
        });
    }

    /// Defers mirroring bindless slot `index` until this list's submission
    /// completes its GPU texture uploads.
    pub(crate) fn defer_texture_mirror(
        &self,
        heap: std::sync::Arc<crate::descriptor::HeapBacking>,
        index: u32,
        handle: u64,
        words: [u32; 3],
        copy: std::sync::Arc<crate::resource::HostTexture>,
    ) {
        let key = u64::from(words[2]) << 32 | u64::from(words[1]);
        if let Some(host) = heap.host() {
            host.mark_pending_publish(index, key);
        }
        self.deferred().pending_mirrors.push(PendingTextureMirror {
            heap,
            index,
            handle,
            words,
            copy,
        });
    }

    /// Allocates a dedicated per-list upload chunk for a CPU-written linear
    /// video plane, owned exclusively until the list resets after GPU execution.
    pub(crate) fn plane_upload(
        &self,
        size: u64,
        read: (usize, usize),
        fill: impl Fn(usize) + Send + 'static,
    ) -> Option<ID3D12Resource> {
        let chunk = take_chunk(host()?, size)?;
        let source = chunk.buffer.resource().clone();
        let destination = chunk.buffer.as_write_only_ptr() as usize;
        let mut deferred = self.deferred();
        deferred.plane_uploads.push((chunk, size));
        deferred.copies.push(Step::Plane(read, Box::new(move || fill(destination))));
        Some(source)
    }

    /// Runs the list's submission-time steps; refreshes go into `batch`
    /// (the title's big buffers, a 174 MB one among them, are read by most
    /// lists of a submission, through many ranges). Steps where `taken(i)` is
    /// true were moved onto the GPU by `host/card_steps.rs` and are skipped.
    fn run_deferred(
        &self,
        batch: &mut Batch,
        taken: impl Fn(usize) -> bool,
        writes: &mut SubmissionWrites,
    ) -> Vec<crate::texture::TextureUpload> {
        #[cfg(feature = "diagnostics")]
        use crate::copystat::{C, add};
        let mut uploads = Vec::new();
        let deferred = self.deferred();
        for (i, step) in deferred.copies.iter().enumerate() {
            if taken(i) {
                continue;
            }
            let (copied, started) = match step {
                &Step::Copy(dst, src, len) => {
                    let started = std::time::Instant::now();
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Copies, 1);
                        add(C::CopyBytes, len as u64);
                    }
                    batch.title_written();
                    copy_mapped(dst as *mut u8, src as *const u8, len, true);
                    crate::wc::up(src, len as u64);
                    // With the submission's one asking: the journal learns it.
                    crate::watch::wrote(dst, len);
                    (len, started)
                }
                Step::Fill(dst, src, len, _) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Copies, 1);
                        add(C::CopyBytes, *len as u64);
                    }
                    batch.add_fill(*dst, *src, *len);
                    continue;
                }
                Step::Refresh(shadow, address, len) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Refreshes, 1);
                        add(C::RefreshBytes, *len as u64);
                    }
                    batch.add(shadow, *address, *len);
                    continue;
                }
                Step::Run(work) | Step::Host(work) => {
                    #[cfg(feature = "diagnostics")]
                    let started = std::time::Instant::now();
                    if matches!(step, Step::Run(_)) {
                        batch.title_written();
                    }
                    work();
                    // It wrote title memory, where is not known here: the
                    // submission's one asking ends, later refreshes ask anew.
                    if matches!(step, Step::Run(_)) {
                        crate::watch::ask_once_end();
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Runs, 1);
                        add(C::RunUs, started.elapsed().as_micros() as u64);
                    }
                    continue;
                }
                Step::GpuWrite(shadow, address, len, _) => {
                    writes.push(shadow, *address, *len);
                    // The shaders start from the title's data: this copy's
                    // pending refresh first. The other copies' wait for
                    // the next flush of all (flushing all of them at every
                    // range a dispatch writes made thousands of write-watch
                    // askings a frame).
                    batch.flush_one(shadow);
                    #[cfg(feature = "diagnostics")]
                    let snapshot = std::time::Instant::now();
                    shadow.writing(*address, *len);
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::GpuWrites, 1);
                        add(C::SnapshotUs, snapshot.elapsed().as_micros() as u64);
                    }
                    continue;
                }
                Step::CardOwns(shadow, ranges) => {
                    batch.flush_one(shadow);
                    for &(from, to) in ranges {
                        shadow.card_owns(from, to - from);
                    }
                    continue;
                }
                Step::Texture(staging, copy) => {
                    if batch.texture_due(staging) {
                        staging.refresh();
                    }
                    if let Some(upload) = staging.take_upload(copy) {
                        uploads.push(upload);
                    }
                    continue;
                }
                Step::Plane((_, len), fill) => {
                    let started = std::time::Instant::now();
                    fill();
                    let tex_us = started.elapsed().as_micros() as u64;
                    PREPARING[2].fetch_add(tex_us, Ordering::Relaxed);
                    PREPARING[3].fetch_add(*len as u64, Ordering::Relaxed);
                    crate::profiler::add(crate::profiler::Metric::CpuTexUs, tex_us);
                    crate::profiler::add(crate::profiler::Metric::CpuTexBytes, *len as u64);
                    continue;
                }
            };
            let copy_us = started.elapsed().as_micros() as u64;
            PREPARING[0].fetch_add(copy_us, Ordering::Relaxed);
            PREPARING[1].fetch_add(copied as u64, Ordering::Relaxed);
            crate::profiler::add(crate::profiler::Metric::CpuCopyUs, copy_us);
            crate::profiler::add(crate::profiler::Metric::CpuCopyBytes, copied as u64);
        }
        uploads
    }
}

/// Whether a submission's refreshes of host copies run on several threads,
/// a copy to a thread (`VICTORY_WIDE_REFRESH=1`; off by default).
///
/// A submission brings some sixty copies up to date, one after the other
/// on the submitting thread: for each, the pages the title wrote are asked
/// for and read through the kernel into the copy. That is the frame line's
/// "copies", 45-50 ms a frame, and the copies have nothing to do with one
/// another: each refresh writes its own copy and its own notes, and reads
/// title memory. With the switch the copies of a flush (four or more) are
/// spread over the threads kept for the snapshots (`crate::shadow::wide`).
/// The write-watch journal and the guards are behind their own locks, as
/// they are for the title's threads.
fn wide_refresh() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_REFRESH").is_some_and(|v| v == "1"))
}

/// A submission's pending refreshes, with touching ranges merged per buffer: done before a step that writes title memory or
/// gives a range to shaders, and before the lists run.
///
/// Also the textures brought up to date in the submission so far: most
/// lists of a world submission sample the same textures, and a texture in
/// physical-page memory is hashed whole each time it is checked. Checked
/// once, it is checked again only after a step that writes title memory.
type ShadowRefresh = (std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>);

#[derive(Default)]
struct Batch {
    refreshes: Vec<ShadowRefresh>,
    /// Where each copy (by address) is in `refreshes`: the list that makes
    /// the heap's buffers ready adds some 4,100 copies, and searching them
    /// for every refresh of a submission was tens of millions of
    /// comparisons a frame.
    index: crate::turbo::FastMap<usize, usize>,
    /// Staging buffers (by address) refreshed since the last title write.
    textures: crate::turbo::FastSet<usize>,
    /// Pending scratch upload fills `(dst, src, len)` batched before title writes / flush.
    fills: Vec<(usize, usize, usize)>,
    fill_bytes: usize,
}

impl Batch {
    #[inline]
    fn add_fill(&mut self, dst: usize, src: usize, len: usize) {
        if len != 0 {
            self.fills.push((dst, src, len));
            self.fill_bytes = self.fill_bytes.saturating_add(len);
        }
    }

    fn flush_fills(&mut self) {
        if self.fills.is_empty() {
            return;
        }
        let started = std::time::Instant::now();
        let total_bytes = self.fill_bytes;
        self.fill_bytes = 0;
        let fills = std::mem::take(&mut self.fills);
        if wide_refresh() && (total_bytes >= (256 << 10) || fills.len() >= 128) {
            let chunk_len = fills.len().div_ceil(4).max(32);
            let mut jobs: Vec<Box<dyn FnOnce() + Send>> = Vec::new();
            let mut iter = fills.into_iter();
            loop {
                let part: Vec<(usize, usize, usize)> = iter.by_ref().take(chunk_len).collect();
                if part.is_empty() {
                    break;
                }
                jobs.push(Box::new(move || {
                    for (dst, src, len) in part {
                        copy_mapped(dst as *mut u8, src as *const u8, len, false);
                        crate::wc::up(src, len as u64);
                    }
                }));
            }
            if jobs.len() > 1 {
                crate::shadow::wide_run(jobs);
            } else if let Some(job) = jobs.pop() {
                job();
            }
        } else {
            for (dst, src, len) in fills {
                copy_mapped(dst as *mut u8, src as *const u8, len, false);
                crate::wc::up(src, len as u64);
            }
        }
        let us = started.elapsed().as_micros() as u64;
        PREPARING[0].fetch_add(us, Ordering::Relaxed);
        PREPARING[1].fetch_add(total_bytes as u64, Ordering::Relaxed);
        crate::profiler::add(crate::profiler::Metric::CpuCopyUs, us);
        crate::profiler::add(crate::profiler::Metric::CpuCopyBytes, total_bytes as u64);
    }
    fn add(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) {
        let end = address + len;
        if address == end {
            return;
        }
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        let at = *self.index.entry(key).or_insert_with(|| {
            let at = self.refreshes.len();
            self.refreshes.push((shadow.clone(), Vec::new()));
            at
        });
        Self::add_range(&mut self.refreshes[at].1, address, end);
    }

    fn add_range(ranges: &mut Vec<(usize, usize)>, from: usize, to: usize) {
        let first = ranges.partition_point(|r| r.1 < from);
        let last = ranges.partition_point(|r| r.0 <= to);
        if first == last {
            ranges.insert(first, (from, to));
        } else {
            ranges[first] = (from.min(ranges[first].0), to.max(ranges[last - 1].1));
            ranges.drain(first + 1..last);
        }
    }

    /// For coalesced submissions (`VICTORY_JOIN_PARTS`): brings every copy's
    /// pre-write `Step::Refresh` spans across all joined parts up to date
    /// BEFORE any part's `Step::GpuWrite` marks ranges `pending` (otherwise a
    /// later part's refresh under an earlier part's declared write range would
    /// be skipped). Safe because [`joinable`] guarantees no joined part has a
    /// CPU-side `Step::Copy` or `Step::Run`.
    fn refresh_front_joined(&mut self, runs: &[&HostList], parts: &[usize]) {
        let mut given: crate::turbo::FastMap<usize, u32> = crate::turbo::FastMap::default();
        let mut part = 1u32;
        for (n, list) in runs.iter().enumerate() {
            if parts.contains(&n) {
                part += 1;
            }
            for step in &list.deferred().copies {
                match step {
                    Step::Refresh(shadow, address, len) => {
                        let key = std::sync::Arc::as_ptr(shadow) as usize;
                        if given.get(&key).copied() != Some(part) {
                            self.add(shadow, *address, *len);
                        }
                    }
                    Step::GpuWrite(shadow, ..) | Step::CardOwns(shadow, _) => {
                        given.insert(std::sync::Arc::as_ptr(shadow) as usize, part);
                    }
                    _ => {}
                }
            }
        }
        self.flush();
    }

    fn planned_refreshes(runs: &[&HostList]) -> Vec<ShadowRefresh> {
        let mut batch = Self::default();
        let mut refreshes = Vec::new();
        for list in runs {
            for step in &list.deferred().copies {
                match step {
                    Step::Refresh(shadow, address, len) => batch.add(shadow, *address, *len),
                    Step::GpuWrite(shadow, ..) | Step::CardOwns(shadow, _) => refreshes.extend(batch.take_one(shadow)),
                    Step::Copy(..) | Step::Run(_) => {
                        refreshes.append(&mut batch.refreshes);
                        batch.index.clear();
                    }
                    _ => {}
                }
            }
        }
        refreshes.append(&mut batch.refreshes);
        refreshes
    }

    fn watched_ranges(refreshes: &[ShadowRefresh]) -> Vec<(usize, usize)> {
        refreshes.iter().filter(|(shadow, _)| shadow.kernel_watched())
            .flat_map(|(_, ranges)| ranges.iter().copied())
            .collect()
    }

    fn take_one(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>) -> Option<ShadowRefresh> {
        let at = self.index.remove(&(std::sync::Arc::as_ptr(shadow) as usize))?;
        let refresh = self.refreshes.swap_remove(at);
        if let Some(moved) = self.refreshes.get(at) {
            self.index.insert(std::sync::Arc::as_ptr(&moved.0) as usize, at);
        }
        Some(refresh)
    }

    fn flush_one(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>) {
        if let Some((shadow, ranges)) = self.take_one(shadow) {
            Self::update_ranges(&shadow, ranges);
        }
    }

    fn update_ranges(shadow: &crate::shadow::Shadow, ranges: Vec<(usize, usize)>) {
        for (from, to) in ranges {
            Self::update(shadow, from, to);
        }
    }

    /// Brings `[from, to)` of a copy up to date, timed.
    fn update(shadow: &crate::shadow::Shadow, from: usize, to: usize) {
        let started = std::time::Instant::now();
        let copied = shadow.update(from, to - from);
        crate::wc::up(from, copied as u64);
        let us = started.elapsed().as_micros() as u64;
        #[cfg(feature = "diagnostics")]
        crate::copystat::range(from, to - from, us, 0);
        PREPARING[0].fetch_add(us, Ordering::Relaxed);
        PREPARING[1].fetch_add(copied as u64, Ordering::Relaxed);
        crate::profiler::add(crate::profiler::Metric::CpuCopyUs, us);
        crate::profiler::add(crate::profiler::Metric::CpuCopyBytes, copied as u64);
    }

    /// Whether `staging` is still to be refreshed in this submission (and
    /// notes it refreshed).
    fn texture_due<T>(&mut self, staging: &std::sync::Arc<T>) -> bool {
        self.textures.insert(std::sync::Arc::as_ptr(staging) as *const () as usize)
    }

    /// Before a step that writes title memory: pending refreshes are done
    /// first, and textures are checked again after it.
    fn title_written(&mut self) {
        self.flush();
        self.textures.clear();
    }

    fn flush(&mut self) {
        self.flush_fills();
        self.index.clear();
        // One write-watch asking for the copies that lie close together,
        // not one per copy.
        let ahead = self.refreshes.len() > 1;
        if ahead {
            let started = std::time::Instant::now();
            let ranges = Self::watched_ranges(&self.refreshes);
            crate::watch::ask_ahead(&ranges);
            let ask_us = started.elapsed().as_micros() as u64;
            PREPARING[0].fetch_add(ask_us, Ordering::Relaxed);
            crate::profiler::add(crate::profiler::Metric::CpuCopyUs, ask_us);
        }
        let wide_min = self.refreshes.len() >= 4
            || (self.refreshes.len() >= 2
                && self
                    .refreshes
                    .iter()
                    .flat_map(|(_, ranges)| ranges)
                    .map(|&(from, to)| to - from)
                    .sum::<usize>()
                    >= (256 << 10));
        if wide_refresh() && wide_min {
            // Each copy on its own, several at a time: a copy's refresh
            // writes that copy and reads title memory, nothing of another's.
            // The time counted is the time it took, not the threads' sum.
            let started = std::time::Instant::now();
            let before = PREPARING[0].load(Ordering::Relaxed);
            let jobs: Vec<Box<dyn FnOnce() + Send>> = self
                .refreshes
                .drain(..)
                .map(|(shadow, ranges)| Box::new(move || Self::update_ranges(&shadow, ranges)) as Box<dyn FnOnce() + Send>)
                .collect();
            crate::shadow::wide_run(jobs);
            let summed = PREPARING[0].load(Ordering::Relaxed).saturating_sub(before);
            let trim = summed.saturating_sub(started.elapsed().as_micros() as u64);
            PREPARING[0].fetch_sub(trim, Ordering::Relaxed);
            crate::profiler::sub(crate::profiler::Metric::CpuCopyUs, trim);
        } else {
            for (shadow, ranges) in self.refreshes.drain(..) {
                Self::update_ranges(&shadow, ranges);
            }
        }
        if ahead {
            crate::watch::ask_ahead_done();
        }
    }
}

/// Copies title memory at submission. The ranges were checked against their
/// resources when recorded, but the title may since have unmapped pages of
/// them (tiled memory, page mappings), which read as zeros here; a title
/// destination (`title_dst`) that is not all mapped is left alone.
///
/// The source is read through the kernel (`ReadProcessMemory`), which
/// reports an unmapped page instead of faulting. Asking `VirtualQuery` first
/// cost about 2 ms per copy in the title's big pools (it walks the page
/// tables to the region's end), which made copies run at 100-200 MB/s.
pub(crate) fn copy_mapped(dst: *mut u8, src: *const u8, len: usize, title_dst: bool) {
    #[cfg(feature = "diagnostics")]
    match crate::copystat::mode() {
        1 if crate::watch::install() => {
            // SAFETY: timing only: the caller vouches for the source.
            unsafe { std::ptr::copy(src, dst, len) };
            return;
        }
        2 => return,
        _ => {}
    }
    if len == 0 {
        return;
    }
    // A title destination that is not all mapped is left alone. Asking
    // Windows first (`VirtualQuery`) walks the page tables to the end of
    // the destination's region: in the title's big blocks that is
    // milliseconds a copy, and it was a seventh of the submitting thread's
    // time in gameplay (run 60: 71 of 500 looks). The kernel's copy below
    // says the same when it fails, so the question is only asked then.
    // `VICTORY_COPY_ASK=1` asks first, as before.
    static ASK: OnceLock<bool> = OnceLock::new();
    let ask_first = title_dst
        && *ASK.get_or_init(|| std::env::var_os("VICTORY_COPY_ASK").is_some_and(|v| v == "1"));
    if ask_first && !crate::texture::committed(dst, len) {
        return;
    }
    if title_dst {
        // The kernel writes the destination: it must not be guarded.
        crate::watch::writing(dst as usize, len);
    }
    #[cfg(feature = "diagnostics")]
    let moved = std::time::Instant::now();
    let whole = if !title_dst {
        read_fast(src, dst, len)
    } else {
        read(src, dst, len)
    };
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::MoveUs, moved.elapsed().as_micros() as u64);
    if whole {
        return;
    }
    // The copy failed: a source page is not there, or the destination is
    // not all mapped. Then the destination stays as it is (the kernel may
    // have written its first pages).
    if title_dst && !ask_first && !crate::texture::committed(dst, len) {
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::Fallbacks, 1);
    #[cfg(feature = "diagnostics")]
    let sparse = std::time::Instant::now();
    if !title_dst && len >= 64 << 10 {
        read_sparse(src, dst, len);
    } else {
        read_pieces(src, dst, len);
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::SparseUs, sparse.elapsed().as_micros() as u64);
}

/// After a failed bulk read into host memory, skip contiguous holes. Never
/// cache the query across copies: the title may remap the same address.
fn read_sparse(src: *const u8, dst: *mut u8, len: usize) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualQuery,
    };
    let mut offset = 0;
    while offset < len {
        let at = src.wrapping_add(offset);
        let to = dst.wrapping_add(offset);
        let remaining = len - offset;
        // SAFETY: the query inspects an address and fills a local structure.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let size = unsafe { VirtualQuery(at.cast(), &mut info, size_of_val(&info)) };
        let n = (info.BaseAddress as usize).saturating_add(info.RegionSize)
            .saturating_sub(at as usize).min(remaining);
        if size != size_of_val(&info) || n == 0 {
            read_pieces(at, to, remaining);
            break;
        }
        if info.State != MEM_COMMIT || info.Protect == PAGE_NOACCESS {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
            // SAFETY: this path is only used with a writable host destination.
            unsafe { to.write_bytes(0, n) };
        } else if !read(at, to, n) {
            // A mapping may change between query and read.
            read_pieces(at, to, n);
        }
        offset += n;
    }
}

fn read_pieces(src: *const u8, dst: *mut u8, len: usize) {
    // Something is unmapped: page by page (64 KiB, then 4 KiB in a piece
    // that fails), zeros for what cannot be read.
    for_pieces(src as usize, len, 64 << 10, |at, n| {
        let to = dst.wrapping_add(at - src as usize);
        if !read(at as *const u8, to, n) {
            for_pieces(at, n, 4 << 10, |at, n| {
                let to = dst.wrapping_add(at - src as usize);
                if !read(at as *const u8, to, n) {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
                    // SAFETY: inside the destination, which is mapped.
                    unsafe { to.write_bytes(0, n) };
                }
            });
        }
    });
}

/// Reads title memory at `src` into `dst`; false if a page of it is not
/// readable.
pub(crate) fn read_into(src: *const u8, dst: &mut [u8]) -> bool {
    read_fast(src, dst.as_mut_ptr(), dst.len())
}

#[cfg(target_arch = "x86_64")]
mod fast_copy {
    use std::sync::OnceLock;
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };

    core::arch::global_asm!(
        ".global victory_fast_copy_x64",
        ".global victory_fast_copy_insn",
        ".global victory_fast_copy_fail",
        "victory_fast_copy_x64:",
        "push rdi",
        "push rsi",
        "mov rsi, rcx",
        "mov rdi, rdx",
        "mov rcx, r8",
        "victory_fast_copy_insn:",
        "rep movsb",
        "mov eax, 1",
        "pop rsi",
        "pop rdi",
        "ret",
        "victory_fast_copy_fail:",
        "xor eax, eax",
        "pop rsi",
        "pop rdi",
        "ret",
    );

    unsafe extern "C" {
        fn victory_fast_copy_x64(src: *const u8, dst: *mut u8, len: usize) -> u32;
        static victory_fast_copy_insn: u8;
        static victory_fast_copy_fail: u8;
    }

    unsafe extern "system" fn veh(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: Windows passes valid `EXCEPTION_POINTERS` during VEH dispatch.
        unsafe {
            let rec = (*info).ExceptionRecord;
            let ctx = (*info).ContextRecord;
            if !rec.is_null()
                && !ctx.is_null()
                && (*rec).ExceptionCode == EXCEPTION_ACCESS_VIOLATION as NTSTATUS
                && (*ctx).Rip == std::ptr::addr_of!(victory_fast_copy_insn) as u64
            {
                (*ctx).Rip = std::ptr::addr_of!(victory_fast_copy_fail) as u64;
                return EXCEPTION_CONTINUE_EXECUTION;
            }
        }
        EXCEPTION_CONTINUE_SEARCH
    }

    pub(super) fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            if std::env::var_os("VICTORY_FAST_COPY").is_some_and(|v| v == "0") {
                return false;
            }
            // SAFETY: installs process-wide VEH that intercepts only exact `victory_fast_copy_insn` Rip.
            !unsafe { AddVectoredExceptionHandler(1, Some(veh)) }.is_null()
        })
    }

    pub(super) unsafe fn copy(src: *const u8, dst: *mut u8, len: usize) -> bool {
        // SAFETY: `dst` is writable mapped host memory; read faults at `victory_fast_copy_insn`
        // are caught by `veh` and return 0.
        unsafe { victory_fast_copy_x64(src, dst, len) != 0 }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn fast_copy_copies_valid_bytes_and_catches_unmapped_reads() {
            assert!(enabled());
            let src: Vec<u8> = (0..4096u32).map(|i| (i.wrapping_mul(31) & 0xff) as u8).collect();
            let mut dst = vec![0u8; src.len()];
            // SAFETY: valid buffers.
            assert!(unsafe { copy(src.as_ptr(), dst.as_mut_ptr(), src.len()) });
            assert_eq!(dst, src);

            // Unmapped low address must fault cleanly and return false without crashing.
            let mut probe = [0u8; 64];
            // SAFETY: fault at `victory_fast_copy_insn` is recovered by `veh`.
            assert!(!unsafe { copy(0x1000 as *const u8, probe.as_mut_ptr(), probe.len()) });
        }
    }
}

/// Fast userspace `rep movsb` copy guarded by an exact-RIP VEH (`VICTORY_FAST_COPY=0`
/// falls back to `ReadProcessMemory`). Eliminates kernel syscall overhead on 80-120 MB/frame
/// host upload buffer refreshes.
fn read_fast(src: *const u8, dst: *mut u8, len: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    if fast_copy::enabled() {
        // SAFETY: `dst` is valid writable host memory; `fast_copy` catches unmapped `src` pages.
        return unsafe { fast_copy::copy(src, dst, len) };
    }
    read(src, dst, len)
}

/// Copies `len` bytes from `src` to `dst` unless a source page is not
/// readable.
fn read(src: *const u8, dst: *mut u8, len: usize) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut done = 0;
    // SAFETY: the destination is mapped writable memory of `len` bytes; the
    // kernel checks the source.
    unsafe { ReadProcessMemory(GetCurrentProcess(), src.cast(), dst.cast(), len, &mut done) != 0 }
}

#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "system" {
    /// The kernel's write into a process's memory, `(process, address,
    /// bytes, length, written out)`: an NTSTATUS, negative when a page of
    /// the range is not there or not writable. It changes no protection.
    fn NtWriteVirtualMemory(
        process: *mut std::ffi::c_void,
        base: *mut std::ffi::c_void,
        buffer: *const std::ffi::c_void,
        size: usize,
        written: *mut usize,
    ) -> i32;
}

/// Whether title memory is written with the kernel's own call
/// (`NtWriteVirtualMemory`) and not `WriteProcessMemory`, which first asks
/// what the pages are (as `VirtualQuery` does: about 2 ms a call in the
/// title's big pools, see [`copy_mapped`]): putting back what shaders wrote
/// cost 1.2-1.9 s a frame for 430-800 pieces, 2 ms each whatever their size
/// (run 24). On by default; `VICTORY_DIRECT_WRITES=0` writes as before.
fn direct_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DIRECT_WRITES").is_none_or(|v| v != "0"))
}

/// Copies host memory into title memory after a submission (what shaders
/// wrote), leaving pages that are not mapped alone.
pub(crate) fn write_mapped(dst: *mut u8, src: *const u8, len: usize) {
    use windows_sys::Win32::System::Diagnostics::Debug::WriteProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let direct = direct_writes();
    let write = |at: usize, n: usize| {
        let from = src.wrapping_add(at - dst as usize);
        let mut done = 0;
        if direct {
            // SAFETY: as below; the kernel checks the destination and
            // writes nothing it cannot (the caller opened its guards:
            // `crate::watch::writing`).
            return unsafe {
                NtWriteVirtualMemory(GetCurrentProcess(), at as _, from.cast(), n, &mut done) >= 0
            };
        }
        // SAFETY: the source is our mapped host copy; the kernel checks the
        // destination.
        unsafe { WriteProcessMemory(GetCurrentProcess(), at as _, from.cast(), n, &mut done) != 0 }
    };
    if len == 0 || write(dst as usize, len) {
        return;
    }
    for_pieces(dst as usize, len, 64 << 10, |at, n| {
        if !write(at, n) {
            for_pieces(at, n, 4 << 10, |at, n| {
                write(at, n);
            });
        }
    });
}

/// Calls `f` with the pieces of `[start, start + len)` cut at multiples of
/// `step`.
fn for_pieces(start: usize, len: usize, step: usize, mut f: impl FnMut(usize, usize)) {
    let end = start + len;
    let mut at = start;
    while at < end {
        let next = ((at / step + 1) * step).min(end);
        f(at, next - at);
        at = next;
    }
}

impl Host {
    /// A buffer in the upload heap, mapped for writing.
    /// A buffer of `size` bytes the card writes and we read (a read back),
    /// in the state copies into it need.
    pub(crate) fn read_back_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(512).next_multiple_of(512),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a read-back buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
        };
        match made {
            Ok(()) => buffer,
            Err(e) => {
                crate::residency::allocation_error(&e);
                tracing::warn!(error = %e, size, "no read-back buffer");
                None
            }
        }
    }

    /// Allocates a scratch chunk buffer. When `card_steps::stage() > 0`, the
    /// system-RAM fallback uses `D3D12_HEAP_TYPE_CUSTOM` (`WRITE_BACK`, `L0`,
    /// initial state `COMMON`) so `host/card_steps.rs` can `CopyBufferRegion`
    /// into it (`gpu_writable == true`); otherwise uses standard `UPLOAD`.
    fn scratch_gpu_buffer(
        &self,
        size: u64,
    ) -> Option<(crate::igdext::WriteOnlyMappedBuffer, bool)> {
        if card_steps::stage() == 0 {
            return self.write_only_gpu_buffer(size).map(|b| (b, false));
        }
        let aligned = size.max(512).next_multiple_of(512);
        let video_memory = (crate::residency::cpu_visible_vram_quota() >= aligned)
            .then(|| self.video_memory())
            .flatten();

        // Path 1: Native D3D12_HEAP_TYPE_GPU_UPLOAD (initial state `COMMON`, GPU-writable).
        if self.gpu_upload_native {
            if crate::residency::reserve_cpu_visible_vram(aligned, video_memory) {
                let heap = D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_GPU_UPLOAD,
                    ..Default::default()
                };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: aligned,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                let mut buffer: Option<ID3D12Resource> = None;
                // SAFETY: valid device and descriptors.
                let made = unsafe {
                    self.device.CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut buffer,
                    )
                };
                if let (Ok(()), Some(res)) = (made, buffer) {
                    // SAFETY: live GPU_UPLOAD buffer of `aligned` bytes.
                    if let Ok(mapped) = unsafe {
                        crate::igdext::WriteOnlyMappedBuffer::map_write_only(res, aligned, true, aligned)
                    } {
                        crate::residency::note_cpu_visible_vram_alloc();
                        return Some((mapped, true));
                    }
                }
                crate::residency::release_cpu_visible_vram(aligned);
            }
            if crate::residency::cpu_visible_vram_quota() > 0 {
                crate::residency::note_cpu_visible_vram_fallback();
            }
        }

        // Path 2: Intel `igdext64.dll` CPU-Visible VRAM. Pass `allow_uav = true`
        // so `igdext` selects `MODE_CUSTOM_L0_WC`/`L1_WC` in `COMMON` state
        // (never `D3D12_HEAP_TYPE_UPLOAD` which is permanently `GENERIC_READ`
        // and illegal as a `COPY_DEST` target for `card_steps`).
        if let Some(ext) = &self.intel_ext
            && ext.rebar_ready()
        {
            if crate::residency::reserve_cpu_visible_vram(aligned, video_memory) {
                match ext.create_cpu_visible_buffer(aligned, true) {
                    Ok((res, state)) if state == D3D12_RESOURCE_STATE_COMMON => {
                        // SAFETY: live CPU-visible VRAM buffer of `aligned` bytes in `COMMON`.
                        if let Ok(mapped) = unsafe {
                            crate::igdext::WriteOnlyMappedBuffer::map_write_only(
                                res, aligned, true, aligned,
                            )
                        } {
                            crate::residency::note_cpu_visible_vram_alloc();
                            return Some((mapped, true));
                        }
                        crate::residency::release_cpu_visible_vram(aligned);
                    }
                    Ok((res, _)) => {
                        drop(res);
                        crate::residency::release_cpu_visible_vram(aligned);
                    }
                    Err(e) => {
                        static WARNS: AtomicU32 = AtomicU32::new(0);
                        if WARNS.fetch_add(1, Ordering::Relaxed) < 4 {
                            tracing::warn!(error = %e, size = aligned, "Intel CPU-Visible VRAM scratch refused; falling back to CUSTOM");
                        }
                        crate::residency::release_cpu_visible_vram(aligned);
                    }
                }
            }
            if crate::residency::cpu_visible_vram_quota() > 0 {
                crate::residency::note_cpu_visible_vram_fallback();
            }
        }

        // Path 3: System-RAM `CUSTOM (WRITE_BACK, L0)` in `COMMON` state so both
        // CPU `Step::Fill` and GPU `card_steps` `CopyBufferRegion` can populate it.
        MADE[0].fetch_add(1, Ordering::Relaxed);
        MADE[1].fetch_add(aligned, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: aligned,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a GPU-writable system-RAM buffer in `COMMON` state.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buffer,
            )
        };
        match (made, buffer) {
            (Ok(()), Some(res)) => {
                // SAFETY: live mapped custom buffer of `aligned` bytes.
                match unsafe {
                    crate::igdext::WriteOnlyMappedBuffer::map_write_only(res, aligned, false, 0)
                } {
                    Ok(mapped) => Some((mapped, true)),
                    Err(e) => {
                        crate::residency::allocation_error(&e);
                        tracing::warn!(error = %e, size = aligned, "failed to map GPU-writable scratch buffer");
                        None
                    }
                }
            }
            (Err(e), _) => {
                crate::residency::allocation_error(&e);
                tracing::warn!(error = %e, size = aligned, "no GPU-writable scratch buffer");
                None
            }
            _ => None,
        }
    }

    /// Allocates a strictly write-only persistently mapped CPU->GPU buffer
    /// (`D3D12_RANGE { Begin: 0, End: 0 }`, zero CPU readbacks allowed):
    /// 1. Native `D3D12_HEAP_TYPE_GPU_UPLOAD` if supported by OS/driver (`OPTIONS16`).
    /// 2. Intel `igdext64.dll` CPU-Visible VRAM when ReBAR is active (`>= 1 GiB`
    ///    reported by `_INTC_D3D12_QueryCpuVisibleVidmem`) and within
    ///    `VICTORY_CPU_VISIBLE_VRAM_MB` + the overall `6.6 / 7.0 GiB` VRAM ceiling.
    /// 3. Fallback to `D3D12_HEAP_TYPE_UPLOAD` (system RAM).
    pub(crate) fn write_only_gpu_buffer(
        &self,
        size: u64,
    ) -> Option<crate::igdext::WriteOnlyMappedBuffer> {
        let aligned = size.max(512).next_multiple_of(512);
        let video_memory = (crate::residency::cpu_visible_vram_quota() >= aligned)
            .then(|| self.video_memory()).flatten();

        // Path 1: Native D3D12_HEAP_TYPE_GPU_UPLOAD (Windows 11 WDDM 3.2+).
        if self.gpu_upload_native {
            if crate::residency::reserve_cpu_visible_vram(aligned, video_memory) {
                let heap = D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_GPU_UPLOAD,
                    ..Default::default()
                };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: aligned,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                let mut buffer: Option<ID3D12Resource> = None;
                // SAFETY: valid D3D12 device and descriptors.
                let made = unsafe {
                    self.device.CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut buffer,
                    )
                };
                if let (Ok(()), Some(res)) = (made, buffer) {
                    // SAFETY: live GPU_UPLOAD buffer of `aligned` bytes.
                    if let Ok(mapped) = unsafe {
                        crate::igdext::WriteOnlyMappedBuffer::map_write_only(res, aligned, true, aligned)
                    } {
                        crate::residency::note_cpu_visible_vram_alloc();
                        return Some(mapped);
                    }
                }
                crate::residency::release_cpu_visible_vram(aligned);
            }
            if crate::residency::cpu_visible_vram_quota() > 0 {
                crate::residency::note_cpu_visible_vram_fallback();
            }
        }

        // Path 2: Intel `igdext64.dll` CPU-Visible VRAM (Windows 10 + Arc A580 ReBAR).
        if let Some(ext) = &self.intel_ext
            && ext.rebar_ready()
        {
            if crate::residency::reserve_cpu_visible_vram(aligned, video_memory) {
                match ext.create_cpu_visible_buffer(aligned, false) {
                    Ok((res, _state)) => {
                        // SAFETY: live write-combined CPU-visible VRAM buffer of `aligned` bytes.
                        match unsafe {
                            crate::igdext::WriteOnlyMappedBuffer::map_write_only(
                                res, aligned, true, aligned,
                            )
                        } {
                            Ok(mapped) => {
                                crate::residency::note_cpu_visible_vram_alloc();
                                return Some(mapped);
                            }
                            Err(e) => {
                                tracing::warn!(error = %e, size = aligned, "failed to map Intel CPU-Visible VRAM buffer; falling back to UPLOAD");
                                crate::residency::release_cpu_visible_vram(aligned);
                            }
                        }
                    }
                    Err(e) => {
                        static WARNS: AtomicU32 = AtomicU32::new(0);
                        if WARNS.fetch_add(1, Ordering::Relaxed) < 4 {
                            tracing::warn!(error = %e, size = aligned, "Intel CPU-Visible VRAM write-only buffer refused; falling back to UPLOAD");
                        }
                        crate::residency::release_cpu_visible_vram(aligned);
                    }
                }
            }
            if crate::residency::cpu_visible_vram_quota() > 0 {
                crate::residency::note_cpu_visible_vram_fallback();
            }
        }

        // Path 3: Standard D3D12_HEAP_TYPE_UPLOAD fallback (strictly write-only).
        MADE[0].fetch_add(1, Ordering::Relaxed);
        MADE[1].fetch_add(aligned, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: aligned,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of an upload buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut buffer,
            )
        };
        match (made, buffer) {
            (Ok(()), Some(res)) => {
                // SAFETY: live UPLOAD buffer of `aligned` bytes.
                match unsafe {
                    crate::igdext::WriteOnlyMappedBuffer::map_write_only(res, aligned, false, 0)
                } {
                    Ok(mapped) => Some(mapped),
                    Err(e) => {
                        crate::residency::allocation_error(&e);
                        tracing::warn!(error = %e, size = aligned, "failed to map fallback upload buffer");
                        None
                    }
                }
            }
            (Err(e), _) => {
                crate::residency::allocation_error(&e);
                tracing::warn!(error = %e, size = aligned, "no fallback upload buffer");
                None
            }
            _ => None,
        }
    }

    pub(crate) fn upload_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        self.upload_buffer_with_pending(size, 0)
    }

    pub(crate) fn upload_buffer_with_pending(&self, size: u64, pending: u64) -> Option<(ID3D12Resource, *mut u8)> {
        let width = size.max(512).next_multiple_of(512);
        const NO_CPU_READ: D3D12_RANGE = D3D12_RANGE { Begin: 0, End: 0 };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: width,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        // Opt-in `KLBF_REBAR_UPLOAD=1`: only use native `D3D12_HEAP_TYPE_GPU_UPLOAD`
        // when runtime `OPTIONS16::GPUUploadHeapSupported` is true and VRAM fits
        // within 80 % budget; safely falls back to `UPLOAD` on Windows 10.
        if rebar_upload() && self.gpu_upload_native
            && card_upload_fits(width, self.video_memory().map(|mut video| {
                video[1] = video[1].saturating_add(pending);
                video
            }))
        {
            let gpu_heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_GPU_UPLOAD,
                ..Default::default()
            };
            let mut gpu_buf: Option<ID3D12Resource> = None;
            let mut gpu_data = std::ptr::null_mut();
            // SAFETY: runtime-probed GPU_UPLOAD heap with write-only CPU mapping.
            let ok = unsafe {
                self.device
                    .CreateCommittedResource(
                        &gpu_heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut gpu_buf,
                    )
                    .and_then(|()| {
                        let b = gpu_buf.as_ref().ok_or_else(windows::core::Error::empty)?;
                        b.Map(0, Some(&NO_CPU_READ), Some(&mut gpu_data))
                    })
            };
            if ok.is_ok()
                && let Some(b) = gpu_buf
            {
                MADE[0].fetch_add(1, Ordering::Relaxed);
                MADE[1].fetch_add(width, Ordering::Relaxed);
                return Some((b, gpu_data.cast()));
            }
        }
        MADE[0].fetch_add(1, Ordering::Relaxed);
        MADE[1].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and write-only mapping of an upload buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    b.Map(0, Some(&NO_CPU_READ), Some(&mut data))
                })
        };
        match made {
            Ok(()) => Some((buffer?, data.cast())),
            Err(e) => {
                crate::residency::allocation_error(&e);
                tracing::warn!(error = %e, size, "no upload buffer");
                None
            }
        }
    }
}

/// One resource of a present plane, as [`Host::present`] shows it.
pub(crate) struct Layer {
    pub(crate) texture: ID3D12Resource,
    /// Its host state, which it stays in.
    pub(crate) state: u32,
    /// The texels shown (left, top, right, bottom); `None`: all of them.
    pub(crate) source: Option<[i32; 4]>,
    /// Where they go, in fractions of the window; `None`: all of it.
    pub(crate) place: Option<[f32; 4]>,
}

impl Layer {
    /// The source rectangle in texels, clamped to a texture of `width` by
    /// `height`: the whole texture if none or an empty one is given.
    fn texels(&self, width: u32, height: u32) -> [i32; 4] {
        texels(self.source, width, height)
    }

    /// The destination as fractions of the window.
    fn fractions(&self) -> [f32; 4] {
        fractions(self.place)
    }
}

/// [`Layer::texels`].
fn texels(source: Option<[i32; 4]>, width: u32, height: u32) -> [i32; 4] {
    let (w, h) = (width as i32, height as i32);
    match source {
        Some([l, t, r, b]) => {
            let [l, r] = [l.clamp(0, w), r.clamp(0, w)];
            let [t, b] = [t.clamp(0, h), b.clamp(0, h)];
            if r > l && b > t { [l, t, r, b] } else { [0, 0, w, h] }
        }
        None => [0, 0, w, h],
    }
}

/// [`Layer::fractions`]: the whole window if no placement, or one that is
/// not a rectangle of fractions, is given.
// ponytail: the console's placement record is read as four fractions (the
// log shows its raw words); read it otherwise once a title shows another
// layout.
fn fractions(place: Option<[f32; 4]>) -> [f32; 4] {
    match place {
        Some([l, t, r, b])
            if [l, t, r, b].iter().all(|v| (-0.01..=1.01).contains(v)) && r > l && b > t =>
        {
            [l, t, r, b]
        }
        _ => [0.0, 0.0, 1.0, 1.0],
    }
}

/// The present pass: each layer's source rectangle drawn over its
/// destination (one triangle over a viewport the size of the destination,
/// sampled bilinearly), the first layer as it is, the others blended over
/// it with premultiplied alpha (`VICTORY_PRESENT_STRAIGHT=1`: straight).
const LAYER: &str = r#"
#define RS "RootConstants(num32BitConstants = 4, b0), DescriptorTable(SRV(t0), visibility = SHADER_VISIBILITY_PIXEL), StaticSampler(s0, filter = FILTER_MIN_MAG_MIP_LINEAR, addressU = TEXTURE_ADDRESS_CLAMP, addressV = TEXTURE_ADDRESS_CLAMP, addressW = TEXTURE_ADDRESS_CLAMP)"
cbuffer source : register(b0) { float4 source; };
Texture2DArray<float4> plane : register(t0);
SamplerState bilinear : register(s0);
struct Corner { float4 p : SV_Position; float2 uv : TEXCOORD0; };
[RootSignature(RS)]
Corner corner(uint i : SV_VertexID) {
    float2 t = float2(i & 1, i >> 1) * 2.0;
    Corner c;
    c.p = float4(t.x * 2.0 - 1.0, 1.0 - t.y * 2.0, 0.0, 1.0);
    c.uv = lerp(source.xy, source.zw, t);
    return c;
}
[RootSignature(RS)]
float4 layer(Corner c) : SV_Target {
    return plane.Sample(bilinear, float3(c.uv, 0.0));
}
"#;

fn layer_pass() -> Option<&'static PlanePass> {
    static PASS: OnceLock<Option<PlanePass>> = OnceLock::new();
    PASS.get_or_init(PlanePass::new).as_ref()
}

/// Straight alpha for the planes over the first (`VICTORY_PRESENT_STRAIGHT=1`).
fn straight_alpha() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PRESENT_STRAIGHT").is_some_and(|v| v == "1"))
}

/// The present pass's pipeline for a target of `format`, blending
/// (`blended`) or not.
fn make_layer(blended: bool, format: DXGI_FORMAT) -> windows::core::Result<PlanePipeline> {
    use windows::core::s;
    let device = &host().ok_or_else(windows::core::Error::empty)?.device;
    let vs = compile(LAYER, s!("corner"), s!("vs_5_1"))?;
    let ps = compile(LAYER, s!("layer"), s!("ps_5_1"))?;
    let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
        pShaderBytecode: bytes.as_ptr().cast(),
        BytecodeLength: bytes.len(),
    };
    let mut blend = D3D12_BLEND_DESC::default();
    blend.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
        BlendEnable: blended.into(),
        LogicOpEnable: false.into(),
        SrcBlend: if straight_alpha() { D3D12_BLEND_SRC_ALPHA } else { D3D12_BLEND_ONE },
        DestBlend: D3D12_BLEND_INV_SRC_ALPHA,
        BlendOp: D3D12_BLEND_OP_ADD,
        SrcBlendAlpha: D3D12_BLEND_ONE,
        DestBlendAlpha: D3D12_BLEND_INV_SRC_ALPHA,
        BlendOpAlpha: D3D12_BLEND_OP_ADD,
        LogicOp: D3D12_LOGIC_OP_NOOP,
        RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
    };
    let mut formats = [DXGI_FORMAT_UNKNOWN; 8];
    formats[0] = format;
    // SAFETY: the root signature is inside the pixel shader; the
    // description points at live data and never releases its pointer.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &ps[..])?;
        let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            VS: code(&vs[..]),
            PS: code(&ps[..]),
            BlendState: blend,
            SampleMask: u32::MAX,
            RasterizerState: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_NONE,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            RTVFormats: formats,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..Default::default()
        };
        let pipeline: ID3D12PipelineState = device.CreateGraphicsPipelineState(&desc)?;
        Ok((root, pipeline))
    }
}

/// The format a presented texture is read as: its family's plain one
/// (UNORM rather than sRGB, so the bytes reach the window as a copy would
/// take them). `None`: not one we read.
fn layer_view_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(DXGI_FORMAT(match format.0 {
        1..=4 => 2,
        9..=14 => 10,
        23..=25 => 24,
        26 => 26,
        27..=32 => 28,
        67 => 67,
        87 | 90 | 91 => 87,
        88 | 92 | 93 => 88,
        _ => return None,
    }))
}

/// Records into `list` the layers drawn into `back` (a `width` by `height`
/// back buffer of `format`, in the present state, left in it), each layer
/// left in its state.
fn record_layers(
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    back: &ID3D12Resource,
    layers: &[Layer],
    (width, height, format): (u32, u32, DXGI_FORMAT),
) {
    const READ: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    let Some(pass) = layer_pass() else { return };
    // Each texture once, those not readable by pixel shaders made so.
    let mut moved: Vec<(&ID3D12Resource, D3D12_RESOURCE_STATES)> = Vec::new();
    for l in layers {
        let state = D3D12_RESOURCE_STATES(l.state as i32);
        if state.0 & READ.0 == 0 && !moved.iter().any(|(t, _)| t.as_raw() == l.texture.as_raw()) {
            moved.push((&l.texture, state));
        }
    }
    let mut to: Vec<_> = moved.iter().map(|(t, s)| transition(t, *s, READ)).collect();
    to.push(transition(back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET));
    let target = host.rtv(Some(back), None);
    let (fw, fh) = (width as f32, height as f32);
    // SAFETY: an open list; live resources; our views and pipelines live as
    // long as the process.
    unsafe {
        list.ResourceBarrier(&to);
        list.ClearRenderTargetView(target, &[0.0, 0.0, 0.0, 1.0], None);
        list.OMSetRenderTargets(1, Some(&target), false, None);
        list.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4));
        for (i, l) in layers.iter().enumerate() {
            let desc = l.texture.GetDesc();
            let (Some(view_format), 1) = (layer_view_format(desc.Format), desc.SampleDesc.Count)
            else {
                continue;
            };
            let Some((root, pipeline)) = pass.made_with(i > 0, format, make_layer) else {
                continue;
            };
            let slot = pass.next.fetch_add(1, Ordering::Relaxed) % PLANE_VIEWS;
            let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: view_format,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                        MostDetailedMip: 0,
                        MipLevels: 1,
                        FirstArraySlice: 0,
                        ArraySize: 1,
                        ..Default::default()
                    },
                },
            };
            host.device.CreateShaderResourceView(
                &l.texture,
                Some(&view),
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: pass.cpu + (slot * pass.step) as usize,
                },
            );
            let [sl, st, sr, sb] = l.texels(desc.Width as u32, desc.Height);
            let (w, h) = (desc.Width as f32, desc.Height as f32);
            let uv = [sl as f32 / w, st as f32 / h, sr as f32 / w, sb as f32 / h];
            let [dl, dt, dr, db] = l.fractions();
            list.SetGraphicsRootSignature(&root);
            list.SetPipelineState(&pipeline);
            list.SetGraphicsRoot32BitConstants(0, 4, uv.as_ptr().cast(), 0);
            list.SetGraphicsRootDescriptorTable(
                1,
                D3D12_GPU_DESCRIPTOR_HANDLE {
                    ptr: pass.gpu + u64::from(slot * pass.step),
                },
            );
            list.RSSetViewports(&[D3D12_VIEWPORT {
                TopLeftX: dl * fw,
                TopLeftY: dt * fh,
                Width: (dr - dl) * fw,
                Height: (db - dt) * fh,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            }]);
            list.RSSetScissorRects(&[RECT {
                left: (dl * fw).max(0.0) as i32,
                top: (dt * fh).max(0.0) as i32,
                right: (dr * fw).min(fw).ceil() as i32,
                bottom: (db * fh).min(fh).ceil() as i32,
            }]);
            list.DrawInstanced(3, 1, 0, 0);
        }
        let mut back_to: Vec<_> = moved.iter().map(|(t, s)| transition(t, READ, *s)).collect();
        back_to.push(transition(back, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT));
        list.ResourceBarrier(&back_to);
    }
}

#[cfg(test)]
mod layer_tests {
    use super::{fractions, texels};

    #[test]
    fn rectangles() {
        assert_eq!(texels(None, 1920, 1080), [0, 0, 1920, 1080]);
        assert_eq!(texels(Some([0, 0, 1280, 720]), 1920, 1080), [0, 0, 1280, 720]);
        assert_eq!(texels(Some([-5, 0, 4000, 720]), 1920, 1080), [0, 0, 1920, 720]);
        assert_eq!(texels(Some([10, 10, 10, 20]), 1920, 1080), [0, 0, 1920, 1080]);
        assert_eq!(fractions(None), [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(fractions(Some([0.0, 0.5, 1.0, 1.0])), [0.0, 0.5, 1.0, 1.0]);
        assert_eq!(fractions(Some([0.0, 0.0, 1920.0, 1080.0])), [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(fractions(Some([f32::NAN, 0.0, 1.0, 1.0])), [0.0, 0.0, 1.0, 1.0]);
    }
}

/// The swap chain formats a presented texture can be copied into: its own
/// family's.
fn swap_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format.0 {
        27..=32 => DXGI_FORMAT_R8G8B8A8_UNORM,
        87 | 90 | 91 => DXGI_FORMAT_B8G8R8A8_UNORM,
        23..=25 => DXGI_FORMAT_R10G10B10A2_UNORM,
        9..=14 => DXGI_FORMAT_R16G16B16A16_FLOAT,
        _ => return None,
    })
}

const BUFFERS: u32 = 2;

struct Presenter {
    swap_chain: IDXGISwapChain3,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    copy: HostList,
    /// With presents sent ahead ([`late_free_present`]): a list for each
    /// present in the air, and the submission it last flew as (it is used
    /// again once that one has finished).
    ahead: Vec<(HostList, u64)>,
    hwnd: HWND,
    meter: Meter,
    /// Optional strictly 1:1 Intel XeSS-FG proxy swapchain state.
    /// Declared after `swap_chain` so `swap_chain` drops first, and strictly before
    /// process-global `XeLL` teardown.
    #[cfg(feature = "xess")]
    fg: Option<crate::xess::fg::FgSwapChain>,
}

/// The frame rate, shown in the window's caption every second and logged
/// every few seconds.
struct Meter {
    since: std::time::Instant,
    frames: u32,
    /// Frame counter accumulated across the 5-second `self.logged` telemetry
    /// window (used for 5s-swapped counters like `descriptor::sync_line`,
    /// `reaper::summary`, `shadow::exact_line`, and `copystat::log`).
    logged_frames: u64,
    drawn: u64,
    logged: std::time::Instant,
    /// The caption the window had, once read.
    caption: Option<Vec<u16>>,
    profiler: crate::profiler::FrameProfiler,
}

impl Meter {
    fn new() -> Self {
        let now = std::time::Instant::now();
        Meter {
            since: now,
            frames: 0,
            logged_frames: 0,
            drawn: crate::draw::drawn(),
            logged: now,
            caption: None,
            profiler: crate::profiler::FrameProfiler::new(),
        }
    }

    /// Takes the 5-second window frame divisor (`>= 1.0`) and resets it.
    fn take_logged_frames(&mut self) -> f64 {
        (std::mem::take(&mut self.logged_frames) as f64).max(1.0)
    }

    /// Counts a presented frame.
    fn frame(&mut self, hwnd: HWND) {
        #[cfg(feature = "diagnostics")]
        tracing::debug!(target: "victory_gpu::frame", token = crate::frame::current(), "present");
        #[cfg(feature = "diagnostics")]
        crate::copystat::presented();
        self.profiler.on_frame();
        self.frames += 1;
        self.logged_frames += 1;
        let elapsed = self.since.elapsed();
        if elapsed < std::time::Duration::from_secs(1) {
            return;
        }
        let drawn = crate::draw::drawn();
        let frames = f64::from(self.frames);
        let fps = frames / elapsed.as_secs_f64();
        let ms = elapsed.as_secs_f64() * 1000.0 / frames;
        let draws = (drawn - self.drawn) as f64 / frames;
        (self.since, self.frames, self.drawn) = (std::time::Instant::now(), 0, drawn);
        // Of a frame, ms preparing submissions and ms waiting for the GPU.
        let [cpu, gpu] = [0, 1].map(|i| {
            SUBMISSION_US[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames
        });
        let [copy_ms, copy_mb, texture_ms, texture_mb] = [0, 1, 2, 3].map(|i| {
            let scale = if i % 2 == 0 { 1e3 } else { 1e6 };
            PREPARING[i].swap(0, Ordering::Relaxed) as f64 / scale / frames
        });
        let [back_ms, back_mb] = [0, 1].map(|i| {
            COPY_BACK[i].swap(0, Ordering::Relaxed) as f64 / [1e3, 1e6][i] / frames
        });
        let wc_sample = crate::wc::take(frames);
        let dropped_by = crate::draw::take_dropped_by_reason();
        let dropped = crate::draw::take_dropped() as f64 / frames;
        let [drop_pso, drop_skipped, drop_builder, drop_slots, drop_bind, drop_other] =
            dropped_by.map(|n| n as f64 / frames);
        let indirect = crate::list::take_indirect() as f64 / frames;
        let mesh_largest = MESH_GROUPS[0].swap(0, Ordering::Relaxed);
        let mesh_groups = MESH_GROUPS[1].swap(0, Ordering::Relaxed) as f64 / frames;
        tracing::info!(
            "indirect mesh dispatches: the largest group count asked for {mesh_largest} (run: at most 65535), {mesh_groups:.0} groups asked per frame"
        );
        late_line(frames);
        dynamic_wait_line(frames);
        crate::queue::behind_line(frames);
        place::log(frames);
        card_steps::log(frames);
        send::log(frames);
        {
            let quota_mib = crate::residency::cpu_visible_vram_quota() >> 20;
            if quota_mib > 0 {
                let (live, peak, allocs, fallbacks) = crate::residency::cpu_visible_vram_stats();
                if allocs > 0 || fallbacks > 0 {
                    tracing::info!(
                        live_mib = live >> 20,
                        peak_mib = peak >> 20,
                        quota_mib,
                        allocs,
                        fallbacks,
                        "CPU-Visible VRAM usage (VICTORY_CPU_VISIBLE_VRAM_MB)"
                    );
                }
            }
        }
        card_clock_line(frames, ms);
        crate::shadow::back_line(frames);
        {
            let [passes, pieces, compares] = [0, 1, 2].map(|i| CARD_PASSES[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if passes + compares > 0.0 {
                tracing::info!(
                    "our passes over copies in the card's memory per frame: {passes:.0} hash passes over {pieces:.0} pieces after \
                     ranges were sent up (VICTORY_CARD_REHASH_RUNS=1 joins them: now {}), {compares:.0} compare passes",
                    if rehash_runs() { "on" } else { "off" }
                );
            }
        }
        {
            let [own, asking, still, all] =
                [0, 1, 2, 3].map(|i| crate::texture::REFRESH_WAITS[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames);
            if all >= 1.0 {
                tracing::info!(
                    "texture refreshes per frame, all threads: {all:.1} ms, of them {own:.1} ms waiting for a texture another thread \
                     is refreshing, {asking:.1} ms asking the write watch and the guards, {still:.1} ms waiting for title memory to \
                     hold still (the runtime remapping it); the rest is reading, hashing and detiling"
                );
            }
            let [through, left] = [0, 1].map(|i| crate::texture::UNLOCKED[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if through + left > 0.0 {
                tracing::info!(
                    "texture refreshes that did not wait for title memory to hold still, per frame (VICTORY_TEXTURE_NO_WAIT=1): \
                     {through:.1} read through the kernel, {left:.1} left for the next refresh (a page was not there)"
                );
            }
            let [changes, waiting, under_way] = [0, 1, 2].map(|i| {
                crate::watch::REMAPS[i].swap(0, Ordering::Relaxed) as f64 / [1.0, 1e3, 1e3][i] / frames
            });
            if changes > 0.0 {
                tracing::info!(
                    "changes of title memory's mapping per frame: {changes:.0}, {waiting:.1} ms of them waiting for reads in place, \
                     {under_way:.1} ms under way (each holds {}; VICTORY_MAPPING_RANGES=0 holds all of title memory)",
                    if crate::watch::by_range() { "the bytes it changes" } else { "all of title memory" }
                );
            }
        }
        {
            let [copies, joined] = [0, 1].map(|i| COPIES_JOINED[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if copies > 0.0 {
                tracing::info!(
                    "title buffer copies recorded per frame: {copies:.0}, of them {joined:.0} continue the one before \
                     (VICTORY_JOIN_COPIES=1 makes those one copy with it: now {})",
                    if join_copies() { "on" } else { "off" }
                );
            }
        }
        // Passes over the heap's buffer views for shaders that pick them by index.
        let picked = crate::draw::HEAP_BUFFER_PASSES.swap(0, Ordering::Relaxed) as f64 / frames;
        let picked_ms =
            crate::draw::HEAP_BUFFER_MICROS.swap(0, Ordering::Relaxed) as f64 / 1e3 / frames;
        // Copies between depth textures and their colour twins, each way.
        let [twin_to_depth, twin_to_colour] =
            [2, 3].map(|i| crate::resource::TWINS[i].swap(0, Ordering::Relaxed) as f64 / frames);
        // Depth planes drawn from their twins.
        let planes = crate::resource::PLANES[0].swap(0, Ordering::Relaxed) as f64 / frames;
        // Copies in the card's memory (`crate::shadow::cards`).
        let card = crate::shadow::card_stats();
        #[cfg(feature = "diagnostics")]
        let slow = crate::watch::slow_asks();
        // Over the same frames as the counts above.
        #[cfg(feature = "diagnostics")]
        let drops = crate::pipeline::take_drops();
        if self.logged.elapsed() >= std::time::Duration::from_secs(5) {
            self.logged = std::time::Instant::now();
            let logged_frames = self.take_logged_frames();
            tracing::info!(
                "placed texture views: {} writes of another view of the texture a slot showed (it kept the old view until the new was made)",
                crate::descriptor::host::KEPT_VIEWS.load(Ordering::Relaxed)
            );
            {
                let [queued, due, away, partly, oldest] =
                    [0, 1, 2, 3, 4].map(|i| crate::draw::HEAP_TEXTURES_QUEUE[i].load(Ordering::Relaxed));
                let [same, parts, tails] =
                    [0, 1, 2].map(|i| crate::draw::HEAP_TEXTURES_PARTLY[i].load(Ordering::Relaxed));
                tracing::info!(
                    "textures picked by index, the queue: {queued} slots, {due} of them due (the oldest written {oldest} frames ago), \
                     {away} waiting for their memory, {partly} uploaded in part; since the start: {} slots found uploaded already by \
                     the draws that read them through tables, {} writes of tables' slots (due some frames later), {} slots taken out \
                     as read through a table, {parts} uploads of textures not all mapped ({tails} of them without their first page), \
                     {same} looks that found no more mapped; {} slots made stale by a newer view of other memory there, \
                     {} ranges of memory mapped, unmapped or written under texture views ({} dropped), {} slots made due by them, \
                     {} made slots found unmapped and made null",
                    crate::draw::HEAP_TEXTURES_TABLED.load(Ordering::Relaxed),
                    crate::descriptor::host::TABLED_WRITES[0].load(Ordering::Relaxed),
                    crate::descriptor::host::TABLED_WRITES[1].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[0].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[1].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[2].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[3].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[4].load(Ordering::Relaxed)
                );
                let [views, shown, waiting, tables, gone, own, free, start, other, shows, back] =
                    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map(|i: usize| crate::descriptor::host::SWEPT[i].load(Ordering::Relaxed));
                tracing::info!(
                    "placed texture views in the heap at the last look: {views}, of them {shown} shown, {waiting} in the queue, \
                     {tables} read through tables, {gone} without memory; with memory and nothing to bring them up to date: \
                     {own} of their own memory, {free} of memory no other view describes, {start} of memory another texture \
                     begins at, {other} of another's memory ({shows} of all these show another view); {back} put back into the \
                     queue since the start"
                );
                crate::tiles::status();
            }
            #[cfg(feature = "diagnostics")]
            tracing::info!(
                "write-watch askings of a millisecond or more: {:.1} a frame, {:.1} ms a frame; the longest asking {:.1} ms",
                slow[0] as f64 / frames,
                slow[1] as f64 / 1e3 / frames,
                slow[2] as f64 / 1e3
            );
            if crate::shadow::cards() {
                let per_frame = |i: usize| card[i] as f64 / frames;
                tracing::info!(
                    "host copies in the card's memory: {} copies {} MB, their bytes from before {} MB; per frame: \
                     {:.1} MB sent up in {:.0} ranges, {:.0} pieces compared on the card, {:.0} of them fetched \
                     ({:.1} MB) with {:.1} more waits for the card ({:.1} ms)",
                    card[7],
                    card[8] >> 20,
                    card[9] >> 20,
                    per_frame(0) / 1e6,
                    per_frame(1),
                    per_frame(2),
                    per_frame(3),
                    per_frame(4) / 1e6,
                    per_frame(5),
                    per_frame(6) / 1e3
                );
            }
            crate::shadow::exact_line(logged_frames);
            crate::descriptor::sync_line(logged_frames);
            tracing::info!(
                "{fps:.1} fps, {ms:.1} ms/frame ({cpu:.1} preparing: copies {copy_ms:.1} ms \
                 {copy_mb:.1} MB, textures {texture_ms:.1} ms {texture_mb:.1} MB; {gpu:.1} on the \
                 GPU; {back_ms:.1} copying back {back_mb:.1} MB), {draws:.0} draws/frame, \
                 dropped {dropped:.0} (pso={drop_pso:.0}, slots={drop_slots:.0}, skipped={drop_skipped:.0}, builder={drop_builder:.0}, bind={drop_bind:.0}, other={drop_other:.0}; {making} being made) and \
                 {indirect:.0} indirect; heap buffers {picked:.1} passes {picked_ms:.1} ms;                  texture slots written so far: {placed} placed, {objects} of objects; \
                 textures picked by index: {picked_textures} uploaded so far ({picked_mb} MB), \
                 {picked_waiting} waiting, {picked_away} passed over unmapped; depth textures with                  unordered access: {du0} made, bound as depth {du1}x, cleared as depth {du2}x,                  unordered views refused {du3}x; buffer views left null as the host would refuse them: {refused}",
                picked_textures = crate::draw::HEAP_TEXTURES.load(Ordering::Relaxed),
                picked_mb = crate::draw::HEAP_TEXTURE_BYTES.load(Ordering::Relaxed) >> 20,
                picked_waiting = crate::draw::HEAP_TEXTURES_WAITING.load(Ordering::Relaxed),
                picked_away = crate::draw::HEAP_TEXTURES_AWAY.load(Ordering::Relaxed),
                du0 = crate::resource::DEPTH_UNORDERED[0].load(Ordering::Relaxed),
                du1 = crate::resource::DEPTH_UNORDERED[1].load(Ordering::Relaxed),
                du2 = crate::resource::DEPTH_UNORDERED[2].load(Ordering::Relaxed),
                du3 = crate::resource::DEPTH_UNORDERED[3].load(Ordering::Relaxed),
                refused = format!(
                    "{}; depth twins: {} alive, {} depth textures left without one; twin copies per frame: {twin_to_depth:.1} into depth textures, {twin_to_colour:.1} into twins; depth planes: {planes:.1} drawn from their twins per frame, {} times not given back to a twin, {} times used before the pass",
                    crate::descriptor::host::REFUSED_VIEWS.load(Ordering::Relaxed),
                    crate::resource::TWINS[0].load(Ordering::Relaxed),
                    crate::resource::TWINS[1].load(Ordering::Relaxed),
                    crate::resource::PLANES[1].load(Ordering::Relaxed),
                    crate::resource::PLANES[2].load(Ordering::Relaxed)
                ),
                making = crate::pipeline::making(),
                placed = crate::descriptor::host::PLACED_TEXTURE_SLOTS.load(Ordering::Relaxed),
                objects = crate::descriptor::host::OBJECT_TEXTURE_SLOTS.load(Ordering::Relaxed)
            );
            let [b_hits, b_misses, b_s1, b_s2, b_rej, b_bytes] = crate::pipeline::blob_cache_stats();
            let s_groups = SINGLE_SUBMIT_GROUPS.load(Ordering::Relaxed);
            if b_hits + b_misses > 0 || s_groups > 0 {
                tracing::info!(
                    "intel igdext telemetry: cached_blobs hits={b_hits} misses={b_misses} s1={b_s1} s2={b_s2} rejected={b_rej} written={} MiB; \
                     world single-submit active={} groups={s_groups}",
                    b_bytes >> 20,
                    SINGLE_SUBMIT_ACTIVE.load(Ordering::Relaxed),
                );
            }
            crate::wc::log(wc_sample);
            if crate::reaper::on() {
                tracing::info!("{}", crate::reaper::summary(logged_frames));
            }
            if crate::kept::on() {
                tracing::info!("{}", crate::kept::text());
            }
            let (lazy_taken, lazy_on) = crate::list::taken_at_reset();
            if lazy_on {
                tracing::info!(
                    taken = lazy_taken[0],
                    made_new = lazy_taken[1],
                    failed = lazy_taken[2],
                    "host lists taken at reset (KLBF_LIST_LAZY=1)"
                );
            }
            #[cfg(feature = "xess")]
            crate::xess::xell::log_telemetry();
            crate::texture::ahead::log_telemetry();
            aside::log(logged_frames);
            let tier = host().map_or(0, |h| h.render_pass_tier);
            render_pass::log_telemetry(logged_frames, tier);
            log_buffer_barrier_telemetry(logged_frames);
            crate::pipeline::log_precompiled_telemetry();
            #[cfg(feature = "diagnostics")]
            {
                crate::copystat::log(logged_frames);
                for (why, n) in drops.iter().take(40) {
                    tracing::info!(
                        "dropped {:.1}/frame without a host pipeline: {why}",
                        *n as f64 / frames
                    );
                }
            }
        }
        if self.caption.is_none() {
            // The window's own text, read without a message.
            let mut buffer = vec![0u16; 512];
            // SAFETY: a window handle and a buffer of that length.
            let n = unsafe { InternalGetWindowText(hwnd, &mut buffer) };
            buffer.truncate(n.max(0) as usize);
            self.caption = Some(buffer);
        }
        let Some(caption) = &self.caption else { return };
        let text = format!(" | KLBF Lab (VIctory) {fps:.0} fps {ms:.1} ms/frame {draws:.0} draws/frame");
        let mut text: Vec<u16> = caption.iter().copied().chain(text.encode_utf16()).collect();
        text.push(0);
        // Setting the text waits for the window's thread (a title thread,
        // which may not pump for a while), so a thread of ours does it and
        // presenting never waits; it takes the newest text when free.
        static PENDING: Mutex<Option<(usize, Vec<u16>)>> = Mutex::new(None);
        static SETTER: std::sync::Once = std::sync::Once::new();
        *PENDING.lock().unwrap_or_else(|e| e.into_inner()) = Some((hwnd.0 as usize, text));
        SETTER.call_once(|| {
            let _ = std::thread::Builder::new()
                .name("victory-caption".into())
                .spawn(|| {
                    loop {
                        let next = PENDING.lock().unwrap_or_else(|e| e.into_inner()).take();
                        match next {
                            // SAFETY: a window handle and a NUL-terminated text.
                            Some((hwnd, text)) => unsafe {
                                let _ = SetWindowTextW(HWND(hwnd as *mut _), PCWSTR(text.as_ptr()));
                            },
                            None => std::thread::sleep(std::time::Duration::from_millis(100)),
                        }
                    }
                });
        });
    }
}

impl Host {
    /// Shows `layers`, each in its state (a host state) and staying in it,
    /// as frame `frame` (saved if captures are on): one whole texture of a
    /// swap chain format is copied, as before; else they are drawn one over
    /// the other ([`record_layers`]) into a window the size of the largest.
    /// `None` if nothing was shown; else, in diagnostics builds, whether the
    /// frame was black (known for a copied texture only).
    pub(crate) fn present(&self, layers: &[Layer], frame: u64) -> Option<bool> {
        let first = layers.first()?;
        let texture = &first.texture;
        let state = first.state;
        // SAFETY: live resources.
        let descs: Vec<_> = layers.iter().map(|l| unsafe { l.texture.GetDesc() }).collect();
        let desc = &descs[0];
        let whole = [0, 0, desc.Width as i32, desc.Height as i32];
        let copied = layers.len() == 1
            && first.texels(desc.Width as u32, desc.Height) == whole
            && first.fractions() == [0.0, 0.0, 1.0, 1.0]
            && swap_format(desc.Format).is_some();
        let (format, width, height) = if copied {
            (swap_format(desc.Format)?, desc.Width as u32, desc.Height)
        } else {
            let Some(format) = descs.iter().find_map(|d| swap_format(d.Format)) else {
                tracing::warn!(format = desc.Format.0, "cannot present this format");
                return None;
            };
            let width = descs.iter().map(|d| d.Width as u32).max()?;
            (format, width, descs.iter().map(|d| d.Height).max()?)
        };
        let mut presenter = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
        if presenter.is_none() {
            *presenter = match self.presenter(width, height, format) {
                Ok(p) => Some(p),
                Err(e) => {
                    tracing::warn!(error = %e, "no swap chain");
                    return None;
                }
            };
        }
        let p = presenter.as_mut()?;
        if (p.width, p.height, p.format) != (width, height, format) {
            // Presents sent ahead hold back buffers until they have run.
            SYNC_ORIGINS[4].fetch_add(1, Ordering::Relaxed);
            settle_now(WHY_SYNC);
            // Release kept back-buffer COM references before `ResizeBuffers`.
            p.copy.clear_kept();
            for (ahead, _) in &p.ahead {
                ahead.clear_kept();
            }
            // SAFETY: no back buffer is held; every submission was waited for.
            let resized = unsafe {
                p.swap_chain
                    .ResizeBuffers(BUFFERS, width, height, format, DXGI_SWAP_CHAIN_FLAG(0))
            };
            match resized {
                Ok(()) => (p.width, p.height, p.format) = (width, height, format),
                Err(e) => {
                    tracing::warn!(error = %e, width, height, "swap chain not resized");
                    return None;
                }
            }
        }
        let state = D3D12_RESOURCE_STATES(state as i32);
        // SAFETY: our swap chain, list and a live source texture.
        unsafe {
            let index = p.swap_chain.GetCurrentBackBufferIndex();
            let Ok(back) = p.swap_chain.GetBuffer::<ID3D12Resource>(index) else {
                return None;
            };
            // Sent ahead ([`late_free_present`]) unless the frame is to be
            // read back at once (a saved or listed frame): then a list of
            // its own, one whose last flight has finished or a new one.
            #[cfg(feature = "diagnostics")]
            let read_now = crate::capture::wanted(frame) || crate::capture::listed(frame);
            #[cfg(not(feature = "diagnostics"))]
            let read_now = false;
            let slot = if late_free_present() && !read_now {
                let finished = FINISHED.load(Ordering::Acquire);
                p.ahead.iter().position(|(_, flown)| *flown <= finished).or_else(|| {
                    let list = self.new_list().ok()?;
                    list.close();
                    p.ahead.push((list, 0));
                    Some(p.ahead.len() - 1)
                })
            } else {
                None
            };
            let copy = match slot {
                Some(i) => &p.ahead[i].0,
                None => &p.copy,
            };
            copy.reset();
            copy.keep(&back);
            for l in layers {
                copy.keep(&l.texture);
            }
            let list = &copy.list;
            #[cfg(feature = "diagnostics")]
            let mut seen = (None, None);
            #[cfg(not(feature = "diagnostics"))]
            let _ = frame;
            if copied {
                list.ResourceBarrier(&[
                    transition(texture, state, D3D12_RESOURCE_STATE_COPY_SOURCE),
                    transition(
                        &back,
                        D3D12_RESOURCE_STATE_PRESENT,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    ),
                ]);
                list.CopyResource(&back, texture);
                #[cfg(feature = "diagnostics")]
                {
                    seen.0 = crate::capture::wanted(frame)
                        .then(|| crate::capture::read_back(&self.device, list, texture))
                        .flatten();
                    seen.1 = if slot.is_some() { None } else { crate::capture::probe(&self.device, list, texture) };
                }
                list.ResourceBarrier(&[
                    transition(texture, D3D12_RESOURCE_STATE_COPY_SOURCE, state),
                    transition(
                        &back,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_PRESENT,
                    ),
                ]);
            } else {
                record_layers(self, list, &back, layers, (width, height, format));
                #[cfg(feature = "diagnostics")]
                {
                    let want = crate::capture::wanted(frame);
                    let need_probe = slot.is_none();
                    if want || need_probe {
                        list.ResourceBarrier(&[transition(
                            &back,
                            D3D12_RESOURCE_STATE_PRESENT,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                        )]);
                        seen.0 = want
                            .then(|| crate::capture::read_back(&self.device, list, &back))
                            .flatten();
                        seen.1 = if need_probe {
                            crate::capture::probe(&self.device, list, &back)
                        } else {
                            None
                        };
                        list.ResourceBarrier(&[transition(
                            &back,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                            D3D12_RESOURCE_STATE_PRESENT,
                        )]);
                    }
                }
            }
            #[cfg(feature = "diagnostics")]
            let (capture, probe) = seen;
            #[cfg(feature = "xess")]
            if let Some(fg) = p.fg.as_mut() {
                let ui_layer = layers.get(1).map(|l| (&l.texture, l.state as i32));
                fg.before_present(list, &back, ui_layer, p.width, p.height, last_frame_draws());
            }
            copy.close();
            match slot {
                Some(i) => {
                    let flown = self.execute_own(copy);
                    p.ahead[i].1 = flown;
                }
                None => self.execute(&[copy]),
            }
            #[cfg(feature = "diagnostics")]
            if let Some((buffer, footprint)) = capture {
                crate::capture::save_read_back(frame, &buffer, &footprint);
            }
            #[cfg(feature = "xess")]
            crate::xess::xell::on_present_begin();
            let present_started = std::time::Instant::now();
            let _ = p.swap_chain.Present(0, DXGI_PRESENT(0));
            crate::profiler::add(
                crate::profiler::Metric::PresentWaitUs,
                present_started.elapsed().as_micros() as u64,
            );
            #[cfg(feature = "xess")]
            {
                crate::xess::xell::on_present_end();
                if let Some(fg) = p.fg.as_mut() {
                    fg.after_present();
                    let _ = fg.last_status();
                }
            }
            aside::shown();
            p.meter.frame(p.hwnd);
            #[cfg(feature = "diagnostics")]
            return Some(probe.is_some_and(|b| crate::capture::black(&b)));
            #[cfg(not(feature = "diagnostics"))]
            Some(false)
        }
    }

    fn presenter(
        &self,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
    ) -> windows::core::Result<Presenter> {
        let hwnd = match title_window() {
            Some(hwnd) => hwnd,
            None => window(width, height)?,
        };
        // SAFETY: plain object creation for our window.
        unsafe {
            let factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: width,
                Height: height,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: BUFFERS,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                ..Default::default()
            };
            let swap_chain = factory
                .CreateSwapChainForHwnd(&self.queue, hwnd, &desc, None, None)?
                .cast::<IDXGISwapChain3>()?;
            #[cfg(feature = "xess")]
            let (swap_chain, fg) =
                crate::xess::fg::wrap_swap_chain(&self.device, &self.queue, swap_chain);
            let copy = self.new_list()?;
            copy.close();
            tracing::info!(width, height, format = format.0, "presenting to a window");
            Ok(Presenter {
                swap_chain,
                width,
                height,
                format,
                copy,
                ahead: Vec::new(),
                hwnd,
                meter: Meter::new(),
                #[cfg(feature = "xess")]
                fg,
            })
        }
    }
}

/// A visible top-level window of this process: the one the title made, if
/// it made one.
fn title_window() -> Option<HWND> {
    extern "system" fn visit(hwnd: HWND, found: LPARAM) -> windows::core::BOOL {
        let mut process = 0;
        // SAFETY: a window handle from the enumeration; `found` is ours.
        unsafe {
            GetWindowThreadProcessId(hwnd, Some(&mut process));
            if process == windows::Win32::System::Threading::GetCurrentProcessId()
                && IsWindowVisible(hwnd).as_bool()
            {
                *(found.0 as *mut Option<HWND>) = Some(hwnd);
                return false.into();
            }
        }
        true.into()
    }
    let mut found: Option<HWND> = None;
    // SAFETY: the callback only writes `found`, which outlives the call.
    let _ = unsafe { EnumWindows(Some(visit), LPARAM(&raw mut found as isize)) };
    found
}

/// `state` without the bits the host texture's flags forbid: the console
/// lets the title name states its own resources allow (unordered access on
/// a depth target, whose host copy cannot have both).
pub(crate) fn legal_state(texture: &ID3D12Resource, state: u32) -> u32 {
    // SAFETY: a plain query.
    legal_for(unsafe { texture.GetDesc() }.Flags.0 as u32, state)
}

/// [`legal_state`] for a texture with resource flags `flags`.
pub(crate) fn legal_for(flags: u32, state: u32) -> u32 {
    // (flag, set or clear forbids, state bits): render target, unordered
    // access, depth, denied shader resource.
    const FORBIDDEN: [(u32, bool, u32); 4] = [
        (0x1, false, 0x4),
        (0x4, false, 0x8),
        (0x2, false, 0x10 | 0x20),
        (0x8, true, 0x40 | 0x80),
    ];
    FORBIDDEN
        .iter()
        .filter(|&&(flag, deny, _)| (flags & flag != 0) == deny)
        .fold(state, |s, &(_, _, bits)| s & !bits)
}

impl Host {
    /// The card's memory as the system accounts it to this process, in
    /// bytes: the budget and the use of the card's own memory, then of the
    /// PC's memory shared with the card (where the system moves what does
    /// not fit on the card).
    #[cfg(test)]
    #[inline]
    pub(crate) fn queue(&self) -> &ID3D12CommandQueue {
        &self.queue
    }

    pub(crate) fn video_memory(&self) -> Option<[u64; 4]> {
        let adapter = self.adapter.as_ref()?;
        let mut own = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: plain queries that fill our structures.
        unsafe {
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut own)
                .ok()?;
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared)
                .ok()?;
        }
        Some([own.Budget, own.CurrentUsage, shared.Budget, shared.CurrentUsage])
    }

    /// A buffer in system memory that the CPU maps (write-back, so reading
    /// it is fast too) and shaders read and write: for host copies of title
    /// memory that shaders write, which upload memory cannot be. Starts in
    /// the common state (buffers move out of it implicitly).
    pub(crate) fn shared_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        MADE[2].fetch_add(1, Ordering::Relaxed);
        MADE[3].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(512).next_multiple_of(512),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        match made {
            Ok(()) => Some((buffer?, data.cast())),
            Err(e) => {
                crate::residency::allocation_error(&e);
                tracing::warn!(error = %e, size, "no shared buffer");
                None
            }
        }
    }

    pub(crate) fn set_residency_priority(&self, object: &impl Interface, high: bool) {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        let enabled = *ENABLED.get_or_init(|| match std::env::var("VICTORY_RESIDENCY_HIGH") {
            Ok(v) => v != "0",
            Err(_) => crate::residency::is_8gb_class(),
        });
        if !enabled || self.warp {
            return;
        }
        let Ok(dev1) = self.device.cast::<ID3D12Device1>() else {
            return;
        };
        let Ok(pageable) = object.cast::<ID3D12Pageable>() else {
            return;
        };
        let priority = if high {
            D3D12_RESIDENCY_PRIORITY_HIGH
        } else {
            D3D12_RESIDENCY_PRIORITY_LOW
        };
        let objects = [Some(pageable)];
        // SAFETY: one live pageable object and one matching priority value.
        let _ = unsafe { dev1.SetResidencyPriority(1, objects.as_ptr(), &priority) };
    }

    /// A device-local buffer shaders may write (unordered access) and indirect
    /// execution may read, starting in the common state.
    pub(crate) fn uav_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(512).next_multiple_of(512),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a device-local buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buffer,
            )
        };
        match made {
            Ok(()) => {
                if let Some(b) = &buffer {
                    self.set_residency_priority(b, true);
                }
                buffer
            }
            Err(e) => {
                crate::residency::allocation_error(&e);
                tracing::warn!(error = %e, size, "no unordered-access buffer");
                None
            }
        }
    }
}

/// For adapters without device-removed data (the software one): the last
/// commands each list of the failed submission noted (diagnostics, with
/// `VICTORY_D3D12_DRED`).
fn last_notes(runs: &[&HostList]) -> String {
    #[cfg(feature = "diagnostics")]
    {
        let mut text = String::new();
        for (i, r) in runs.iter().enumerate() {
            let notes = r.notes.lock().unwrap_or_else(|e| e.into_inner());
            for (n, _) in notes.iter().rev().take(6).rev() {
                text.push_str(&format!("; list {i} of {}, of its {}: {n}", runs.len(), notes.len()));
            }
        }
        text
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        let _ = runs;
        String::new()
    }
}

/// Formats the last 32 recorded high-level GPU commands on each in-flight list
/// (always available in release builds, zero steady-state allocations).
fn last_ops(runs: &[&HostList]) -> String {
    let mut text = String::new();
    for (i, r) in runs.iter().enumerate() {
        let ops = r.ops.lock().unwrap_or_else(|e| e.into_inner());
        if ops.total == 0 {
            continue;
        }
        let tail = ops.dump();
        text.push_str(&format!(
            "; ops #{i} (total {}): [{}]",
            ops.total,
            tail.join(" -> ")
        ));
        #[cfg(not(feature = "diagnostics"))]
        {
            let markers = r.dred_markers.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(bc) = r.live_bc.get().and_then(|o| o.as_ref()) {
                let (started, finished, gpu_gen) = bc.read();
                let cur_gen = r.bc_gen.load(Ordering::Relaxed);
                let total = markers.len();
                let name_of = |seq: u32| -> &str {
                    if seq == 0 {
                        "<none>"
                    } else {
                        markers
                            .get((seq - 1) as usize)
                            .map(String::as_str)
                            .unwrap_or("<oob>")
                    }
                };
                text.push_str(&format!(
                    "; live_bc #{i}: gen={gpu_gen}/{cur_gen} started=#{started}/{total} ({}) finished=#{finished}/{total} ({})",
                    name_of(started),
                    name_of(finished),
                ));
                if gpu_gen == cur_gen && !markers.is_empty() {
                    let focus_lo = finished.saturating_sub(2) as usize;
                    let focus_hi = ((started.max(finished + 1) as usize) + 2).min(total);
                    if focus_lo < focus_hi {
                        let win: Vec<String> = (focus_lo..focus_hi)
                            .map(|idx| format!("#{}: {}", idx + 1, markers[idx]))
                            .collect();
                        text.push_str(&format!(" window=[{}]", win.join(" -> ")));
                    }
                }
            }
            if !markers.is_empty() {
                let head_n = markers.len().min(28);
                text.push_str(&format!(
                    "; markers #{i} (total {}, first {head_n}): [{}]",
                    markers.len(),
                    markers[..head_n].join(" -> ")
                ));
            }
            let pm = r.prelude_moves.lock().unwrap_or_else(|e| e.into_inner());
            if !pm.is_empty() {
                let items: Vec<String> = pm
                    .iter()
                    .take(32)
                    .map(|(k, real, first, last)| format!("{k:#x}:{real:#x}->{first:#x}..{last:#x}"))
                    .collect();
                text.push_str(&format!(
                    "; prelude #{i} (total {}): [{}]",
                    pm.len(),
                    items.join(", ")
                ));
            }
        }
    }
    text
}

/// Where the faulting address `va` lies against a range `(start, bytes)` a
/// command reads (diagnostics).
#[cfg(feature = "diagnostics")]
fn fault_in(va: u64, (start, bytes): (u64, u64)) -> String {
    let end = start + bytes;
    if va < start {
        format!(" (fault {:#x} below its source)", start - va)
    } else if va < end {
        format!(" (fault at source +{:#x})", va - start)
    } else {
        format!(" (fault {:#x} past its source's end)", va - end)
    }
}

/// Short human-readable name for common D3D12 DRED auto-breadcrumb ops.
fn breadcrumb_op_name(op: D3D12_AUTO_BREADCRUMB_OP) -> &'static str {
    match op {
        D3D12_AUTO_BREADCRUMB_OP_SETMARKER => "SetMarker",
        D3D12_AUTO_BREADCRUMB_OP_BEGINEVENT => "BeginEvent",
        D3D12_AUTO_BREADCRUMB_OP_ENDEVENT => "EndEvent",
        D3D12_AUTO_BREADCRUMB_OP_DRAWINSTANCED => "DrawInstanced",
        D3D12_AUTO_BREADCRUMB_OP_DRAWINDEXEDINSTANCED => "DrawIndexedInstanced",
        D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT => "ExecuteIndirect",
        D3D12_AUTO_BREADCRUMB_OP_DISPATCH => "Dispatch",
        D3D12_AUTO_BREADCRUMB_OP_COPYBUFFERREGION => "CopyBufferRegion",
        D3D12_AUTO_BREADCRUMB_OP_COPYTEXTUREREGION => "CopyTextureRegion",
        D3D12_AUTO_BREADCRUMB_OP_COPYRESOURCE => "CopyResource",
        D3D12_AUTO_BREADCRUMB_OP_COPYTILES => "CopyTiles",
        D3D12_AUTO_BREADCRUMB_OP_RESOLVESUBRESOURCE => "ResolveSubresource",
        D3D12_AUTO_BREADCRUMB_OP_CLEARRENDERTARGETVIEW => "ClearRTV",
        D3D12_AUTO_BREADCRUMB_OP_CLEARUNORDEREDACCESSVIEW => "ClearUAV",
        D3D12_AUTO_BREADCRUMB_OP_CLEARDEPTHSTENCILVIEW => "ClearDSV",
        D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER => "ResourceBarrier",
        D3D12_AUTO_BREADCRUMB_OP_EXECUTEBUNDLE => "ExecuteBundle",
        D3D12_AUTO_BREADCRUMB_OP_PRESENT => "Present",
        D3D12_AUTO_BREADCRUMB_OP_RESOLVEQUERYDATA => "ResolveQueryData",
        D3D12_AUTO_BREADCRUMB_OP_WRITEBUFFERIMMEDIATE => "WriteBufferImmediate",
        D3D12_AUTO_BREADCRUMB_OP_DISPATCHRAYS => "DispatchRays",
        D3D12_AUTO_BREADCRUMB_OP_DISPATCHMESH => "DispatchMesh",
        _ => "Op",
    }
}

/// Finds the marker text associated with command `i`, looking either at `i`
/// itself (when `i` is `SetMarker`), at `i - 1`, or across an intervening
/// `WriteBufferImmediate` emitted by `HostList::note_dred` at `i - 2`.
fn marker_for<'a>(
    history: &[D3D12_AUTO_BREADCRUMB_OP],
    markers: &'a [(u32, String)],
    i: usize,
) -> Option<&'a str> {
    let at = |idx: usize| -> Option<&str> {
        (history.get(idx) == Some(&D3D12_AUTO_BREADCRUMB_OP_SETMARKER))
            .then(|| markers.iter().find(|(pos, _)| *pos as usize == idx).map(|(_, s)| s.as_str()))
            .flatten()
    };
    if let Some(s) = at(i) {
        return Some(s);
    }
    if let Some(prev) = i.checked_sub(1) {
        if let Some(s) = at(prev) {
            return Some(s);
        }
        if history.get(prev) == Some(&D3D12_AUTO_BREADCRUMB_OP_WRITEBUFFERIMMEDIATE)
            && let Some(prev2) = prev.checked_sub(1)
            && let Some(s) = at(prev2)
        {
            return Some(s);
        }
    }
    None
}

/// The commands that may have been running where a list stopped at
/// command `done`: both those between the barriers around it and the raw
/// cross-barrier window `history[done-8..=done+2]` with op names and markers,
/// so barrier-isolated commands (such as an internal `CopyTextureRegion` after
/// a `DispatchMesh`) always expose their preceding work and markers.
fn in_flight(history: &[D3D12_AUTO_BREADCRUMB_OP], markers: &[(u32, String)], done: usize) -> String {
    let barrier = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER;
    let from = history[..done].iter().rposition(barrier).map_or(0, |b| b + 1);
    let to = history[done..]
        .iter()
        .position(barrier)
        .map_or(history.len(), |b| (done + b).max(done + 1));
    let mut text = format!(", commands {from}..{to} between its barriers:");
    let mut shown = 0;
    // From just before the command the GPU had not finished: the first
    // twelve after the barrier named draws long done when a list of 79
    // mesh draws stopped at its 45th (run 41).
    for i in from.max(done.saturating_sub(8))..to {
        let op = history[i];
        if op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER || shown == 12 {
            continue;
        }
        shown += 1;
        let marker = marker_for(history, markers, i).unwrap_or("no marker");
        text.push_str(&format!(
            "; command {i} (op {}/{}): {marker}",
            op.0,
            breadcrumb_op_name(op)
        ));
    }
    // Always append the cross-barrier window `done-8..done+3` (i.e. `done-8..=done+2`)
    // so barriers never hide the preceding draw/dispatch or subsequent marker.
    let win_lo = done.saturating_sub(8);
    let win_hi = (done + 3).min(history.len());
    text.push_str(&format!("; window[{win_lo}..{win_hi}]: ["));
    for (idx, i) in (win_lo..win_hi).enumerate() {
        if idx > 0 {
            text.push_str(" -> ");
        }
        let op = history[i];
        let tag = if i == done { ">>" } else { "" };
        if op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER {
            let label = marker_for(history, markers, i).unwrap_or("?");
            text.push_str(&format!("{tag}#{i}:SetMarker({label})"));
        } else if let Some(label) = marker_for(history, markers, i) {
            text.push_str(&format!(
                "{tag}#{i}:{}({})[{label}]",
                breadcrumb_op_name(op),
                op.0
            ));
        } else {
            text.push_str(&format!("{tag}#{i}:{}({})", breadcrumb_op_name(op), op.0));
        }
    }
    text.push(']');
    text
}

pub(crate) fn transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer; the barrier never releases it.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// A window of the given client size, owned by its own message thread.
fn window(width: u32, height: u32) -> windows::core::Result<HWND> {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("victory-window".into())
        .spawn(move || {
            let made = make_window(width, height);
            let ok = made.is_ok();
            let _ = sender.send(made.map(|h| h.0 as usize));
            if ok {
                pump();
            }
        })
        .map_err(|_| windows::core::Error::empty())?;
    let hwnd = receiver
        .recv()
        .map_err(|_| windows::core::Error::empty())??;
    Ok(HWND(hwnd as *mut _))
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // SAFETY: the default handling for our window.
    unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
}

fn make_window(width: u32, height: u32) -> windows::core::Result<HWND> {
    const CLASS: PCWSTR = w!("VIctory");
    // SAFETY: registers our class once and creates a window of it.
    unsafe {
        let instance = GetModuleHandleW(None)?;
        let class = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(window_proc),
            hInstance: instance.into(),
            lpszClassName: CLASS,
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            ..Default::default()
        };
        RegisterClassExW(&class);
        let mut rect = RECT {
            left: 0,
            top: 0,
            right: width as i32,
            bottom: height as i32,
        };
        AdjustWindowRect(&mut rect, WS_OVERLAPPEDWINDOW, false)?;
        CreateWindowExW(
            WINDOW_EX_STYLE(0),
            CLASS,
            w!("VIctory"),
            WS_OVERLAPPEDWINDOW | WS_VISIBLE,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            rect.right - rect.left,
            rect.bottom - rect.top,
            None,
            None,
            Some(instance.into()),
            None,
        )
    }
}

fn pump() {
    let mut message = MSG::default();
    // SAFETY: the standard message loop of this thread's window.
    unsafe {
        while GetMessageW(&mut message, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
}

#[cfg(test)]
mod trail {
    /// The trail keeps the newest things, and the report made when the
    /// host device is removed says them and the pipeline library's state
    /// (no card is asked for any of it).
    #[test]
    fn the_removal_report_says_the_newest_things_done() {
        for n in 0..super::TRAIL_MOST + 5 {
            super::trail(|| format!("thing {n} done"));
        }
        let text = super::removal_context();
        assert!(text.contains("the submitting thread was"));
        assert!(text.contains("pipeline library: no call running"));
        assert!(text.contains(&format!("thing {} done", super::TRAIL_MOST + 4)));
        assert!(!text.contains("thing 4 done"), "the oldest entries are dropped");
    }
}

#[cfg(test)]
mod spare {
    use super::Spare;

    /// Kept things come back by size, the last given first, and nothing is
    /// kept past the limit.
    #[test]
    fn kept_things_come_back_by_size_within_the_limit() {
        let mut spare: Spare<u32> = Spare::new();
        assert_eq!(spare.take(4), None);
        assert_eq!(spare.give(1, 4, 10), None);
        assert_eq!(spare.give(2, 1, 10), None);
        assert_eq!(spare.give(3, 4, 10), None);
        assert_eq!(spare.bytes, 9);
        // Past the limit: handed back, nothing changes.
        assert_eq!(spare.give(4, 4, 10), Some(4));
        assert_eq!(spare.bytes, 9);
        assert_eq!(spare.take(2), None, "no thing of that size");
        assert_eq!(spare.take(4), Some(3));
        assert_eq!(spare.take(4), Some(1));
        assert_eq!(spare.take(4), None);
        assert_eq!(spare.take(1), Some(2));
        assert_eq!(spare.bytes, 0);
        assert!(spare.kept.is_empty());
    }
}

#[cfg(test)]
mod batch {   // Batch::texture_due lives here; `mod tests` is already taken at the top of this file
    use super::Batch;

    #[test]
    fn refresh_ranges_preserve_gaps_and_join_touching_ranges() {
        let mut ranges = Vec::new();
        for (from, to) in [(20, 30), (0, 10), (40, 50), (10, 22), (42, 48)] {
            super::Batch::add_range(&mut ranges, from, to);
        }
        assert_eq!(ranges, [(0, 30), (40, 50)]);
    }

    use std::sync::Arc;

    #[test]
    fn a_texture_is_checked_once_per_submission() {
        let mut batch = Batch::default();
        let (a, b) = (Arc::new([0u8; 16]), Arc::new([0u8; 16]));
        // The first list sampling each texture checks it ...
        assert!(batch.texture_due(&a));
        assert!(batch.texture_due(&b));
        // ... later lists of the same submission do not.
        assert!(!batch.texture_due(&a));
        assert!(!batch.texture_due(&a.clone()));
        assert!(!batch.texture_due(&b));
    }

    #[test]
    fn title_writes_make_textures_due_again() {
        let mut batch = Batch::default();
        let a = Arc::new(1u32);
        assert!(batch.texture_due(&a));
        assert!(!batch.texture_due(&a));
        // A copy into title memory or work that may write it may have
        // changed the texture's memory.
        batch.title_written();
        assert!(batch.texture_due(&a));
        assert!(!batch.texture_due(&a));
        // A fresh submission starts over.
        let mut next = Batch::default();
        assert!(next.texture_due(&a));
    }

    /// The hashing a submission does for textures in physical-page memory,
    /// with every list checking the textures it samples (before) and with
    /// each checked once (after). Run with
    /// `cargo test --release -p victory-gpu -- --ignored --nocapture texture_checks`.
    #[test]
    #[ignore = "benchmark"]
    fn texture_checks_per_submission() {
        const TEXTURES: usize = 48;
        const SIZE: usize = 4 << 20;
        const LISTS: usize = 12;
        let textures: Vec<Arc<Vec<u8>>> = (0..TEXTURES)
            .map(|t| Arc::new((0..SIZE).map(|i| (i * 31 + t) as u8).collect()))
            .collect();
        let submit = |dedupe: bool| {
            let mut batch = Batch::default();
            let mut hashed = 0usize;
            let started = std::time::Instant::now();
            for _ in 0..LISTS {
                for t in &textures {
                    if !dedupe || batch.texture_due(t) {
                        std::hint::black_box(blake3::hash(t));
                        hashed += 1;
                    }
                }
            }
            (started.elapsed(), hashed)
        };
        submit(false); // warm up
        let (before, n_before) = submit(false);
        let (after, n_after) = submit(true);
        assert_eq!((n_before, n_after), (TEXTURES * LISTS, TEXTURES));
        println!(
            "{LISTS} lists sampling {TEXTURES} textures of {} MiB: \
             before {n_before} hashes in {before:?}, after {n_after} in {after:?} ({:.1}x)",
            SIZE >> 20,
            before.as_secs_f64() / after.as_secs_f64()
        );
    }

    #[test]
    fn vram_idle_ms_scales_with_pressure() {
        use super::vram_idle_ms;
        let gib = 1024 * 1024 * 1024;
        // Normal (< 75%)
        assert_eq!(vram_idle_ms(Some([10 * gib, 0, 0, 0])), 5_000);
        assert_eq!(vram_idle_ms(Some([10 * gib, 7 * gib, 0, 0])), 5_000);
        assert_eq!(vram_idle_ms(Some([100, 74, 0, 0])), 5_000);
        // Moderate (75%..85%)
        assert_eq!(vram_idle_ms(Some([100, 75, 0, 0])), 2_500);
        assert_eq!(vram_idle_ms(Some([100, 84, 0, 0])), 2_500);
        // High (>= 85%, including over-budget)
        assert_eq!(vram_idle_ms(Some([100, 85, 0, 0])), 1_000);
        assert_eq!(vram_idle_ms(Some([10 * gib, 12 * gib, 0, 0])), 1_000);
        // Missing or zero budget falls back to normal
        assert_eq!(vram_idle_ms(None), 5_000);
        assert_eq!(vram_idle_ms(Some([0, 100, 0, 0])), 5_000);
    }

    #[test]
    fn ram_idle_ms_scales_with_pressure() {
        use super::ram_idle_ms;
        let gib = 1024 * 1024 * 1024;
        // Normal (>= 4 GiB)
        assert_eq!(ram_idle_ms(Some(8 * gib)), 10_000);
        assert_eq!(ram_idle_ms(Some(4 * gib)), 10_000);
        // Moderate (2 GiB..4 GiB)
        assert_eq!(ram_idle_ms(Some(4 * gib - 1)), 5_000);
        assert_eq!(ram_idle_ms(Some(2 * gib)), 5_000);
        // High (< 2 GiB)
        assert_eq!(ram_idle_ms(Some(2 * gib - 1)), 2_000);
        assert_eq!(ram_idle_ms(Some(0)), 2_000);
        // Missing falls back to normal
        assert_eq!(ram_idle_ms(None), 10_000);
    }

    #[cfg(not(feature = "diagnostics"))]
    #[test]
    fn write_buffer_immediate_live_breadcrumb_tracks_progress_on_gpu() {
        let Some(h) = super::host() else {
            return;
        };
        let list = h.make_list().expect("make_list");
        let bc = list.live_bc().expect("WriteBufferImmediate LiveBreadcrumb must init on Arc/D3D12");
        let cur_gen = list.bc_gen.load(std::sync::atomic::Ordering::Relaxed);
        let params = [
            super::D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
                Dest: bc.gpu_va + 8,
                Value: cur_gen,
            },
            super::D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
                Dest: bc.gpu_va,
                Value: 7,
            },
            super::D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
                Dest: bc.gpu_va + 4,
                Value: 7,
            },
        ];
        let modes = [
            super::D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_IN,
            super::D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_IN,
            super::D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT,
        ];
        bc.write(&params, &modes);
        list.close();
        h.execute(&[&list]);
        let (started, finished, gpu_gen) = bc.read();
        assert_eq!((started, finished, gpu_gen), (7, 7, cur_gen));
    }

    #[test]
    fn in_flight_prints_cross_barrier_window_and_marker_across_wbi() {
        use windows::Win32::Graphics::Direct3D12::*;
        let history = [
            D3D12_AUTO_BREADCRUMB_OP_SETMARKER,            // 0
            D3D12_AUTO_BREADCRUMB_OP_WRITEBUFFERIMMEDIATE, // 1
            D3D12_AUTO_BREADCRUMB_OP_DISPATCHMESH,         // 2
            D3D12_AUTO_BREADCRUMB_OP_WRITEBUFFERIMMEDIATE, // 3 (note_dred_done)
            D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER,      // 4
            D3D12_AUTO_BREADCRUMB_OP_SETMARKER,            // 5
            D3D12_AUTO_BREADCRUMB_OP_WRITEBUFFERIMMEDIATE, // 6
            D3D12_AUTO_BREADCRUMB_OP_COPYTEXTUREREGION,    // 7 (done)
            D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER,      // 8
            D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT,      // 9
        ];
        let markers = vec![
            (0u32, "mesh 1 [ba8d, b375]".to_owned()),
            (5u32, "tex_upload 128x128".to_owned()),
        ];
        let report = super::in_flight(&history, &markers, 7);
        assert!(
            report.contains("command 7 (op 8/CopyTextureRegion): tex_upload 128x128"),
            "missing WBI-bridged marker on CopyTextureRegion: {report}"
        );
        assert!(
            report.contains("#2:DispatchMesh(42)[mesh 1 [ba8d, b375]]"),
            "missing preceding DispatchMesh across barrier: {report}"
        );
        assert!(
            report.contains(">>#7:CopyTextureRegion(8)[tex_upload 128x128]"),
            "missing highlighted stopped op in cross-barrier window: {report}"
        );
        assert!(
            report.contains("#9:ExecuteIndirect(5)"),
            "missing trailing op up to done+2 across barrier: {report}"
        );
    }

    #[test]
    fn upload_pool_budget_keeps_16mib_under_soft_vram_pressure() {
        use super::upload_pool_budget_for;
        assert_eq!(upload_pool_budget_for(false, false, false, false, false, false), 0);
        assert_eq!(upload_pool_budget_for(true, true, false, false, false, false), 0);
        // `UPLOAD_POOL` is 100% system RAM (0 bytes dedicated VRAM), so VRAM-only
        // pressure keeps 16 MiB while host RAM/commit pressure drops to 0.
        assert_eq!(
            upload_pool_budget_for(true, false, true, false, true, false),
            16 << 20
        );
        assert_eq!(upload_pool_budget_for(true, false, false, true, false, false), 0);
        assert_eq!(
            upload_pool_budget_for(true, false, false, false, true, false),
            16 << 20
        );
        assert_eq!(
            upload_pool_budget_for(true, false, false, false, false, true),
            64 << 20
        );
        assert_eq!(
            upload_pool_budget_for(true, false, false, false, false, false),
            128 << 20
        );
    }

    #[test]
    fn spare_chunk_cap_retains_system_ram_under_vram_only_pressure() {
        use super::{SPARE_MOST, spare_chunk_cap_for};
        assert_eq!(spare_chunk_cap_for(true, false, false, false), 0);
        assert_eq!(spare_chunk_cap_for(false, true, false, false), 16 << 20);
        assert_eq!(spare_chunk_cap_for(false, false, true, false), 64 << 20);
        assert_eq!(spare_chunk_cap_for(false, false, false, true), 64 << 20);
        assert_eq!(spare_chunk_cap_for(false, false, false, false), SPARE_MOST);
    }

    #[test]
    fn landed_retire_bypasses_pending_queue_and_drops_cleanly() {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };
        if super::bury_lag_active() {
            return;
        }
        struct DropCount(Arc<AtomicUsize>);
        impl Drop for DropCount {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::AcqRel);
            }
        }
        let dropped = Arc::new(AtomicUsize::new(0));
        let pending_before = super::RETIRED_PENDING[0].load(Ordering::Relaxed);
        // Simulate in-flight submissions so ordinary `retire` would enqueue into `RETIRED`.
        super::STARTED.fetch_add(1, Ordering::AcqRel);
        super::with_landed_retire(|| {
            for _ in 0..80 {
                super::retire(DropCount(dropped.clone()));
            }
        });
        let pending_after = super::RETIRED_PENDING[0].load(Ordering::Relaxed);
        super::FINISHED.fetch_add(1, Ordering::AcqRel);
        assert_eq!(
            pending_after, pending_before,
            "with_landed_retire must not add already-landed drops to RETIRED_PENDING"
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while dropped.load(Ordering::Acquire) < 80 && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert_eq!(dropped.load(Ordering::Acquire), 80);
    }

    #[test]
    fn meter_five_second_telemetry_divisor_accumulates_across_windows() {
        let mut meter = super::Meter::new();
        // Simulate 5 one-second windows of 12 frames each (60 frames total).
        for _ in 0..5 {
            for _ in 0..12 {
                meter.frames += 1;
                meter.logged_frames += 1;
            }
            // 1s window resets `frames`, NOT `logged_frames`.
            let one_sec_frames = f64::from(meter.frames);
            assert_eq!(one_sec_frames, 12.0);
            meter.frames = 0;
        }
        assert_eq!(meter.take_logged_frames(), 60.0);
        // Empty window clamps cleanly to 1.0 (never divides by zero).
        assert_eq!(meter.take_logged_frames(), 1.0);
    }

    #[test]
    fn wait_for_slots_returns_immediately_when_impossible_or_idle() {
        use std::ffi::OsStr;
        assert!(super::parse_dynamic_wait(None));
        assert!(super::parse_dynamic_wait(Some(OsStr::new("1"))));
        assert!(!super::parse_dynamic_wait(Some(OsStr::new("0"))));

        assert_eq!(super::parse_dynamic_wait_ms(None), 500);
        assert_eq!(super::parse_dynamic_wait_ms(Some("1")), 10);
        assert_eq!(super::parse_dynamic_wait_ms(Some("9999")), 1500);
        assert_eq!(super::parse_dynamic_wait_ms(Some("250")), 250);

        let mut calls = 0u32;
        assert_eq!(
            super::wait_for_slots::<u32>(0, 128, || {
                calls += 1;
                Some(1)
            }),
            None
        );
        assert_eq!(calls, 0, "need == 0 must not invoke try_take");

        assert_eq!(
            super::wait_for_slots::<u32>(256, 128, || {
                calls += 1;
                Some(1)
            }),
            None
        );
        assert_eq!(calls, 0, "need > cap must not invoke try_take");

        // With empty line and empty queue, wait_for_slots must return None immediately without hanging.
        let _ = super::host();
        if super::line().line.is_empty()
            && !super::line().settling
            && super::line().landed.is_empty()
            && crate::queue::queued() == 0
        {
            let started = std::time::Instant::now();
            let got: Option<u32> = super::wait_for_slots(4, 128, || {
                calls += 1;
                None
            });
            assert_eq!(got, None);
            assert_eq!(calls, 1);
            assert!(started.elapsed() < std::time::Duration::from_millis(50));
        }
    }
}

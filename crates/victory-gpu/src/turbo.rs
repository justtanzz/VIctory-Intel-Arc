//! Zero-dependency CPU acceleration primitives (`turbo.rs`):
//!
//! 1. **Inline `FxHasher` (`FastMap` / `FastSet`)**: non-cryptographic
//!    multiply-shift hasher replacing SipHash-1-3 on hot integer/pointer maps.
//! 2. **AVX2 256-bit zero-page scanner (`is_all_zero`)**: runtime-detected
//!    128-byte unrolled SIMD zero checks with scalar fallback.
//! 3. **Persistent zero-spawn worker pool (`parallel_for`)**: `std`-only
//!    re-entrant-safe parallel loop (`VICTORY_TURBO_THREADS`) eliminating
//!    per-batch OS thread spawn overhead.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

/// Fast non-cryptographic multiply-shift hasher for integer/pointer/tuple keys.
#[derive(Default)]
pub(crate) struct FxHasher(u64);

const FX_K: u64 = 0x517c_c1b7_2722_0a95;

impl FxHasher {
    #[inline(always)]
    fn mix(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(FX_K);
    }
}

impl Hasher for FxHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline(always)]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            self.mix(u64::from_ne_bytes(bytes[..8].try_into().unwrap()));
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            self.mix(u64::from(u32::from_ne_bytes(bytes[..4].try_into().unwrap())));
            bytes = &bytes[4..];
        }
        for &b in bytes {
            self.mix(u64::from(b));
        }
    }
    #[inline(always)]
    fn write_u8(&mut self, i: u8) {
        self.mix(u64::from(i));
    }
    #[inline(always)]
    fn write_u32(&mut self, i: u32) {
        self.mix(u64::from(i));
    }
    #[inline(always)]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }
    #[inline(always)]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }
}

pub(crate) type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;
pub(crate) type FastSet<K> = HashSet<K, BuildHasherDefault<FxHasher>>;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn is_all_zero_avx2(data: &[u8]) -> bool {
    use std::arch::x86_64::*;

    let len = data.len();
    let ptr = data.as_ptr();
    let mut i = 0usize;
    while i + 128 <= len {
        // SAFETY: `i + 128 <= len` guarantees 128 readable bytes from `ptr + i`.
        let (v0, v1, v2, v3) = unsafe {
            (
                _mm256_loadu_si256(ptr.add(i).cast::<__m256i>()),
                _mm256_loadu_si256(ptr.add(i + 32).cast::<__m256i>()),
                _mm256_loadu_si256(ptr.add(i + 64).cast::<__m256i>()),
                _mm256_loadu_si256(ptr.add(i + 96).cast::<__m256i>()),
            )
        };
        let any = _mm256_or_si256(_mm256_or_si256(v0, v1), _mm256_or_si256(v2, v3));
        if _mm256_testz_si256(any, any) == 0 {
            return false;
        }
        i += 128;
    }
    while i + 32 <= len {
        // SAFETY: `i + 32 <= len` guarantees 32 readable bytes from `ptr + i`.
        let v = unsafe { _mm256_loadu_si256(ptr.add(i).cast::<__m256i>()) };
        if _mm256_testz_si256(v, v) == 0 {
            return false;
        }
        i += 32;
    }
    data[i..].iter().all(|&b| b == 0)
}

/// Fast SIMD check whether every byte in `data` is zero.
#[inline]
pub(crate) fn is_all_zero(data: &[u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if data.len() >= 64 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: runtime AVX2 feature check succeeded.
            return unsafe { is_all_zero_avx2(data) };
        }
    }
    data.iter().all(|&b| b == 0)
}

struct Pool {
    workers: usize,
    busy: AtomicBool,
    state: Mutex<PoolState>,
    wake_workers: Condvar,
    wake_caller: Condvar,
}

struct PoolState {
    epoch: u64,
    fn_ptr: usize,
    fn_meta: usize,
    len: usize,
    active: usize,
    done: usize,
    panics: Vec<Box<dyn std::any::Any + Send>>,
}

static POOL_NEXT: AtomicUsize = AtomicUsize::new(0);
static POOL: OnceLock<Pool> = OnceLock::new();
static HELPERS_STARTED: OnceLock<usize> = OnceLock::new();

/// Hard upper bound on turbo workers: past this the per-frame work (a few
/// hundred command lists) and memory bandwidth stop scaling.
const MAX_TURBO_THREADS: usize = 16;

/// Default turbo pool size from the logical CPU count.
///
/// The pool's caller thread takes part in every `parallel_for`, and the
/// encode work is bursty (frame-synchronous), so idle OS/audio threads
/// preempt cheaply: on small CPUs every logical CPU is used. On bigger CPUs
/// a couple are left free for the render/submit thread, DirectStorage
/// workers and the OS, since the encode loop is memory-bound and gains
/// little past ~16 threads.
///   1-2 logical CPUs  -> all of them
///   3-16              -> all but 2 (leaves room for title, DirectStorage, submitter)
///   17+               -> all but 4, at most 16
fn default_turbo_threads(logical_cpus: usize) -> usize {
    let n = logical_cpus.max(1);
    let workers = match n {
        1..=2 => n,
        3..=16 => n - 2,
        _ => n - 4,
    };
    workers.clamp(1, MAX_TURBO_THREADS)
}

fn worker_count() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        let default = std::thread::available_parallelism()
            .map_or(4, |n| default_turbo_threads(n.get()));
        std::env::var("VICTORY_TURBO_THREADS")
            .ok()
            .and_then(|v| {
                let t = v.trim();
                if t.is_empty() || t.eq_ignore_ascii_case("auto") {
                    None
                } else {
                    t.parse::<usize>().ok()
                }
            })
            .unwrap_or(default)
            .clamp(1, MAX_TURBO_THREADS)
    })
}

fn pool() -> &'static Pool {
    POOL.get_or_init(|| Pool {
        workers: worker_count(),
        busy: AtomicBool::new(false),
        state: Mutex::new(PoolState {
            epoch: 0,
            fn_ptr: 0,
            fn_meta: 0,
            len: 0,
            active: 0,
            done: 0,
            panics: Vec::new(),
        }),
        wake_workers: Condvar::new(),
        wake_caller: Condvar::new(),
    })
}

fn ensure_helpers(p: &Pool) -> usize {
    *HELPERS_STARTED.get_or_init(|| {
        let mut helpers = 0;
        for id in 0..p.workers.saturating_sub(1) {
            let name = format!("victory-turbo-{id}");
            match std::thread::Builder::new().name(name.clone()).spawn(move || {
                crate::cores::keep_helper_on_fast_cores(&name);
                worker_loop();
            }) {
                Ok(_) => helpers += 1,
                Err(error) => tracing::warn!(%error, id, "could not start turbo helper"),
            }
        }
        tracing::info!(
            threads = helpers + 1,
            "persistent turbo worker pool active (VICTORY_TURBO_THREADS)"
        );
        helpers
    })
}

fn run_job(len: usize, f: &(impl Fn(usize) + Sync + ?Sized)) -> std::thread::Result<()> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        loop {
            let idx = POOL_NEXT.fetch_add(1, Ordering::Relaxed);
            if idx >= len {
                break;
            }
            f(idx);
        }
    }))
}

fn worker_loop() {
    let p = pool();
    let mut seen_epoch = 0u64;
    loop {
        let (fn_ptr, fn_meta, len, epoch) = {
            let mut st = p.state.lock().unwrap_or_else(|e| e.into_inner());
            while st.epoch == seen_epoch || st.active == 0 {
                st = p.wake_workers.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            seen_epoch = st.epoch;
            (st.fn_ptr, st.fn_meta, st.len, st.epoch)
        };
        // SAFETY: `parallel_for` keeps the fat pointer's closure alive until
        // every helper increments `st.done == st.active` for this `epoch`.
        let f: &(dyn Fn(usize) + Sync) = unsafe { std::mem::transmute([fn_ptr, fn_meta]) };
        let result = run_job(len, f);
        let mut st = p.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.epoch == epoch {
            if let Err(payload) = result {
                st.panics.push(payload);
            }
            st.done += 1;
            if st.done >= st.active {
                p.wake_caller.notify_one();
            }
        }
    }
}

/// Runs `f(0..len)` across persistent worker threads plus the calling thread.
/// Re-entrant or tiny (`len <= 1`) calls run inline with zero deadlock risk.
pub(crate) fn parallel_for<F: Fn(usize) + Sync>(len: usize, f: F) {
    if len <= 1 {
        for i in 0..len {
            f(i);
        }
        return;
    }
    let p = pool();
    let helpers = ensure_helpers(p);
    if helpers == 0
        || p.busy
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
    {
        for i in 0..len {
            f(i);
        }
        return;
    }

    let dyn_f: &(dyn Fn(usize) + Sync) = &f;
    // SAFETY: trait object reference has the layout of two `usize` words.
    let [fn_ptr, fn_meta]: [usize; 2] = unsafe { std::mem::transmute(dyn_f) };
    POOL_NEXT.store(0, Ordering::Release);
    {
        let mut st = p.state.lock().unwrap_or_else(|e| e.into_inner());
        st.epoch = st.epoch.wrapping_add(1).max(1);
        st.fn_ptr = fn_ptr;
        st.fn_meta = fn_meta;
        st.len = len;
        st.active = helpers;
        st.done = 0;
        p.wake_workers.notify_all();
    }

    let result = run_job(len, &f);
    let panics = {
        let mut st = p.state.lock().unwrap_or_else(|e| e.into_inner());
        while st.done < st.active {
            st = p.wake_caller.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        st.active = 0;
        std::mem::take(&mut st.panics)
    };
    p.busy.store(false, Ordering::Release);
    if let Some(payload) = result.err().or_else(|| panics.into_iter().next()) {
        std::panic::resume_unwind(payload);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_map_and_set_work() {
        let mut map: FastMap<usize, u32> = FastMap::default();
        for i in 0..256 {
            map.insert(i * 17, i as u32);
        }
        for i in 0..256 {
            assert_eq!(map.get(&(i * 17)), Some(&(i as u32)));
        }
        let mut set: FastSet<(usize, usize, usize)> = FastSet::default();
        assert!(set.insert((1, 2, 3)));
        assert!(!set.insert((1, 2, 3)));
    }

    #[test]
    fn is_all_zero_detects_nonzero_at_every_position() {
        let mut buf = vec![0u8; 4096 + 19];
        assert!(is_all_zero(&buf));
        for pos in [0, 1, 31, 32, 63, 64, 127, 128, 1024, buf.len() - 1] {
            buf[pos] = 1;
            assert!(!is_all_zero(&buf), "missed byte at {pos}");
            buf[pos] = 0;
        }
    }

    #[test]
    fn parallel_for_recovers_after_panic() {
        let panic = std::panic::catch_unwind(|| {
            parallel_for(64, |_| std::panic::panic_any(17_u32));
        })
        .unwrap_err();
        assert_eq!(panic.downcast_ref::<u32>(), Some(&17));

        let hits = AtomicUsize::new(0);
        parallel_for(64, |_| {
            hits.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(hits.load(Ordering::Relaxed), 64);
    }

    #[test]
    fn parallel_for_visits_every_index_once_and_handles_reentrancy() {
        let hits: Vec<AtomicUsize> = (0..128).map(|_| AtomicUsize::new(0)).collect();
        parallel_for(hits.len(), |i| {
            // Re-entrant nested call must run inline without deadlocking.
            let sum = AtomicUsize::new(0);
            parallel_for(4, |j| {
                sum.fetch_add(j, Ordering::Relaxed);
            });
            assert_eq!(sum.load(Ordering::Relaxed), 6);
            hits[i].fetch_add(1, Ordering::Relaxed);
        });
        assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
    }

    #[test]
    fn default_turbo_threads_scales_for_6_to_24_logical_cpus() {
        assert_eq!(default_turbo_threads(1), 1);
        assert_eq!(default_turbo_threads(2), 2);
        assert_eq!(default_turbo_threads(4), 2);
        assert_eq!(default_turbo_threads(6), 4);
        assert_eq!(default_turbo_threads(8), 6);
        assert_eq!(default_turbo_threads(12), 10);
        assert_eq!(default_turbo_threads(16), 14);
        assert_eq!(default_turbo_threads(24), 16);
        assert_eq!(default_turbo_threads(32), 16);
    }
}

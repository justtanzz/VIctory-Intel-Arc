//! Pooled D3D12 heaps for title-filled textures (`CreatePlacedResource`) and
//! staging upload buffers, ported from `_ref_cgbj/crates/victory-gpu/src/pool.rs`
//! and calibrated for 8 GB VRAM GPUs (Intel Arc A580).
//!
//! Key 8 GB Arc A580 calibrations vs upstream `_ref_cgbj`:
//! - Uses size-tiered blocks (`4 MiB` small `<=64 KiB`, `8 MiB` medium `<=512 KiB`,
//!   `16 MiB` large `<=8 MiB`) on `<= 8.5 GiB` VRAM cards so long-lived small
//!   textures cannot pin `16 MiB` heaps holding transient world textures.
//! - Places allocations using densest-block-first + best-fit range selection so
//!   sparse (`<25%` used) blocks drain to empty and collapse promptly instead of
//!   being re-pinned by first-fit.
//! - Caps idle spare texture blocks at `SPARE_8GB_MAX = 2` (`0` under VRAM or host
//!   RAM pressure), dropping largest empty blocks first.
//! - Caps idle staging blocks on `<= 32 GiB` RAM hosts (`2` normal, `1` under
//!   pressure, `0` under critical commit).
//! - Marks every placed texture with whether its slice was reused (`reused`) so
//!   the caller emits an Aliasing Barrier and full initialization (`Copy` /
//!   `DiscardResource`) to preserve Intel Xe-HPG ULC compression.
//! - `VICTORY_TEXTURE_POOL=0` disables pooling and uses committed resources.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// Small-texture tier block size on `<= 8.5 GiB` GPUs (`<= 64 KiB` pieces -> 4 MiB heaps).
const BLOCK_8GB_SMALL: u64 = 4 << 20;
/// Medium-texture tier block size on `<= 8.5 GiB` GPUs (`<= 512 KiB` pieces -> 8 MiB heaps).
const BLOCK_8GB_MEDIUM: u64 = 8 << 20;
/// Large-texture tier / max block size for `<= 8.5 GiB` VRAM GPUs (16 MiB).
const BLOCK_8GB: u64 = 16 << 20;
/// Small-texture tier block size on `> 8.5 GiB` GPUs (8 MiB).
const BLOCK_LARGE_SMALL: u64 = 8 << 20;
/// Medium-texture tier block size on `> 8.5 GiB` GPUs (16 MiB).
const BLOCK_LARGE_MEDIUM: u64 = 16 << 20;
/// Large-texture tier / max block size for `> 8.5 GiB` GPUs (64 MiB).
const BLOCK_LARGE: u64 = 64 << 20;

/// Piece-size upper bounds for texture pool tiers 0 (small) and 1 (medium).
const TIER_SMALL_MAX: u64 = 64 << 10;
const TIER_MEDIUM_MAX: u64 = 512 << 10;
/// Max free-pool headroom credit subtracted from DXGI `used` on 8 GB GPUs so
/// fragmented heap holes can never hide real VRAM overflow past hard ceiling.
const TEXTURE_ROOM_8GB_CREDIT_CAP: u64 = 128 << 20;

/// Minimum empty texture blocks kept under normal conditions.
const SPARE_MIN: usize = 1;
/// Max empty texture blocks kept on 8 GB VRAM GPUs.
const SPARE_8GB_MAX: usize = 2;
/// Max empty texture blocks kept on `> 8.5 GiB` GPUs (`16` blocks).
const SPARE_LARGE_MAX: usize = 16;
/// Initial empty staging upload blocks cap before runtime VRAM-tier initialization
/// (configurable via `VICTORY_STAGING_KEPT`).
const STAGING_KEPT: usize = 4;

static SPARES: AtomicUsize = AtomicUsize::new(SPARE_MIN);
static BLOCKS_REFUSED: AtomicU64 = AtomicU64::new(0);
static FAST_RECLAIM: AtomicBool = AtomicBool::new(false);

/// Selects `(tier_id, heap_block_bytes)` for a non-RT/DS/MSAA texture allocation.
/// Strictly preserves `4 KiB` / `64 KiB` placement alignment (`> 64 KiB` falls back).
fn texture_tier_for(len: u64, align: u64, is_8gb: bool) -> Option<(u8, u64)> {
    const MAX_NON_MSAA_ALIGN: u64 = 64 << 10;
    if len == 0 || align > MAX_NON_MSAA_ALIGN {
        return None;
    }
    let (small, medium, large) = if is_8gb {
        (BLOCK_8GB_SMALL, BLOCK_8GB_MEDIUM, BLOCK_8GB)
    } else {
        (BLOCK_LARGE_SMALL, BLOCK_LARGE_MEDIUM, BLOCK_LARGE)
    };
    if len <= TIER_SMALL_MAX {
        Some((0, small))
    } else if len <= TIER_MEDIUM_MAX {
        Some((1, medium))
    } else if len <= large / 2 {
        Some((2, large))
    } else {
        None
    }
}

fn staging_kept_cap() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("VICTORY_STAGING_KEPT")
            .ok()
            .and_then(|v| {
                let t = v.trim();
                if t.is_empty() || t.eq_ignore_ascii_case("auto") {
                    None
                } else {
                    t.parse::<usize>().ok()
                }
            })
            .map(|v| v.clamp(0, 24))
            .unwrap_or_else(|| crate::residency::active_vram_tier().default_staging_kept())
    })
}

/// Whether new texture pool blocks are gated at the VRAM budget ceiling
/// (`VICTORY_POOL_GATE=1` by default; `=0` disables). Reusing already-allocated
/// blocks continues even when the gate blocks growing new heap blocks.
pub(crate) fn gate() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_POOL_GATE").is_none_or(|v| v != "0"))
}

/// Active block size (locked once on first pool allocation so every block in a
/// pool has a uniform size).
pub(crate) fn block_bytes() -> u64 {
    static SIZE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *SIZE.get_or_init(|| {
        if crate::residency::is_8gb_class() {
            BLOCK_8GB
        } else {
            BLOCK_LARGE
        }
    })
}

/// Staging upload block size (`VICTORY_STAGING_BLOCK_MB`, default `auto` by VRAM tier /
/// host RAM: `8 MiB` on `<= 8.5 GiB` or `<= 32 GiB` RAM, `16 MiB` on larger GPUs).
pub(crate) fn staging_block_bytes() -> u64 {
    static SIZE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *SIZE.get_or_init(|| {
        if let Some(mb) = std::env::var("VICTORY_STAGING_BLOCK_MB")
            .ok()
            .and_then(|v| {
                let t = v.trim();
                if t.is_empty() || t.eq_ignore_ascii_case("auto") {
                    None
                } else {
                    t.parse::<u64>().ok()
                }
            })
        {
            return mb.clamp(4, 64) << 20;
        }
        crate::residency::active_vram_tier().default_staging_block_mb() << 20
    })
}

/// Updates empty-block retention limits and trims idle blocks once per second.
pub(crate) fn room(memory: Option<[u64; 4]>) {
    let host_pressure = crate::residency::pressured();
    let vram_pressure = crate::residency::vram_pressured();
    let vram_critical = crate::residency::vram_critical();
    let keep = crate::host::keep_freed() && !host_pressure && !vram_pressure;
    let limit = spares(memory, keep, crate::residency::is_8gb_class());
    SPARES.store(limit, Ordering::Relaxed);
    let tick = now();
    let finished = crate::host::finished_count();
    let above_80 = used_above_80_soft(memory);
    FAST_RECLAIM.store(above_80, Ordering::Relaxed);
    let rest_ms = texture_rest_ms(vram_pressure, vram_critical, above_80);
    let evicted_textures = TEXTURES
        .try_lock()
        .ok()
        .map(|mut pool| pool.reclaim_with_fence(tick, limit, true, rest_ms, finished));
    drop(evicted_textures);
    let evicted_staging = STAGING.try_lock().ok().map(|mut pool| {
        let staging_cap = staging_kept_cap();
        let staging_limit = if crate::residency::critical_commit() {
            0
        } else if host_pressure {
            1
        } else {
            limit.min(staging_cap)
        };
        pool.reclaim_with_fence(tick, staging_limit, true, 0, finished)
    });
    drop(evicted_staging);
    crate::tiles::trim(vram_pressure || vram_critical);
}

fn used_above_80_soft(memory: Option<[u64; 4]>) -> bool {
    let Some([dxgi_budget, used, ..]) = memory else {
        return false;
    };
    let (soft, _) = crate::residency::vram_ceilings(dxgi_budget);
    soft > 0 && u128::from(used) * 100 >= u128::from(soft) * 80
}

fn texture_rest_ms(vram_pressure: bool, vram_critical: bool, above_80_soft: bool) -> u64 {
    if vram_critical || vram_pressure || above_80_soft {
        0
    } else {
        REST
    }
}

fn spares(memory: Option<[u64; 4]>, keep: bool, is_8gb: bool) -> usize {
    if !keep {
        return 0;
    }
    match memory {
        Some([dxgi_budget, used, ..]) => {
            let soft = crate::residency::effective_vram_soft_ceiling(dxgi_budget);
            if soft > 0 && u128::from(used) * 100 < u128::from(soft) * 85 {
                if is_8gb { SPARE_8GB_MAX } else { SPARE_LARGE_MAX }
            } else if is_8gb {
                0
            } else {
                SPARE_MIN
            }
        }
        None => {
            if is_8gb {
                SPARE_MIN
            } else {
                SPARE_8GB_MAX
            }
        }
    }
}

/// Milliseconds a freed piece rests before reuse so in-flight GPU work finishes.
const REST: u64 = 2500;

fn now() -> u64 {
    crate::host::now_ms()
}

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_POOL").is_none_or(|v| v != "0"))
}

/// Free byte ranges within a single pool block, always coalesced, with O(1) free-byte tracking.
struct Ranges {
    map: BTreeMap<u64, u64>,
    free_bytes: u64,
}

impl Ranges {
    fn new(size: u64) -> Ranges {
        Ranges {
            map: BTreeMap::from([(0, size)]),
            free_bytes: size,
        }
    }

    /// Best-fit aligned sub-range: minimizes leftover slack in the chosen free run,
    /// breaking ties by alignment padding then lowest offset.
    fn best_fit(&self, len: u64, align: u64) -> Option<(u64, u64, u64)> {
        if len == 0 || self.free_bytes < len {
            return None;
        }
        let mut best: Option<((u64, u64, u64), (u64, u64, u64))> = None;
        for (&start, &size) in &self.map {
            if size < len {
                continue;
            }
            let Some(at) = start.checked_next_multiple_of(align) else {
                continue;
            };
            let Some(end) = at.checked_add(len) else {
                continue;
            };
            if end > start + size {
                continue;
            }
            let key = (size - len, at - start, at);
            if best.is_none_or(|(cur, _)| key < cur) {
                best = Some((key, (start, size, at)));
                if key.0 == 0 && key.1 == 0 {
                    break;
                }
            }
        }
        best.map(|(_, found)| found)
    }

    fn take(&mut self, len: u64, align: u64) -> Option<u64> {
        let (start, size, at) = self.best_fit(len, align)?;
        self.map.remove(&start);
        if at > start {
            self.map.insert(start, at - start);
        }
        if at + len < start + size {
            self.map.insert(at + len, start + size - at - len);
        }
        self.free_bytes -= len;
        Some(at)
    }

    fn give(&mut self, mut start: u64, mut len: u64) {
        if len == 0 {
            return;
        }
        self.free_bytes += len;
        if let Some((&before, &size)) = self.map.range(..start).next_back()
            && before + size == start
        {
            self.map.remove(&before);
            (start, len) = (before, len + size);
        }
        if let Some(size) = self.map.remove(&(start + len)) {
            len += size;
        }
        self.map.insert(start, len);
    }

    fn whole(&self, size: u64) -> bool {
        self.free_bytes == size && self.map.get(&0) == Some(&size)
    }

    fn free_bytes(&self) -> u64 {
        self.free_bytes
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Piece {
    block: usize,
    start: u64,
    len: u64,
}

struct Block<B> {
    memory: B,
    free: Ranges,
    size: u64,
    tier: u8,
    /// Live allocated bytes currently held in this block (excludes resting & free).
    held: u64,
    /// End of highest offset ever allocated in this block (above it: virgin memory).
    used_to: u64,
}

/// Snapshot of texture pool occupancy, disjointly partitioning free and reclaiming bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PoolUsage {
    pub(crate) blocks: usize,
    pub(crate) empty: usize,
    pub(crate) live_bytes: u64,
    pub(crate) resting_bytes: u64,
    pub(crate) usable_free: u64,
    pub(crate) sparse_holes: u64,
    pub(crate) pending_reclaim: u64,
}

impl PoolUsage {
    /// Reusable pool credit capped for 8 GB GPUs and zeroed under `vram_critical()`.
    pub(crate) fn usable_credit(self) -> u64 {
        if crate::residency::vram_critical() {
            0
        } else if crate::residency::is_8gb_class() {
            self.usable_free.min(TEXTURE_ROOM_8GB_CREDIT_CAP)
        } else {
            self.usable_free
        }
    }
}

struct Pool<B> {
    blocks: Vec<Option<Block<B>>>,
    resting: VecDeque<(u64, u64, Piece)>,
    total_bytes: u64,
    resting_bytes: u64,
    spare: usize,
    most: usize,
    use_fence: bool,
    retry_growth_at: u64,
    budget_retry_at: u64,
    pending_growth: u64,
}

impl<B: Clone> Pool<B> {
    const fn new(most: usize, use_fence: bool) -> Pool<B> {
        Pool {
            blocks: Vec::new(),
            resting: VecDeque::new(),
            total_bytes: 0,
            resting_bytes: 0,
            spare: 0,
            most,
            use_fence,
            retry_growth_at: 0,
            budget_retry_at: 0,
            pending_growth: 0,
        }
    }

    #[cfg(test)]
    fn take(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        block_size: u64,
        make: impl FnMut() -> Option<B>,
    ) -> Option<(Piece, B, bool)> {
        self.take_in_tier(len, align, now, 0, block_size, make)
    }

    #[cfg(test)]
    fn take_in_tier(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        tier: u8,
        block_size: u64,
        mut make: impl FnMut() -> Option<B>,
    ) -> Option<(Piece, B, bool)> {
        match self.try_existing(len, align, now, tier, block_size) {
            Ok(found) => Some(found),
            Err(true) => self.finish_grow(make(), len, align, now, tier, block_size),
            Err(false) => None,
        }
    }

    fn reserve_growth(&mut self, block_size: u64, limit: u64) -> Option<u64> {
        let reserved = self.pending_growth.checked_add(block_size)?;
        if self.total_bytes.saturating_add(reserved) > limit {
            return None;
        }
        Some(std::mem::replace(&mut self.pending_growth, reserved))
    }

    fn try_existing(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        tier: u8,
        block_size: u64,
    ) -> Result<(Piece, B, bool), bool> {
        if len == 0 || len > block_size / 2 {
            return Err(false);
        }
        let rest_ms = if self.use_fence {
            texture_rest_ms(
                crate::residency::vram_pressured(),
                crate::residency::vram_critical(),
                FAST_RECLAIM.load(Ordering::Relaxed),
            )
        } else {
            0
        };
        let finished = crate::host::finished_count();
        let _ = self.reclaim_with_fence(now, SPARES.load(Ordering::Relaxed), false, rest_ms, finished);
        // Densest-block-first within `tier`: pack into already-busy blocks with the
        // least remaining free space so sparse (<25% used) blocks stop receiving new
        // pieces, drain naturally, and collapse back to D3D12.
        let mut best: Option<(bool, u64, usize)> = None;
        for (i, block) in self.blocks.iter().enumerate() {
            let Some(block) = block else {
                continue;
            };
            if block.tier != tier {
                continue;
            }
            let free = block.free.free_bytes();
            if free < len {
                continue;
            }
            let is_empty = block.free.whole(block.size);
            let key = (is_empty, free, i);
            if best.is_some_and(|cur| key >= cur) {
                continue;
            }
            if block.free.best_fit(len, align).is_some() {
                best = Some(key);
            }
        }
        if let Some((_, _, i)) = best
            && let Some(block) = self.blocks[i].as_mut()
            && let Some(start) = block.free.take(len, align)
        {
            block.held = block.held.saturating_add(len);
            let again = start < block.used_to;
            block.used_to = block.used_to.max(start + len);
            return Ok((Piece { block: i, start, len }, block.memory.clone(), again));
        }
        Err(now >= self.retry_growth_at)
    }

    fn finish_grow(
        &mut self,
        memory: Option<B>,
        len: u64,
        align: u64,
        now: u64,
        tier: u8,
        block_size: u64,
    ) -> Option<(Piece, B, bool)> {
        let Some(memory) = memory else {
            self.retry_growth_at = now.saturating_add(500);
            return None;
        };
        let i = self.add(memory, tier, block_size);
        let block = self.blocks[i].as_mut()?;
        let start = block.free.take(len, align)?;
        block.held = block.held.saturating_add(len);
        let again = start < block.used_to;
        block.used_to = block.used_to.max(start + len);
        Some((Piece { block: i, start, len }, block.memory.clone(), again))
    }

    fn finish_reserved_growth(
        &mut self,
        memory: Option<B>,
        len: u64,
        align: u64,
        now: u64,
        tier: u8,
        block_size: u64,
    ) -> Option<(Piece, B, bool)> {
        self.pending_growth -= block_size;
        self.finish_grow(memory, len, align, now, tier, block_size)
    }

    fn note_refused(&mut self, now: u64) {
        self.retry_growth_at = now.saturating_add(250);
    }

    fn add(&mut self, memory: B, tier: u8, block_size: u64) -> usize {
        let i = match self.blocks.iter().position(Option::is_none) {
            Some(i) => i,
            None => {
                self.blocks.push(None);
                self.blocks.len() - 1
            }
        };
        self.blocks[i] = Some(Block {
            memory,
            free: Ranges::new(block_size),
            size: block_size,
            tier,
            held: 0,
            used_to: 0,
        });
        self.total_bytes = self.total_bytes.saturating_add(block_size);
        i
    }

    fn give(&mut self, piece: Piece, now: u64, fence: u64) {
        if let Some(block) = self.blocks.get_mut(piece.block).and_then(Option::as_mut) {
            block.held = block.held.saturating_sub(piece.len);
        }
        self.resting_bytes = self.resting_bytes.saturating_add(piece.len);
        if self.resting.back().is_some_and(|&(last_t, last_f, _)| {
            last_f > fence || (last_f == fence && last_t > now)
        }) {
            let index = self
                .resting
                .partition_point(|&(t, f, _)| f < fence || (f == fence && t <= now));
            self.resting.insert(index, (now, fence, piece));
            return;
        }
        self.resting.push_back((now, fence, piece));
    }

    fn resting_bytes(&self) -> u64 {
        self.resting_bytes
    }

    fn reclaim_with_fence(
        &mut self,
        now: u64,
        limit: usize,
        sweep: bool,
        rest_ms: u64,
        finished: u64,
    ) -> Vec<Block<B>> {
        let mut any = false;
        while let Some(&(given_at, fence, piece)) = self.resting.front() {
            let ready = finished >= fence && given_at.saturating_add(rest_ms) <= now;
            if !ready {
                break;
            }
            self.resting.pop_front();
            self.resting_bytes = self.resting_bytes.saturating_sub(piece.len);
            if let Some(block) = self.blocks.get_mut(piece.block).and_then(Option::as_mut) {
                block.free.give(piece.start, piece.len);
                any |= block.free.whole(block.size);
            }
        }
        let mut dropped = Vec::new();
        let most = limit.min(self.most);
        let previous = std::mem::replace(&mut self.spare, most);
        if sweep || any || most < previous {
            let mut empty: Vec<(u64, usize)> = self
                .blocks
                .iter()
                .enumerate()
                .filter_map(|(i, b)| {
                    let b = b.as_ref()?;
                    b.free.whole(b.size).then_some((b.size, i))
                })
                .collect();
            if empty.len() > most {
                // Keep the smallest empty blocks first; drop largest (16 MiB / 8 MiB) first.
                empty.sort_unstable();
                dropped.reserve(empty.len() - most);
                for &(size, i) in &empty[most..] {
                    if let Some(block) = self.blocks[i].take() {
                        self.total_bytes = self.total_bytes.saturating_sub(size);
                        dropped.push(block);
                    }
                }
            }
        }
        dropped
    }

    fn usable_free_bytes(&self, exclude_sparse_pct: Option<u64>) -> u64 {
        let mut sum = 0u64;
        for b in self.blocks.iter().flatten() {
            let free = b.free.free_bytes();
            if let Some(pct) = exclude_sparse_pct
                && !b.free.whole(b.size)
                && free.saturating_mul(100) >= b.size.saturating_mul(pct)
            {
                continue;
            }
            sum = sum.saturating_add(free);
        }
        sum
    }

    fn usage(&self, spares_limit: usize) -> PoolUsage {
        let mut out = PoolUsage {
            resting_bytes: self.resting_bytes,
            ..PoolUsage::default()
        };
        let keep_empty = spares_limit.min(self.most);
        let mut empty_sizes: Vec<u64> = Vec::new();
        for b in self.blocks.iter().flatten() {
            out.blocks += 1;
            out.live_bytes = out.live_bytes.saturating_add(b.held);
            if b.held == 0 {
                if b.free.whole(b.size) {
                    out.empty += 1;
                    empty_sizes.push(b.size);
                } else {
                    // Dead block with pieces still in `resting`: will collapse once
                    // fences land; exclude from `usable_free` and `sparse_holes`.
                    out.pending_reclaim = out.pending_reclaim.saturating_add(b.size);
                }
            } else if b.held.saturating_mul(2) >= b.size {
                out.usable_free = out.usable_free.saturating_add(b.free.free_bytes());
            } else {
                out.sparse_holes = out.sparse_holes.saturating_add(b.free.free_bytes());
            }
        }
        if empty_sizes.len() <= keep_empty {
            for size in empty_sizes {
                out.usable_free = out.usable_free.saturating_add(size);
            }
        } else {
            empty_sizes.sort_unstable();
            for &size in &empty_sizes[..keep_empty] {
                out.usable_free = out.usable_free.saturating_add(size);
            }
            for &size in &empty_sizes[keep_empty..] {
                out.pending_reclaim = out.pending_reclaim.saturating_add(size);
            }
        }
        out
    }

    fn block_layout(&self) -> (Vec<u64>, Vec<u64>) {
        let mut live = Vec::with_capacity(self.blocks.len());
        let mut sizes = Vec::with_capacity(self.blocks.len());
        for slot in &self.blocks {
            match slot {
                Some(b) => {
                    live.push(b.held);
                    sizes.push(b.size);
                }
                None => {
                    live.push(0);
                    sizes.push(0);
                }
            }
        }
        (live, sizes)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn blocks(&self) -> usize {
        self.blocks.iter().flatten().count()
    }
}

#[derive(Clone)]
struct Upload(ID3D12Resource, *mut u8);
// SAFETY: each piece has a single owner writing its exclusive subrange.
unsafe impl Send for Upload {}

static TEXTURES: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::new(SPARE_LARGE_MAX, true));
static STAGING: Mutex<Pool<Upload>> = Mutex::new(Pool::new(STAGING_KEPT, false));

fn lock<T>(m: &'static Mutex<T>) -> std::sync::MutexGuard<'static, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

static HELD: AtomicU64 = AtomicU64::new(0);

/// Immediately reusable free bytes inside already-allocated texture pool blocks
/// (excluding resting slices and, on 8 GB / pressured GPUs, sparse draining blocks
/// that are targeted for collapse, capped at `128 MiB` on 8 GB GPUs so fragmented
/// slack cannot mask DXGI VRAM overflow).
pub(crate) fn texture_room() -> u64 {
    if crate::residency::vram_critical() {
        return 0;
    }
    let pressured = crate::residency::vram_pressured();
    let is_8gb = crate::residency::is_8gb_class();
    let exclude_sparse = if pressured || is_8gb { Some(75) } else { None };
    let free = lock(&TEXTURES).usable_free_bytes(exclude_sparse);
    if is_8gb {
        free.min(TEXTURE_ROOM_8GB_CREDIT_CAP)
    } else {
        free
    }
}

/// Total committed bytes across all live `TEXTURES` pool heaps (exact sum across size tiers).
pub(crate) fn committed_bytes() -> u64 {
    lock(&TEXTURES).total_bytes
}

/// Bytes currently resting in `TEXTURES` awaiting GPU fence / rest-window
/// completion before returning to free ranges (disjoint from [`texture_room`]).
pub(crate) fn resting_bytes() -> u64 {
    lock(&TEXTURES).resting_bytes()
}

pub(crate) fn held_bytes() -> u64 {
    HELD.load(Ordering::Relaxed)
}

/// Snapshot of texture pool occupancy, free rooms, sparse holes, and pending reclaim.
pub(crate) fn usage() -> PoolUsage {
    lock(&TEXTURES).usage(SPARES.load(Ordering::Relaxed))
}

/// Per-block `(live_bytes, block_size)` vectors indexed by pool block id for `drain_order`.
pub(crate) fn block_layout() -> (Vec<u64>, Vec<u64>) {
    lock(&TEXTURES).block_layout()
}

/// Returns `(usable_free, sparse_holes)` across texture pool blocks (`(0, 0)` under
/// `vram_critical()`, with `usable_free` capped at `TEXTURE_ROOM_8GB_CREDIT_CAP` on 8 GB GPUs).
pub(crate) fn room_parts() -> (u64, u64) {
    if crate::residency::vram_critical() {
        return (0, 0);
    }
    let u = usage();
    (u.usable_credit(), u.sparse_holes)
}

/// Returns `(total_blocks, sparse_under_25_pct_used, resting_count, resting_bytes)`
/// across texture pool heaps for frame profiling.
pub(crate) fn texture_pool_stats() -> (usize, usize, usize, u64) {
    let pool = lock(&TEXTURES);
    let mut total = 0usize;
    let mut quarter_used = 0usize;
    for block in pool.blocks.iter().flatten() {
        total += 1;
        if block.free.free_bytes().saturating_mul(4) >= block.size.saturating_mul(3) {
            quarter_used += 1;
        }
    }
    (total, quarter_used, pool.resting.len(), pool.resting_bytes())
}

/// Returns indices of partially occupied texture heap blocks whose free space
/// is at least `min_free_percent`% of their block size so bindless eviction can
/// prioritize freeing the remaining pieces in those blocks and collapse whole heaps.
pub(crate) fn sparse_texture_blocks(min_free_percent: u64) -> crate::turbo::FastSet<usize> {
    let pool = lock(&TEXTURES);
    let mut out = crate::turbo::FastSet::default();
    for (idx, block) in pool.blocks.iter().enumerate() {
        if let Some(b) = block
            && !b.free.whole(b.size)
            && b.free.free_bytes().saturating_mul(100) >= b.size.saturating_mul(min_free_percent)
        {
            out.insert(idx);
        }
    }
    out
}

/// Owned sub-allocation from a pooled staging upload buffer; returned to pool on `Drop`.
pub(crate) struct StagingPiece(Piece, AtomicU64);

impl StagingPiece {
    pub(crate) fn submitted(&self) {
        self.1.fetch_max(crate::host::started_count(), Ordering::Release);
    }
}

impl Drop for StagingPiece {
    fn drop(&mut self) {
        lock(&STAGING).give(self.0, now(), self.1.load(Ordering::Acquire));
    }
}

/// Allocates `bytes` (512-byte aligned) of zeroed staging upload memory from the staging pool.
pub(crate) fn staging(
    host: &crate::host::Host,
    bytes: u64,
    speculative: bool,
) -> Option<(StagingPiece, ID3D12Resource, u64, *mut u8)> {
    if !on() {
        return None;
    }
    let bytes = bytes.max(512).checked_next_multiple_of(512)?;
    let block_size = staging_block_bytes();
    let limit = staging_limit();
    let tick = now();
    let mut pool = lock(&STAGING);
    let (piece, memory, again) = match pool.try_existing(bytes, 512, tick, 0, block_size) {
        Ok(found) => {
            drop(pool);
            found
        }
        Err(false) => return None,
        Err(true) => {
            if speculative && !crate::residency::allow_staging_growth_with_pending(false, pool.pending_growth) {
                pool.note_refused(tick);
                crate::residency::note_staging_deferred();
                return None;
            }
            let pending = pool.reserve_growth(block_size, limit)?;
            drop(pool);
            let memory = host.upload_buffer_with_pending(block_size, pending).map(|(buffer, data)| {
                crate::host::name(&buffer, || "staging of textures (pool block)".into());
                Upload(buffer, data)
            });
            lock(&STAGING).finish_reserved_growth(memory, bytes, 512, now(), 0, block_size)?
        }
    };
    let owned = StagingPiece(piece, AtomicU64::new(0));
    // SAFETY: `piece.start + bytes <= block_size` inside the persistently mapped upload block.
    let data = unsafe { memory.1.add(piece.start as usize) };
    if again {
        // SAFETY: exclusive slice owned by `StagingPiece`.
        unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
    }
    Some((owned, memory.0, piece.start, data))
}

pub(crate) fn staging_limit() -> u64 {
    if crate::residency::is_8gb_class() { 8 << 30 } else { u64::MAX }
}

#[repr(C)]
struct Reclaim {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    armed: AtomicBool,
    piece: Piece,
}

struct Methods([*const (); 3]);
// SAFETY: function pointers only.
unsafe impl Sync for Methods {}

static RECLAIM: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    const E_NOINTERFACE: HRESULT = HRESULT(0x8000_4002_u32 as i32);
    // SAFETY: standard COM QueryInterface contract.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    E_NOINTERFACE
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: live `Reclaim` instance.
    unsafe { (*this.cast::<Reclaim>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: last reference frees the boxed `Reclaim` and, if armed after
    // `SetPrivateDataInterface` succeeded, decrements `HELD` and returns `piece`.
    unsafe {
        let left = (*this.cast::<Reclaim>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<Reclaim>());
            if gone.armed.load(Ordering::Acquire) {
                HELD.fetch_sub(gone.piece.len, Ordering::Relaxed);
                let fence = crate::host::started_count().saturating_add(2);
                lock(&TEXTURES).give(gone.piece, now(), fence);
            }
        }
        left
    }
}

fn give_back_with(texture: &ID3D12Resource, piece: Piece) -> bool {
    const KEY: GUID = GUID::from_u128(0x6f0e2f0c_5a59_4b1e_9a3f_7f4d2c9be713);
    let made = Box::into_raw(Box::new(Reclaim {
        methods: &RECLAIM.0,
        references: AtomicU32::new(1),
        armed: AtomicBool::new(false),
        piece,
    }));
    // SAFETY: COM wrapper with refcount 1; `SetPrivateDataInterface` adds its own ref
    // on `Ok(())`. Only when `SetPrivateDataInterface` succeeds do we increment `HELD`
    // and arm `Reclaim` before releasing our local ref, so an `Err` leaves `HELD`
    // untouched and avoids double-returning `piece` when `object` drops.
    unsafe {
        let object = IUnknown::from_raw(made.cast());
        if texture.SetPrivateDataInterface(&KEY, &object).is_ok() {
            HELD.fetch_add(piece.len, Ordering::Relaxed);
            (*made).armed.store(true, Ordering::Release);
            true
        } else {
            false
        }
    }
}

/// Outcome of requesting a placed texture allocation from the texture pool.
pub(crate) enum TextureAlloc {
    /// Allocated in a pooled heap block (`resource, reused_slice, block_index`).
    Pooled(ID3D12Resource, bool, usize),
    /// Growing a new texture pool block was refused by `VICTORY_POOL_GATE=1` under
    /// VRAM budget pressure; caller should defer rather than fall back to committed heaps.
    BudgetFull,
    /// Pooling disabled, query invalid, or D3D12 allocation failed; caller may fall back.
    Fallback,
}

/// Allocates a non-RT/DS/UAV title-filled texture as a `CreatePlacedResource` inside
/// a pooled `DEFAULT` heap. Returns `TextureAlloc::Pooled(resource, reused)` where
/// `reused == true` indicates the backing range was previously occupied.
///
/// # Safety
/// `desc` must point to a valid `D3D12_RESOURCE_DESC` without RT/DS/UAV flags.
pub(crate) unsafe fn texture(
    device: &ID3D12Device,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> TextureAlloc {
    if !on() {
        return TextureAlloc::Fallback;
    }
    // SAFETY: caller guarantees valid `desc`.
    let mut d = unsafe { *desc };
    // Never use 4 KiB small placement on RT/DS or MSAA textures; MSAA requires 4 MiB heap alignment.
    if d.SampleDesc.Count > 1
        || d.Flags.0 & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0) != 0
    {
        return TextureAlloc::Fallback;
    }
    d.Alignment = u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT);
    // SAFETY: plain device allocation-info query.
    let mut info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    if info.SizeInBytes == u64::MAX || info.Alignment != d.Alignment {
        d.Alignment = 0;
        // SAFETY: plain device allocation-info query with default alignment.
        info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    }
    if info.SizeInBytes == u64::MAX {
        return TextureAlloc::Fallback;
    }
    let align = info.Alignment.max(1);
    let Some((tier, block_size)) =
        texture_tier_for(info.SizeInBytes, align, crate::residency::is_8gb_class())
    else {
        return TextureAlloc::Fallback;
    };
    let tick = now();
    let allocation = {
        let mut pool = lock(&TEXTURES);
        match pool.try_existing(info.SizeInBytes, align, tick, tier, block_size) {
            Ok(found) => Ok(found),
            Err(_) if tick < pool.budget_retry_at => return TextureAlloc::BudgetFull,
            Err(false) => return TextureAlloc::Fallback,
            Err(true) => {
                let Some(pending) = pool.reserve_growth(block_size, u64::MAX) else {
                    return TextureAlloc::BudgetFull;
                };
                Err(pending)
            }
        }
    };
    let (piece, heap, again) = match allocation {
        Ok(found) => found,
        Err(pending) => {
            if gate() {
                let mem = crate::host::host().and_then(|h| h.video_memory());
                if !crate::resource::block_room_for(mem, pending, block_size) {
                    let mut pool = lock(&TEXTURES);
                    pool.pending_growth -= block_size;
                    pool.budget_retry_at = tick.saturating_add(250);
                    drop(pool);
                    let refused = BLOCKS_REFUSED.fetch_add(1, Ordering::Relaxed) + 1;
                    if refused <= 8 || refused.is_multiple_of(256) {
                        tracing::debug!(
                            refused,
                            tier,
                            block_mib = block_size >> 20,
                            "pool gate deferred new texture heap block"
                        );
                    }
                    return TextureAlloc::BudgetFull;
                }
            }
            let heap_desc = D3D12_HEAP_DESC {
                SizeInBytes: block_size,
                Properties: D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    ..Default::default()
                },
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
            };
            let mut heap: Option<ID3D12Heap> = None;
            // SAFETY: plain heap creation outside `TEXTURES` mutex.
            if let Err(e) = unsafe { device.CreateHeap(&heap_desc, &mut heap) } {
                crate::residency::allocation_error(&e);
                tracing::warn!(error = %e, tier, block_mib = block_size >> 20, "no block of texture memory");
            }
            if let Some(h) = &heap
                && let Some(host) = crate::host::host()
            {
                host.set_residency_priority(h, false);
            }
            let Some(grown) =
                lock(&TEXTURES).finish_reserved_growth(heap, info.SizeInBytes, align, tick, tier, block_size)
            else {
                return TextureAlloc::Fallback;
            };
            grown
        }
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: `piece` is uniquely owned; `heap` stays alive while any piece is held.
    let result = unsafe { device.CreatePlacedResource(&heap, piece.start, &d, state, None, &mut made) };
    match (result, made) {
        (Ok(()), Some(made)) => {
            let block_idx = piece.block;
            if !give_back_with(&made, piece) {
                drop(made);
                lock(&TEXTURES).give(piece, now(), crate::host::started_count());
                return TextureAlloc::Fallback;
            }
            TextureAlloc::Pooled(made, again, block_idx)
        }
        _ => {
            lock(&TEXTURES).give(piece, now(), crate::host::started_count());
            TextureAlloc::Fallback
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staging_growth_charges_pending_and_published_blocks() {
        let mut pool = Pool::new(0, false);
        let limit = BLOCK_8GB * 2;
        assert_eq!(pool.reserve_growth(BLOCK_8GB, limit), Some(0));
        assert_eq!(pool.reserve_growth(BLOCK_8GB, limit), Some(BLOCK_8GB));
        assert_eq!(pool.reserve_growth(BLOCK_8GB, limit), None);
        assert!(pool.finish_reserved_growth(Some(1), 512, 512, 10, 0, BLOCK_8GB).is_some());
        assert_eq!(pool.reserve_growth(BLOCK_8GB, limit), None);
        assert!(pool.finish_reserved_growth(None, 512, 512, 10, 0, BLOCK_8GB).is_none());
        assert_eq!(pool.reserve_growth(BLOCK_8GB, limit), Some(0));
    }

    #[test]
    fn ranges_are_cut_aligned_and_join_again() {
        let mut r = Ranges::new(1 << 20);
        let a = r.take(4096, 4096).unwrap();
        let b = r.take(65536, 65536).unwrap();
        let c = r.take(4096, 4096).unwrap();
        assert_eq!((a, b, c), (0, 65536, 4096));
        r.give(b, 65536);
        r.give(a, 4096);
        assert!(!r.whole(1 << 20));
        r.give(c, 4096);
        assert!(r.whole(1 << 20));
    }

    #[test]
    fn failed_block_backs_off_for_500ms() {
        let mut pool: Pool<usize> = Pool::new(2, true);
        let mut calls = 0usize;
        for t in [100u64, 150, 300, 599] {
            assert!(pool.take(4096, 4096, t, BLOCK_8GB, || {
                calls += 1;
                None
            }).is_none());
        }
        assert_eq!(calls, 1, "backoff prevents repeated driver alloc attempts within 500 ms");
        assert!(pool.take(4096, 4096, 600, BLOCK_8GB, || {
            calls += 1;
            Some(1)
        }).is_some());
        assert_eq!(calls, 2);
    }

    #[test]
    fn reclaim_drops_idle_blocks_above_8gb_spare_cap() {
        let mut pool: Pool<usize> = Pool::new(SPARE_8GB_MAX, true);
        let mut id = 0usize;
        // Fill 3 separate 16 MiB blocks (each piece = 8 MiB -> 2 pieces/block).
        let mut pieces = Vec::new();
        for _ in 0..6 {
            let (p, _, _) = pool
                .take(8 << 20, 65536, 1000, BLOCK_8GB, || {
                    id += 1;
                    Some(id)
                })
                .unwrap();
            pieces.push(p);
        }
        assert_eq!(pool.blocks(), 3);
        for p in pieces {
            pool.give(p, 1000, 10);
        }
        // Before REST elapses under normal quarantine, blocks stay pinned.
        pool.reclaim_with_fence(1000 + REST - 1, 1, true, REST, 10);
        assert_eq!(pool.blocks(), 3);
        assert_eq!(pool.resting_bytes(), 48 << 20);
        // Under VRAM critical pressure once fence >= 10 has landed, blocks collapse at once.
        pool.reclaim_with_fence(1000, 1, true, 0, 9);
        assert_eq!(pool.blocks(), 3, "in-flight GPU fence must not be bypassed");
        pool.reclaim_with_fence(1000, 1, true, 0, 10);
        assert_eq!(pool.blocks(), 1);
        assert_eq!(pool.resting_bytes(), 0);
        pool.reclaim_with_fence(1000 + REST, 0, true, REST, 10);
        assert_eq!(pool.blocks(), 0);
        assert_eq!(pool.total_bytes, 0);
    }

    #[test]
    fn size_tiers_isolate_small_from_large_and_reject_msaa_alignment() {
        assert_eq!(texture_tier_for(4 << 10, 4 << 10, true), Some((0, BLOCK_8GB_SMALL)));
        assert_eq!(texture_tier_for(64 << 10, 64 << 10, true), Some((0, BLOCK_8GB_SMALL)));
        assert_eq!(texture_tier_for(128 << 10, 64 << 10, true), Some((1, BLOCK_8GB_MEDIUM)));
        assert_eq!(texture_tier_for(512 << 10, 64 << 10, true), Some((1, BLOCK_8GB_MEDIUM)));
        assert_eq!(texture_tier_for(2 << 20, 64 << 10, true), Some((2, BLOCK_8GB)));
        assert_eq!(texture_tier_for(9 << 20, 64 << 10, true), None);
        // 4 MiB MSAA alignment must fall back rather than violating 64 KiB heap alignment.
        assert_eq!(texture_tier_for(4 << 20, 4 << 20, true), None);
    }

    #[test]
    fn densest_block_first_drains_sparse_blocks_and_reclaims_largest_empty_first() {
        let mut pool: Pool<usize> = Pool::new(2, true);
        let mut id = 0usize;
        let mut make = || {
            id += 1;
            Some(id)
        };
        // Fill two 16 MiB large-tier blocks with 4 x 4 MiB pieces each.
        let mut b0 = Vec::new();
        let mut b1 = Vec::new();
        for _ in 0..4 {
            let (p, _, _) = pool.take_in_tier(4 << 20, 65536, 100, 2, BLOCK_8GB, &mut make).unwrap();
            b0.push(p);
        }
        for _ in 0..4 {
            let (p, _, _) = pool.take_in_tier(4 << 20, 65536, 100, 2, BLOCK_8GB, &mut make).unwrap();
            b1.push(p);
        }
        assert_eq!(b0[0].block, 0);
        assert_eq!(b1[0].block, 1);

        // Free 3 of 4 pieces in block 0 (making block 0 sparse: 75% free) and 1 of 4 in block 1 (25% free).
        for p in b0.drain(..3) {
            pool.give(p, 100, 1);
        }
        pool.give(b1.pop().unwrap(), 100, 1);
        pool.reclaim_with_fence(100 + REST, 0, true, REST, 1);
        assert_eq!(pool.usable_free_bytes(Some(75)), 4 << 20, "sparse draining block 0 excluded from credit");

        // A new 4 MiB piece MUST go into denser block 1 (25% free), NOT re-pin sparse block 0!
        let (packed, _, _) = pool.take_in_tier(4 << 20, 65536, 100 + REST, 2, BLOCK_8GB, &mut make).unwrap();
        assert_eq!(packed.block, 1, "densest-block-first must pack into block 1 and let block 0 drain");

        // Now free the last remaining piece in block 0 -> block 0 collapses completely!
        pool.give(b0.pop().unwrap(), 200, 2);
        pool.reclaim_with_fence(200, 0, true, 0, 2);
        assert_eq!(pool.blocks(), 1);
        assert_eq!(pool.total_bytes, BLOCK_8GB);

        // Add a small 4 MiB block alongside the 16 MiB block, free both, keep 1 spare -> keeps 4 MiB, drops 16 MiB!
        let (small_p, _, _) = pool.take_in_tier(64 << 10, 65536, 300, 0, BLOCK_8GB_SMALL, &mut make).unwrap();
        pool.give(small_p, 300, 3);
        for p in b1.into_iter().chain([packed]) {
            pool.give(p, 300, 3);
        }
        pool.reclaim_with_fence(300, 1, true, 0, 3);
        assert_eq!(pool.blocks(), 1);
        assert_eq!(pool.total_bytes, BLOCK_8GB_SMALL, "largest empty block must be dropped first");
    }

    #[test]
    fn spares_respects_8gb_cap_and_pressure() {
        assert_eq!(spares(Some([7329 << 20, 4000 << 20, 0, 0]), true, true), SPARE_8GB_MAX);
        assert_eq!(spares(Some([7329 << 20, 6000 << 20, 0, 0]), true, true), 0);
        assert_eq!(spares(Some([7329 << 20, 4000 << 20, 0, 0]), false, true), 0);
    }

    #[test]
    fn texture_pool_stats_reports_empty_or_active_without_panicking() {
        let (total, sparse, resting_cnt, resting_b) = texture_pool_stats();
        assert!(sparse <= total);
        let _ = (resting_cnt, resting_b);
    }

    #[test]
    fn ranges_reject_zero_length_and_unarmed_reclaim_does_not_underflow_held_or_double_give() {
        let mut r = Ranges::new(64 << 10);
        assert_eq!(r.take(0, 4096), None);
        assert!(r.whole(64 << 10));
        r.give(0, 0);
        assert!(r.whole(64 << 10));
        assert_eq!(r.free_bytes(), 64 << 10);

        // Simulate `SetPrivateDataInterface` failure: an unarmed `Reclaim` dropped via
        // COM `IUnknown::Release` must NOT decrement `HELD` or enqueue into `TEXTURES.resting`.
        let held_before = HELD.load(Ordering::Relaxed);
        let resting_before = lock(&TEXTURES).resting.len();
        let made = Box::into_raw(Box::new(Reclaim {
            methods: &RECLAIM.0,
            references: AtomicU32::new(1),
            armed: AtomicBool::new(false),
            piece: Piece {
                block: usize::MAX,
                start: 0,
                len: 64 << 10,
            },
        }));
        // SAFETY: freshly constructed COM `Reclaim` with refcount 1; drop calls `release()`.
        unsafe { drop(IUnknown::from_raw(made.cast())) };
        assert_eq!(HELD.load(Ordering::Relaxed), held_before);
        assert_eq!(lock(&TEXTURES).resting.len(), resting_before);
    }

    #[test]
    fn pool_usage_disjoins_usable_sparse_and_pending_reclaim_and_tracks_held() {
        let mut pool: Pool<usize> = Pool::new(SPARE_LARGE_MAX, true);
        let mut id = 0usize;
        let mut make = || {
            id += 1;
            Some(id)
        };

        // Block 0 (16 MiB): fill completely first (4 + 4 + 8 MiB).
        let (b0_a, _, _) = pool.take_in_tier(4 << 20, 65536, 100, 2, BLOCK_8GB, &mut make).unwrap();
        let (b0_b, _, _) = pool.take_in_tier(4 << 20, 65536, 100, 2, BLOCK_8GB, &mut make).unwrap();
        let (b0_c, _, _) = pool.take_in_tier(8 << 20, 65536, 100, 2, BLOCK_8GB, &mut make).unwrap();
        assert_eq!((b0_a.block, b0_b.block, b0_c.block), (0, 0, 0));

        // Block 1 (16 MiB): separate block (later emptied).
        let (b1_a, _, _) = pool.take_in_tier(8 << 20, 65536, 100, 2, BLOCK_8GB, &mut make).unwrap();
        assert_eq!(b1_a.block, 1);

        // Block 2 (8 MiB): fill completely (1 + 1 + 3 + 3 MiB).
        let (b2_a, _, _) = pool.take_in_tier(1 << 20, 65536, 100, 1, BLOCK_8GB_MEDIUM, &mut make).unwrap();
        let (b2_b, _, _) = pool.take_in_tier(1 << 20, 65536, 100, 1, BLOCK_8GB_MEDIUM, &mut make).unwrap();
        let (b2_c, _, _) = pool.take_in_tier(3 << 20, 65536, 100, 1, BLOCK_8GB_MEDIUM, &mut make).unwrap();
        let (b2_d, _, _) = pool.take_in_tier(3 << 20, 65536, 100, 1, BLOCK_8GB_MEDIUM, &mut make).unwrap();
        assert_eq!((b2_a.block, b2_b.block, b2_c.block, b2_d.block), (2, 2, 2, 2));

        // Block 3 (4 MiB): fill completely (512K + 512K + 2M + 1M).
        let (b3_a, _, _) = pool.take_in_tier(512 << 10, 65536, 100, 0, BLOCK_8GB_SMALL, &mut make).unwrap();
        let (b3_b, _, _) = pool.take_in_tier(512 << 10, 65536, 100, 0, BLOCK_8GB_SMALL, &mut make).unwrap();
        let (b3_c, _, _) = pool.take_in_tier(2 << 20, 65536, 100, 0, BLOCK_8GB_SMALL, &mut make).unwrap();
        let (b3_d, _, _) = pool.take_in_tier(1 << 20, 65536, 100, 0, BLOCK_8GB_SMALL, &mut make).unwrap();
        assert_eq!((b3_a.block, b3_b.block, b3_c.block, b3_d.block), (3, 3, 3, 3));

        // Block 4 (4 MiB): separate small block (later emptied).
        let (b4_a, _, _) = pool.take_in_tier(2 << 20, 65536, 100, 0, BLOCK_8GB_SMALL, &mut make).unwrap();
        assert_eq!(b4_a.block, 4);

        // Reclaim fence 5 so Block 0 keeps 8 MiB (>= 50%, usable_free = 8 MiB),
        // Block 2 keeps 2 MiB, Block 3 keeps 1 MiB, and Blocks 1 & 4 become empty.
        for p in [b0_c, b1_a, b2_c, b2_d, b3_c, b3_d, b4_a] {
            pool.give(p, 100, 5);
        }
        pool.reclaim_with_fence(100, 10, true, 0, 5);

        // Move b2_b (1 MiB) and all remaining pieces of Block 3 (512K + 512K) into resting (fence 10):
        // - Block 2 now has held = 1 MiB (< 50%), resting = 1 MiB, free = 6 MiB (sparse_holes).
        // - Block 3 now has held = 0, resting = 1 MiB, free = 3 MiB -> dead block (pending_reclaim = 4 MiB).
        pool.give(b2_b, 100, 10);
        pool.give(b3_a, 100, 10);
        pool.give(b3_b, 100, 10);

        let u = pool.usage(1);
        assert_eq!(u.blocks, 5);
        assert_eq!(u.empty, 2);
        assert_eq!(u.live_bytes, (8 << 20) + (1 << 20));
        assert_eq!(u.resting_bytes, (1 << 20) + (1 << 20));
        // Spare cap = 1 keeps smallest empty (Block 4 = 4 MiB) in `usable_free`,
        // while largest empty (Block 1 = 16 MiB) + dead Block 3 (4 MiB) sit in `pending_reclaim`.
        assert_eq!(u.usable_free, (8 << 20) + BLOCK_8GB_SMALL);
        assert_eq!(u.sparse_holes, 6 << 20);
        assert_eq!(u.pending_reclaim, BLOCK_8GB_SMALL + BLOCK_8GB);

        let (live, sizes) = pool.block_layout();
        assert_eq!(live, vec![8 << 20, 0, 1 << 20, 0, 0]);
        assert_eq!(sizes, vec![BLOCK_8GB, BLOCK_8GB, BLOCK_8GB_MEDIUM, BLOCK_8GB_SMALL, BLOCK_8GB_SMALL]);

        // Once fence 10 lands, dead Block 3 collapses and excess empties drop to spares=1.
        let dropped = pool.reclaim_with_fence(100, 1, true, 0, 10);
        assert_eq!(dropped.len(), 2);
        let u2 = pool.usage(1);
        assert_eq!(u2.blocks, 3);
        assert_eq!(u2.empty, 1);
        assert_eq!(u2.live_bytes, 9 << 20);
        assert_eq!(u2.resting_bytes, 0);
        assert_eq!(u2.pending_reclaim, 0);
        assert_eq!(u2.usable_free, (8 << 20) + BLOCK_8GB_SMALL);
        assert_eq!(u2.sparse_holes, 7 << 20);
    }
}

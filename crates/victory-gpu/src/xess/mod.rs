//! Feature-flagged (`--features xess`) Intel XeSS-SR (XMX) + Intel XeLL + optional
//! strictly 1:1 Intel XeSS-FG (no MFG x2) module intercepting console
//! `amd_fidelityfx_upscaler_xbox.dll` / `VICTORY_FFX_SCALE`.

pub(crate) mod abi;
pub(crate) mod fg;
mod sanitize;
pub(crate) mod sr;
pub(crate) mod xell;

use std::sync::OnceLock;

use abi::XessQualitySetting;

/// Whether Intel XeSS-SR (XMX) intercepts console `amd_fidelityfx_upscaler_xbox.dll`.
/// Enabled when `VICTORY_XESS=1`, or automatically when `VICTORY_XESS_DIR` is set
/// (unless explicitly disabled via `VICTORY_XESS=0` or `VICTORY_FFX_SIMPLE=1`).
pub fn sr_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if std::env::var_os("VICTORY_FFX_SIMPLE").is_some_and(|v| v == "1") {
            return false;
        }
        match std::env::var("VICTORY_XESS")
            .ok()
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("0" | "off" | "false") => false,
            Some("1" | "on" | "true") => true,
            _ => std::env::var_os("VICTORY_XESS_DIR").is_some(),
        }
    })
}

/// Opt-in strictly **1:1** XeSS-FG (`VICTORY_XESS_FG=1`, off by default; never MFG x2).
pub fn fg_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("VICTORY_XESS_FG")
                .ok()
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Some("1" | "on" | "true")
        )
    })
}

/// Pure policy evaluator for Intel XeLL enablement:
/// - Supports independent `VICTORY_XELL=auto|1` alongside XeSS-SR even when `VICTORY_XESS_FG=0`.
/// - Automatically forces XeLL active whenever `VICTORY_XESS_FG=1` (SDK prerequisite).
fn xell_enabled_eval(xell_env: Option<&str>, sr_on: bool, fg_on: bool) -> bool {
    if fg_on {
        if matches!(xell_env, Some("0" | "off" | "false")) {
            tracing::warn!(
                "VICTORY_XESS_FG=1 requires Intel XeLL; overriding VICTORY_XELL=0 and activating XeLL"
            );
        }
        return true;
    }
    match xell_env {
        Some("1" | "on" | "true") => true,
        Some("0" | "off" | "false") => false,
        _ => sr_on, // `auto` / unset: active whenever XeSS-SR is active
    }
}

/// Whether Intel XeLL (`xellSleep` + frame markers) is active.
pub fn xell_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let env = std::env::var("VICTORY_XELL")
            .ok()
            .map(|v| v.trim().to_ascii_lowercase());
        xell_enabled_eval(env.as_deref(), sr_enabled(), fg_enabled())
    })
}

/// Default XeSS quality preset selected dynamically from the adapter's VRAM tier:
/// - `SharedIgpu` / `Tier6Gb` / `Tier8Gb` (e.g. Arc iGPU, A380, A580 8 GB): `Performance` (`0.50`)
/// - `Tier12Gb` (e.g. Arc B570 10 GB / B580 12 GB): `Balanced` (`0.5882`)
/// - `Tier16GbPlus` (e.g. Arc A770 16 GB): `Quality` (`0.6667`)
pub(crate) fn default_quality_for_tier(tier: crate::residency::GpuVramTier) -> XessQualitySetting {
    use crate::residency::GpuVramTier;
    match tier {
        GpuVramTier::SharedIgpu | GpuVramTier::Tier6Gb | GpuVramTier::Tier8Gb => {
            XessQualitySetting::Performance
        }
        // Quality (720p) pushed the water compute to ~53 ms on A770; Balanced keeps headroom.
        GpuVramTier::Tier12Gb | GpuVramTier::Tier16GbPlus => XessQualitySetting::Balanced,
    }
}

pub(crate) fn configured_quality() -> Option<XessQualitySetting> {
    static Q: OnceLock<Option<XessQualitySetting>> = OnceLock::new();
    *Q.get_or_init(|| {
        let raw = std::env::var("VICTORY_XESS_QUALITY").ok()?;
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" | "" => Some(default_quality_for_tier(
                crate::residency::active_vram_tier(),
            )),
            "ultra_performance" | "up" => Some(XessQualitySetting::UltraPerformance),
            "performance" | "perf" | "p" => Some(XessQualitySetting::Performance),
            "balanced" | "bal" | "b" => Some(XessQualitySetting::Balanced),
            "quality" | "qual" | "q" => Some(XessQualitySetting::Quality),
            "ultra_quality" | "uq" => Some(XessQualitySetting::UltraQuality),
            "ultra_quality_plus" | "uqp" => Some(XessQualitySetting::UltraQualityPlus),
            "aa" | "native" | "native_aa" => Some(XessQualitySetting::Aa),
            other => {
                tracing::warn!(
                    value = other,
                    "unknown VICTORY_XESS_QUALITY; falling back to auto from VRAM tier"
                );
                Some(default_quality_for_tier(
                    crate::residency::active_vram_tier(),
                ))
            }
        }
    })
}

/// Maps `XessQualitySetting` to its Intel XeSS 2.x base render scale factor for `VICTORY_FFX_SCALE`.
pub(crate) fn quality_render_scale(q: XessQualitySetting) -> f32 {
    match q {
        XessQualitySetting::UltraPerformance => 0.3333,
        XessQualitySetting::Performance => 0.50,
        XessQualitySetting::Balanced => 0.5882,
        XessQualitySetting::Quality => 0.6667,
        XessQualitySetting::UltraQuality => 0.7692,
        XessQualitySetting::UltraQualityPlus => 0.85,
        XessQualitySetting::Aa => 1.0,
    }
}

/// Recommended render scale for `apps/victory/src/run.rs` when `VICTORY_XESS_QUALITY`
/// is configured (or unset -> auto by GPU VRAM tier) without an explicit `VICTORY_FFX_SCALE`.
pub fn recommended_ffx_scale() -> Option<f32> {
    if !sr_enabled() {
        return None;
    }
    let q = configured_quality()
        .unwrap_or_else(|| default_quality_for_tier(crate::residency::active_vram_tier()));
    Some(quality_render_scale(q))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xell_coupling_supports_independent_sr_and_forces_on_with_fg() {
        // Independent XeLL + XeSS-SR with FG off:
        assert!(xell_enabled_eval(None, true, false));
        assert!(xell_enabled_eval(Some("auto"), true, false));
        assert!(xell_enabled_eval(Some("1"), true, false));
        assert!(xell_enabled_eval(Some("1"), false, false));
        assert!(!xell_enabled_eval(Some("0"), true, false));
        assert!(!xell_enabled_eval(Some("auto"), false, false));

        // Explicit VICTORY_XESS_FG=1 always activates XeLL automatically:
        assert!(xell_enabled_eval(None, false, true));
        assert!(xell_enabled_eval(Some("auto"), false, true));
        assert!(xell_enabled_eval(Some("0"), true, true));
    }

    #[test]
    fn xess_fg_strict_1_to_1_invariant_forbids_mfg_x2() {
        assert_eq!(fg::MAX_INTERPOLATED_FRAMES_1_TO_1, 1);
        let init = fg::build_init_params(std::ptr::null_mut(), abi::XEFG_INIT_FLAG_INVERTED_DEPTH);
        assert_eq!(
            init.max_interpolated_frames, 1,
            "XeSS-FG must enforce strict 1:1 (maxInterpolatedFrames == 1, no MFG x2)"
        );
        let proj = fg::reverse_z_projection_matrix(0.1, 1000.0, std::f32::consts::FRAC_PI_3, 16.0 / 9.0);
        assert!(proj[0] > 0.0 && proj[5] > 0.0);
        assert_eq!(proj[11], 1.0);
        assert!(proj[14] > 0.0, "Reverse-Z maps near plane to depth 1.0");
    }

    #[test]
    fn xess_sr_flag_mapping_jitter_and_quality_scales() {
        // Reverse-Z HDR with jittered MV and reactive mask:
        let flags = sr::map_ffx_flags_to_xess((1 << 0) | (1 << 2) | (1 << 4), false, true);
        assert_ne!(flags & abi::XESS_INIT_FLAG_INVERTED_DEPTH, 0);
        assert_ne!(flags & abi::XESS_INIT_FLAG_JITTERED_MV, 0);
        assert_ne!(flags & abi::XESS_INIT_FLAG_RESPONSIVE_PIXEL_MASK, 0);
        assert_eq!(flags & abi::XESS_INIT_FLAG_LDR_INPUT_COLOR, 0);

        // 720p -> 1080p (scale 1.5 -> ceil(8 * 2.25) = 18 phases)
        assert_eq!(sr::jitter_phase_count(1280, 1920), 18);
        let (jx, jy) = sr::halton_jitter(0, 18);
        assert!((-0.5..=0.5).contains(&jx) && (-0.5..=0.5).contains(&jy));

        assert!((quality_render_scale(XessQualitySetting::Quality) - 0.6667).abs() < 1e-3);
        assert!((quality_render_scale(XessQualitySetting::Balanced) - 0.5882).abs() < 1e-3);
        assert!((quality_render_scale(XessQualitySetting::Performance) - 0.50).abs() < 1e-3);
    }
}

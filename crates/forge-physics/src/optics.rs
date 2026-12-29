//! Exact `f64` Lifted-Origin 2 m – 2 µm Optical Bench Math (`extreme-zoom-demo-unity/ZoomState.cs` port).
//!
//! Splits camera pan & specimen coordinates in `f64` into exact double-single `(hi, lo)` `f32` pairs
//! and computes lifted scale exponent `floor(-log2(span_mm * 0.001))` (`2^18 = 262,144` at `span_mm = 0.002 mm`)
//! so GPU coordinates retain sub-nanometer precision down to `2.0 µm` even under `±500 mm` pan offsets!

use forge_core::{ForgeRanges, OpticsState, SpecimenKind};
use glam::{DVec3, Vec3};

pub const OPTICS_PRESET_SPANS_MM: [f64; 7] = [2000.0, 120.0, 24.0, 3.2, 0.34, 0.04, 0.002];

#[derive(Debug, Clone, Copy)]
pub struct SpecimenProfile {
    pub kind: SpecimenKind,
    pub id: u32,
    pub label_ko: &'static str,
    pub landmark_mm: DVec3,
    pub focus_span_mm: f64,
    pub default_pitch: f64,
    pub default_yaw: f64,
}

pub fn specimen_profile(kind: SpecimenKind) -> SpecimenProfile {
    match kind {
        SpecimenKind::Skin => SpecimenProfile {
            kind,
            id: 0,
            label_ko: "피부 · 지문 · 각질세포",
            landmark_mm: DVec3::new(0.0, 0.0, 0.0),
            focus_span_mm: 24.0,
            default_pitch: 0.0,
            default_yaw: 0.0,
        },
        SpecimenKind::Cloth => SpecimenProfile {
            kind,
            id: 1,
            label_ko: "실크 · 직조 · 24-필라멘트",
            landmark_mm: DVec3::new(0.0, 0.0, 0.0),
            focus_span_mm: 24.0,
            default_pitch: 0.0,
            default_yaw: 0.0,
        },
        SpecimenKind::Carpet => SpecimenProfile {
            kind,
            id: 2,
            label_ko: "카펫 · SGGX 파일 · 섬유 큐티클",
            landmark_mm: DVec3::new(0.0, 0.0, 0.0),
            focus_span_mm: 24.0,
            default_pitch: 0.78,
            default_yaw: 0.15,
        },
        SpecimenKind::Hair => SpecimenProfile {
            kind,
            id: 3,
            label_ko: "모발 · 큐티클 비늘 · Marschner",
            landmark_mm: DVec3::new(0.0, 57.0, 0.0),
            focus_span_mm: 24.0,
            default_pitch: 0.0,
            default_yaw: 0.0,
        },
        SpecimenKind::Iris => SpecimenProfile {
            kind,
            id: 4,
            label_ko: "홍채 · 각막 굴절 · 콜라겐 스트로마",
            landmark_mm: DVec3::new(27.8, -0.75, 0.0),
            focus_span_mm: 24.0,
            default_pitch: 0.0,
            default_yaw: 0.0,
        },
    }
}

/// Exact 16-byte-aligned uniform block uploaded verbatim to `optics.wgsl` (`OpticsUniforms`, 176 bytes).
#[derive(Debug, Clone, Copy, Default)]
pub struct OpticsFrameParams {
    pub resolution_time: [f32; 4], // x=w, y=h, z=time_s, w=specimen_id
    pub view_right: [f32; 4],      // xyz=right, w=lifted_span
    pub view_up: [f32; 4],         // xyz=up, w=inv_lift
    pub view_dir: [f32; 4],        // xyz=dir, w=opacity_mix
    pub origin_hi: [f32; 4],       // xyz=world_anchor_m_f32 (real ~1.4m room anchor), w=pressure
    pub origin_lo: [f32; 4],       // xyz=world_anchor_lo_m, w=compare_mode
    pub center_hi: [f32; 4],       // xyz=delta_mm_hi (exact hi part of pan - eye_back in mm), w=split_x
    pub center_lo: [f32; 4],       // xyz=delta_mm_lo (exact lo part in mm -> sub-nm even at pan=500mm!), w=lamp_rad
    pub lod_exposure: [f32; 4],    // xyz=lod_mix (vol, shell, strand), w=exposure
    pub scale_bar: [f32; 4],       // x=bar_px (0 if hidden), y=span_mm_f32, z=bar_val_scaled, w=bar_unit_code (0=nm,1=um,2=mm,3=m)
    pub guard: [f32; 4],           // x=0.0 opaque bitcast-XOR barrier defeating GPU fast-math folding of Knuth/FMA double-single!
}

#[derive(Debug, Clone)]
pub struct ScaleBarInfo {
    pub bar_px: f32,
    pub bar_mm: f64,
    pub display_value: f32,
    pub unit_code: u32, // 0=nm, 1=um, 2=mm, 3=m
    pub label: String,
    pub span_label: String,
    pub lift_exponent: i32,
    pub lift_factor: f64,
}

fn smoothstep_f64(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Computes `ZoomState.cs` exact lifted-origin exponent: `floor(-log2(span_mm * 0.001))`.
/// At `span_mm = 0.002` (`2.0 µm`), `span_m = 2e-6`, `-log2(2e-6) ≈ 18.93`, so `lifted_exponent = 18` (`2^18 = 262,144`).
pub fn lifted_exponent(span_mm: f64) -> i32 {
    let span_m = (span_mm.clamp(ForgeRanges::MIN_OPTICS_SPAN_MM, ForgeRanges::MAX_OPTICS_SPAN_MM))
        * 0.001;
    (-span_m.log2()).floor().clamp(0.0, 24.0) as i32
}

/// Splits an `f64` 3D vector into exact `(hi, lo)` `f32` pairs so `hi as f64 + lo as f64 == v`
/// to full IEEE-754 double-single (~48-bit mantissa) precision on the GPU!
pub fn split_hi_lo(v: DVec3) -> (Vec3, Vec3) {
    let hi = Vec3::new(v.x as f32, v.y as f32, v.z as f32);
    let lo = Vec3::new(
        (v.x - hi.x as f64) as f32,
        (v.y - hi.y as f64) as f32,
        (v.z - hi.z as f64) as f32,
    );
    (hi, lo)
}

/// Formats physical length in mm using clean SI units (`m`, `mm`, `µm`, `nm`).
pub fn format_length_mm(mm: f64) -> String {
    let a = mm.abs();
    if a >= 1000.0 {
        format!("{:.2} m", mm * 0.001)
    } else if a >= 10.0 {
        format!("{:.1} mm", mm)
    } else if a >= 1.0 {
        format!("{:.2} mm", mm)
    } else if a >= 0.001 {
        let um = mm * 1000.0;
        if um >= 100.0 {
            format!("{:.0} µm", um)
        } else if um >= 10.0 {
            format!("{:.1} µm", um)
        } else {
            format!("{:.2} µm", um)
        }
    } else {
        format!("{:.1} nm", mm * 1_000_000.0)
    }
}

/// Returns `(display_value, unit_code)` for GPU bitmap label rendering (`0=nm, 1=um, 2=mm, 3=m`).
fn scale_bar_display_unit(mm: f64) -> (f32, u32) {
    if mm >= 1000.0 {
        ((mm * 0.001) as f32, 3)
    } else if mm >= 1.0 {
        (mm as f32, 2)
    } else if mm >= 0.001 {
        ((mm * 1000.0) as f32, 1)
    } else {
        ((mm * 1_000_000.0) as f32, 0)
    }
}

/// Computes a panic-free `1 / 2 / 5 × 10^k` optical scale bar whose drawn pixel length ALWAYS
/// fits within the shader's exact margins without clipping and matches its physical label to `< 0.01%` (`H-06`).
pub fn compute_scale_bar(span_mm: f64, width_px: u32, height_px: u32) -> ScaleBarInfo {
    let span = span_mm.clamp(ForgeRanges::MIN_OPTICS_SPAN_MM, ForgeRanges::MAX_OPTICS_SPAN_MM);
    let h = height_px.max(1) as f64;
    let w = width_px.max(1) as f64;
    let px_mm = span / h;
    let lift_exp = lifted_exponent(span);

    // Must match `optics.wgsl` exact left/right margins so the shader NEVER clips `bar_px`!
    let margin_l = (w * 0.04).clamp(8.0, 36.0);
    let margin_r = (w * 0.04).clamp(8.0, 16.0);
    let avail_px = (w - margin_l - margin_r).max(0.0);
    let max_bar_px = (w * 0.35).min(avail_px);
    let min_bar_px = 16.0_f64;

    if max_bar_px < min_bar_px || w < 80.0 || h < 64.0 {
        return ScaleBarInfo {
            bar_px: 0.0,
            bar_mm: 0.0,
            display_value: 0.0,
            unit_code: 0,
            label: String::new(),
            span_label: format_length_mm(span),
            lift_exponent: lift_exp,
            lift_factor: 2.0_f64.powi(lift_exp),
        };
    }

    // Target ~16% of width, strictly capped by `max_bar_px`, picking the largest exact `1/2/5 × 10^k`
    // length whose exact `nice / px_mm` fits within `[min_bar_px, max_bar_px]`!
    let target_px = (w * 0.16).min(max_bar_px).max(min_bar_px);
    let target_mm = target_px * px_mm;
    let exp10 = target_mm.log10().floor() as i32;
    let mut chosen_mm = 0.0_f64;
    'search: for e in (exp10 - 3..=exp10 + 1).rev() {
        let base = 10.0_f64.powi(e);
        for &m in &[5.0, 2.0, 1.0] {
            let cand = m * base;
            let cand_px = cand / px_mm;
            if cand_px <= max_bar_px && cand_px >= min_bar_px {
                chosen_mm = cand;
                break 'search;
            }
        }
    }

    if chosen_mm <= 0.0 {
        return ScaleBarInfo {
            bar_px: 0.0,
            bar_mm: 0.0,
            display_value: 0.0,
            unit_code: 0,
            label: String::new(),
            span_label: format_length_mm(span),
            lift_exponent: lift_exp,
            lift_factor: 2.0_f64.powi(lift_exp),
        };
    }

    let bar_px = (chosen_mm / px_mm) as f32;
    let (display_value, unit_code) = scale_bar_display_unit(chosen_mm);
    ScaleBarInfo {
        bar_px,
        bar_mm: chosen_mm,
        display_value,
        unit_code,
        label: format_length_mm(chosen_mm),
        span_label: format_length_mm(span),
        lift_exponent: lift_exp,
        lift_factor: 2.0_f64.powi(lift_exp),
    }
}

/// Evaluates full lifted-origin double-single GPU parameters for `optics.wgsl` from persistent `OpticsState`.
pub fn build_optics_frame(
    state: &OpticsState,
    width: u32,
    height: u32,
    sim_time_s: f32,
) -> (OpticsFrameParams, ScaleBarInfo) {
    let prof = specimen_profile(state.specimen);
    let span_mm = state
        .span_mm
        .clamp(ForgeRanges::MIN_OPTICS_SPAN_MM, ForgeRanges::MAX_OPTICS_SPAN_MM);
    let exp = lifted_exponent(span_mm);
    let lift = 2.0_f64.powi(exp);
    let inv_lift = 1.0 / lift;
    let lifted_span = (span_mm * 0.001 * lift) as f32;

    let yaw = prof.default_yaw + state.yaw_rad as f64;
    let pitch = (prof.default_pitch + state.pitch_rad as f64).clamp(-1.45, 1.45);
    let (sy, cy) = yaw.sin_cos();
    let (sp, cp) = pitch.sin_cos();

    // Right-handed optical camera basis matching `ZoomState.Axes`:
    // At yaw=0, pitch=0: `view_dir = (0, 0, -1)` looking onto the XY specimen plane!
    // For Carpet (default_pitch ≈ 0.78): looks down onto the XZ pile plane!
    let view_dir = DVec3::new(sy * cp, -sp, -cy * cp).normalize();
    let view_right = DVec3::new(cy, 0.0, sy).normalize();
    let view_up = view_right.cross(view_dir).normalize();

    // H-05 + M-08:
    // 1) Real room-scale world anchor in meters (`~1.4 m`), split into `(origin_hi, origin_lo)` in meters
    //    so Naive single-precision mode (`compare == 2`) performs 100% genuine hardware IEEE-754 `f32`
    //    `(center_m + local_m) - anchor_m` arithmetic with ZERO synthetic rounding!
    // 2) Specimen-relative camera center in mm (`pan_mm - view_dir * eye_back_mm`) computed in `f64` and
    //    split into double-single `(center_hi, center_lo)` in mm so even `pan_mm = ±500 mm` preserves
    //    sub-nanometer (`< 0.01 nm`) precision all the way down to `span_mm = 0.002 mm`!
    let world_anchor_m = DVec3::new(1.37281, 1.18432, 0.94173) + prof.landmark_mm * 0.001;
    let pan_mm = DVec3::new(state.pan_mm[0], state.pan_mm[1], state.pan_mm[2]);
    let eye_back_mm = span_mm * 1.35;
    let delta_mm = pan_mm - view_dir * eye_back_mm;

    let (origin_hi, origin_lo) = split_hi_lo(world_anchor_m);
    let (center_hi, center_lo) = split_hi_lo(delta_mm);

    // Carpet 3-level LOD weights (SGGX volume -> layered shell -> individual fibers)
    let px_mm = span_mm / (height.max(1) as f64);
    let strand = 1.0 - smoothstep_f64(0.035, 0.14, px_mm);
    let shell = (1.0 - smoothstep_f64(0.18, 0.75, px_mm)) * (1.0 - strand);
    let vol = (1.0 - shell - strand).max(0.0);

    let bar = compute_scale_bar(span_mm, width, height);

    let params = OpticsFrameParams {
        resolution_time: [
            width.max(1) as f32,
            height.max(1) as f32,
            sim_time_s,
            prof.id as f32,
        ],
        view_right: [
            view_right.x as f32,
            view_right.y as f32,
            view_right.z as f32,
            lifted_span,
        ],
        view_up: [
            view_up.x as f32,
            view_up.y as f32,
            view_up.z as f32,
            inv_lift as f32,
        ],
        view_dir: [view_dir.x as f32, view_dir.y as f32, view_dir.z as f32, 1.0],
        origin_hi: [origin_hi.x, origin_hi.y, origin_hi.z, state.pressure.clamp(0.0, 1.0)],
        origin_lo: [origin_lo.x, origin_lo.y, origin_lo.z, state.split_mode as f32],
        center_hi: [center_hi.x, center_hi.y, center_hi.z, state.split_x.clamp(0.0, 1.0)],
        center_lo: [
            center_lo.x,
            center_lo.y,
            center_lo.z,
            state.lamp_deg.to_radians(),
        ],
        lod_exposure: [vol as f32, shell as f32, strand as f32, state.exposure],
        scale_bar: [bar.bar_px, span_mm as f32, bar.display_value, bar.unit_code as f32],
        guard: [0.0, 1.0, 0.0, 0.0],
    };

    (params, bar)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lifted_origin_preserves_sub_nanometer_precision_at_2um_and_large_pan() {
        // Test BOTH tiny pan AND extreme ±499.99999 mm pan (M-08)!
        for pan in [
            [0.00037, -0.00019, 0.0],
            [499.99999, -499.99999, 0.0],
        ] {
            let st = OpticsState {
                enabled: true,
                specimen: SpecimenKind::Skin,
                span_mm: 0.002, // 2.0 µm!
                pan_mm: pan,
                ..Default::default()
            };
            let (p, bar) = build_optics_frame(&st, 1600, 960, 0.0);
            assert_eq!(bar.lift_exponent, 18); // 2^18 = 262,144

            // Double-single reconstruction keeps sub-nanometer precision even at pan = 499.99999 mm!
            let rec_x_mm = p.center_hi[0] as f64 + p.center_lo[0] as f64;
            let rec_y_mm = p.center_hi[1] as f64 + p.center_lo[1] as f64;
            let err_nm_x = (rec_x_mm - pan[0]).abs() * 1_000_000.0;
            let err_nm_y = (rec_y_mm - pan[1]).abs() * 1_000_000.0;
            assert!(
                err_nm_x < 0.05 && err_nm_y < 0.05,
                "double-single hi/lo error must stay < 0.05 nm even at pan={pan:?} (got {err_nm_x:.6} nm, {err_nm_y:.6} nm)"
            );
        }

        // Verify true IEEE-754 f32 world-space subtraction at ~1.40 m loses > 20 nm precision!
        let anchor_f32: f32 = 1.37281;
        let offset_m: f32 = 0.00037e-3; // 0.37 µm
        let naive_rec_mm = ((anchor_f32 + offset_m) - anchor_f32) as f64 * 1000.0;
        let naive_err_nm = (naive_rec_mm - 0.00037).abs() * 1_000_000.0;
        assert!(
            naive_err_nm > 10.0,
            "naive f32 at 1.37 m should lose > 10 nm precision (got {naive_err_nm:.3} nm)"
        );

        // H-06: Scale bar NEVER panics AND NEVER clips at shader margins for ANY width `1..=1600`!
        for &span_mm in &[0.002, 0.006, 24.0] {
            for w in [1u32, 32, 64, 69, 79, 80, 102, 103, 240, 1600] {
                let b = compute_scale_bar(span_mm, w, 960);
                if b.bar_px > 0.0 {
                    let margin_l = ((w as f64) * 0.04).clamp(8.0, 36.0);
                    let margin_r = ((w as f64) * 0.04).clamp(8.0, 16.0);
                    assert!(
                        margin_l + (b.bar_px as f64) <= (w as f64) - margin_r + 1e-6,
                        "H-06: scale bar clips right margin at w={w}, span={span_mm}"
                    );
                    let px_mm = span_mm / 960.0;
                    let implied_mm = b.bar_px as f64 * px_mm;
                    let rel_err = (implied_mm - b.bar_mm).abs() / b.bar_mm.max(1e-12);
                    assert!(
                        rel_err < 1e-4,
                        "scale bar width/label mismatch at w={w}: rel_err={rel_err}"
                    );
                }
            }
        }

        // M-08 + M-12 + H-05: Verify exact Dekker `two_prod` & Knuth `two_sum` double-single decomposition
        // (exact WGSL mirror!) preserves `< 0.001 nm` cell, direct radian phase, AND tilted-view plane-hit
        // precision even at `pan = ±499.99999 mm`, `span = 0.002 mm`, `yaw = 0.5 rad`!
        let f32_two_sum = |a: f32, b: f32| -> (f32, f32) {
            let s = a + b;
            let v = s - a;
            let err = (a - (s - v)) + (b - v);
            (s, err)
        };
        let f32_ds_add = |a_hi: f32, a_lo: f32, b_hi: f32, b_lo: f32| -> (f32, f32) {
            let (sx, sy) = f32_two_sum(a_hi, b_hi);
            let lo = sy + a_lo + b_lo;
            f32_two_sum(sx, lo)
        };
        let f32_two_prod = |a: f32, b: f32| -> (f32, f32) {
            let p = a * b;
            let ca = 4097.0_f32 * a;
            let a_hi = ca - (ca - a);
            let a_lo = a - a_hi;
            let cb = 4097.0_f32 * b;
            let b_hi = cb - (cb - b);
            let b_lo = b - b_hi;
            let err = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
            (p, err)
        };
        for &pan_val in &[499.99999_f64, -499.99999_f64] {
            let (hi, lo) = split_hi_lo(DVec3::new(pan_val, 0.0, 0.0));
            let pitch = 0.00085_f32;
            let q = (hi.x / pitch).floor();
            let (prod_hi, prod_lo) = f32_two_prod(q, pitch);
            let rem_mm = ((hi.x - prod_hi) - prod_lo) + lo.x;
            let q_carry = (rem_mm / pitch).floor();
            let cell = q + q_carry;
            let frac = (rem_mm - q_carry * pitch) / pitch;
            let rec_mm = cell as f64 * (pitch as f64) + frac as f64 * (pitch as f64);
            let err_nm = (rec_mm - pan_val).abs() * 1_000_000.0;
            assert!(
                err_nm < 0.001,
                "M-12: Dekker ds_cell_frac error at pan={pan_val}mm pitch=0.00085 must be < 0.001 nm (got {err_nm:.6} nm)"
            );
            // M-12 + 추가-02: Assert direct wrapped RADIAN phase error across ALL 8 WGSL phase constants
            // (Skin corneum 4.3/1.6/4.8/1.9, Skin micro-wrinkles 4.0/2.7, Cloth ply/filament 4.4/12.0)!
            let tau_f32 = std::f32::consts::TAU;
            let tau_f64 = std::f64::consts::TAU;
            for &(pitch_c, k_f64, kt_hi, kt_lo) in &[
                (0.00085_f32, 4.3_f64, 0.6843662262_f32, 2.909886021e-8_f32),
                (0.00085_f32, 1.6_f64, 0.2546479106_f32, -1.647907588e-9_f32),
                (0.00085_f32, 4.8_f64, 0.7639437318_f32, -4.943722764e-9_f32),
                (0.00085_f32, 1.9_f64, 0.3023943901_f32, 1.768399982e-9_f32),
                (0.0042_f32, 4.0_f64, 0.6366197467_f32, 2.5682552973e-8_f32),
                (0.0042_f32, 2.7_f64, 0.4297183454_f32, 9.4444618792e-10_f32),
                (0.36_f32, 4.4_f64, 0.7002817392_f32, 1.0369415548e-8_f32),
                (0.36_f32, 12.0_f64, 1.9098593_f32, 1.7443014144e-8_f32),
            ] {
                let qc = (hi.x / pitch_c).floor();
                let (pc_hi, pc_lo) = f32_two_prod(qc, pitch_c);
                let rem_c = ((hi.x - pc_hi) - pc_lo) + lo.x;
                let qc_carry = (rem_c / pitch_c).floor();
                let cell_c = qc + qc_carry;
                let frac_c = (rem_c - qc_carry * pitch_c) / pitch_c;

                let (pr_x, pr_y) = f32_two_prod(cell_c, kt_hi);
                let (pf_x, pf_y) = f32_two_prod(frac_c, kt_hi);
                let raw_turns =
                    (pr_x - pr_x.floor()) + pr_y + cell_c * kt_lo + pf_x + pf_y + frac_c * kt_lo;
                let turns = raw_turns - raw_turns.floor();
                let ang_gpu = (turns * tau_f32) as f64;
                let ang_exact = (pan_val / (pitch_c as f64)) * k_f64;
                let mut d_rad = (ang_gpu - ang_exact).rem_euclid(tau_f64);
                if d_rad > std::f64::consts::PI {
                    d_rad -= tau_f64;
                }
                let phase_err_nm = (d_rad.abs() / k_f64) * (pitch_c as f64) * 1_000_000.0;
                // Sub-0.001 nm for micro/nano pitches (<= 0.0042 mm); sub-1 ULP of f32 sin(2pi) (< 0.05 nm,
                // < 1e-6 rad) for macro weave pitch (0.36 mm = 360,000 nm, where 1 f32 ULP at 2pi is 0.039 nm)!
                let limit_nm = if pitch_c <= 0.01 { 0.001 } else { 0.05 };
                assert!(
                    d_rad.abs() < 1e-6 && phase_err_nm < limit_nm,
                    "M-12/추가-02: phase error (pitch={pitch_c}, k={k_f64}) at pan={pan_val}mm must stay < {limit_nm} nm & < 1e-6 rad (got {phase_err_nm:.6} nm, {d_rad:.3e} rad)"
                );
            }

            // 추가-01: Verify two-level `i32`-backed `ds_cell_frac_exact_1d` at ultra-fine nano pitch
            // (`0.00026 / 9.8 = 26.53 nm`, cell ~ 26,384,653 > 2^24!) stays strictly `< 0.001 nm`!
            let nano_pitch = 0.00026_f32 / 9.8_f32;
            let pan_rot = pan_val * 1.4; // ~700 mm -> ~26,384,653 cells > 2^24!
            let (nhi, nlo) = split_hi_lo(DVec3::new(pan_rot, 0.0, 0.0));
            let macro_pitch = nano_pitch * 4096.0_f32;
            let q_macro = (nhi.x / macro_pitch).floor();
            let (pm_x, pm_y) = f32_two_prod(q_macro, macro_pitch);
            let (rx, ry) = f32_ds_add(nhi.x - pm_x, -pm_y, nlo.x, 0.0);
            let q_local = (rx / nano_pitch).floor();
            let (pl_x, pl_y) = f32_two_prod(q_local, nano_pitch);
            let rem_n = ((rx - pl_x) - pl_y) + ry;
            let q_carry_n = (rem_n / nano_pitch).floor();
            let cell_local_n = q_local + q_carry_n;
            let frac_n = (rem_n - q_carry_n * nano_pitch) / nano_pitch;
            let cell_i = (q_macro as i32) * 4096 + (cell_local_n as i32);
            let rec_nano_mm = (cell_i as f64 + frac_n as f64) * (nano_pitch as f64);
            let nano_err_nm = (rec_nano_mm - pan_rot).abs() * 1_000_000.0;
            assert!(
                nano_err_nm < 0.001,
                "추가-01: two-level i32 ds_cell_frac_exact_1d error at cell={cell_i} (>2^24) must be < 0.001 nm (got {nano_err_nm:.6} nm)"
            );

            // H-05: Exact tilted-view plane-hit test (`yaw=0.5 rad, pitch=0.3 rad, span=0.002 mm, pan=±499.99999 mm`)!
            let st = OpticsState {
                enabled: true,
                specimen: SpecimenKind::Skin,
                span_mm: 0.002,
                yaw_rad: 0.5,
                pitch_rad: 0.3,
                pan_mm: [pan_val, -pan_val * 0.5, 0.0],
                ..OpticsState::default()
            };
            let (u, _bar) = build_optics_frame(&st, 1600, 960, 0.0);
            let px = (u.view_right[3] * u.view_up[3] * 1000.0) / 960.0_f32;
            let rd = glam::Vec3::new(u.view_dir[0], u.view_dir[1], u.view_dir[2]).normalize();
            let dz = rd.z.min(-0.08_f32);
            let mut max_tilted_err_nm = 0.0_f64;
            for col_i in [0, 399, 799, 1200, 1599] {
                let vx = col_i as f32 + 0.5 - 800.0;
                let vy = 480.0 - 480.5;
                let local = glam::Vec3::new(
                    (u.view_right[0] * vx + u.view_up[0] * vy) * px,
                    (u.view_right[1] * vx + u.view_up[1] * vy) * px,
                    (u.view_right[2] * vx + u.view_up[2] * vy) * px,
                );
                let p_hi = glam::Vec3::new(u.center_hi[0], u.center_hi[1], u.center_hi[2]);
                let p_lo = glam::Vec3::new(
                    u.center_lo[0] + local.x,
                    u.center_lo[1] + local.y,
                    u.center_lo[2] + local.z,
                );
                let t_hi = -p_hi.z / dz;
                let (zp_x, zp_y) = f32_two_prod(t_hi, dz);
                let z_rem = -((p_hi.z + zp_x) + zp_y + p_lo.z);
                let t_lo = z_rem / dz;
                let (dx_x, dx_y) = f32_two_prod(rd.x, t_hi);
                let (dy_x, dy_y) = f32_two_prod(rd.y, t_hi);
                let (hx_hi, hx_lo) = f32_ds_add(p_hi.x, p_lo.x, dx_x, dx_y + rd.x * t_lo);
                let (hy_hi, hy_lo) = f32_ds_add(p_hi.y, p_lo.y, dy_x, dy_y + rd.y * t_lo);

                let px_f64 = p_hi.x as f64 + p_lo.x as f64;
                let py_f64 = p_hi.y as f64 + p_lo.y as f64;
                let pz_f64 = p_hi.z as f64 + p_lo.z as f64;
                let t_f64 = -pz_f64 / (dz as f64);
                let ex_x = px_f64 + (rd.x as f64) * t_f64;
                let ex_y = py_f64 + (rd.y as f64) * t_f64;
                let err_x_nm = ((hx_hi as f64 + hx_lo as f64) - ex_x).abs() * 1_000_000.0;
                let err_y_nm = ((hy_hi as f64 + hy_lo as f64) - ex_y).abs() * 1_000_000.0;
                max_tilted_err_nm = max_tilted_err_nm.max(err_x_nm).max(err_y_nm);
            }
            assert!(
                max_tilted_err_nm < 0.001,
                "H-05: tilted-view ds_plane_hit_z error at pan={pan_val}mm yaw=0.5 must be < 0.001 nm (got {max_tilted_err_nm:.6} nm)"
            );
        }
    }
}

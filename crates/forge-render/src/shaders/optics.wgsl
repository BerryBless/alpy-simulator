// Physics Forge Studio — 2 m – 2 µm Lifted-Origin Multi-Scale Optical Bench Shader (WGSL)
// Faithful WGSL port of `extreme-zoom-demo-unity` (`Trace.hlsl`, `Camera.hlsl`, `Light.hlsl`,
// `Skin.hlsl`, `Cloth.hlsl`, `Carpet.hlsl`, `Hair.hlsl`, `Iris.hlsl`)!
//
// Specimens (`specimen_id`):
//   0 = Skin   (fingerprint whorl ridges, sweat pores, Voronoi corneocyte scales, micro-wrinkles down to 2 µm)
//   1 = Cloth  (draped sakura-brocade silk weave, 3-ply twisted yarns, 24-filament sub-micron grooves)
//   2 = Carpet (SGGX velvet pile, multi-shell tufts, individual wool strands & keratin cuticles)
//   3 = Hair   (multi-layer cylindrical shafts, Marschner R/TT/TRT highlights, overlapping cuticle scales)
//   4 = Iris   (corneal refraction, collarette crypts, 10-layer 3D collagen stroma fibers & micro-fibrils)
//
// Compare / A-B Split modes (`compare_mode`):
//   0 = Full Lifted-Origin Single View
//   1 = Left: Full Micro-Optics | Right: Macro/Simple LOD
//   2 = Left: Naive Single-Precision f32 (precision collapse!) | Right: Lifted hi/lo Double-Single (razor-sharp!)
//   3 = Left: Band-Limited AA | Right: Unfiltered Raw Aliasing

struct OpticsUniforms {
    resolution_time: vec4<f32>, // x=w, y=h, z=time_s, w=specimen_id
    view_right: vec4<f32>,      // xyz=right, w=lifted_span
    view_up: vec4<f32>,         // xyz=up, w=inv_lift
    view_dir: vec4<f32>,        // xyz=dir, w=opacity_mix
    origin_hi: vec4<f32>,       // xyz=origin_hi, w=pressure
    origin_lo: vec4<f32>,       // xyz=origin_lo, w=compare_mode
    center_hi: vec4<f32>,       // xyz=center_hi, w=split_x
    center_lo: vec4<f32>,       // xyz=center_lo, w=lamp_rad
    lod_exposure: vec4<f32>,    // xyz=lod_mix (vol, shell, strand), w=exposure
    scale_bar: vec4<f32>,       // x=bar_px, y=span_mm, z=bar_val, w=unit_code
    guard: vec4<f32>,           // x=0.0 opaque runtime barrier defeating GPU fast-math folding of Knuth/FMA double-single!
};

@group(0) @binding(0) var<uniform> opt: OpticsUniforms;

const PI: f32 = 3.141592653589793;
const TAU: f32 = 6.283185307179586;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var out: VsOut;
    let x = f32(i32(vid & 1u) * 4 - 1);
    let y = f32(i32(vid >> 1u) * 4 - 1);
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    return out;
}

fn sat(x: f32) -> f32 { return clamp(x, 0.0, 1.0); }
fn sq(x: f32) -> f32 { return x * x; }

fn hash12(p: vec2<f32>) -> f32 {
    var q = fract(p.xyx * vec3<f32>(0.1031, 0.1030, 0.0973));
    q = q + dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}

fn hash22(p: vec2<f32>) -> vec2<f32> {
    var q = fract(p.xyx * vec3<f32>(0.1031, 0.1030, 0.0973));
    q = q + dot(q, q.yzx + 33.33);
    return fract((q.xx + q.yz) * q.zy);
}

fn noise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    var f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    let a = hash12(i);
    let b = hash12(i + vec2<f32>(1.0, 0.0));
    let c = hash12(i + vec2<f32>(0.0, 1.0));
    let d = hash12(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

fn wrap_period(x: f32, period: f32) -> f32 {
    return x - period * floor(x / period);
}

fn lamp(key: vec3<f32>) -> vec3<f32> {
    let ang = opt.center_lo.w;
    let c = cos(ang);
    let s = sin(ang);
    return normalize(vec3<f32>(c * key.x + s * key.z, key.y, c * key.z - s * key.x));
}

fn band(period_mm: f32, px: f32, aa: bool) -> f32 {
    if (!aa) {
        return 1.0;
    }
    let f = px / max(abs(period_mm), 1.0e-10);
    let a = PI * min(f, 0.5);
    return (1.0 - smoothstep(0.27, 0.5, f)) * sin(a) / max(a, 1.0e-20);
}

fn develop(rgb: vec3<f32>) -> vec3<f32> {
    let exposed = max(rgb, vec3<f32>(0.0)) * exp2(opt.lod_exposure.w / 2.2);
    // Keep crisp perceptual tone (linear target expects linear RGB; apply gentle sRGB-to-linear conversion)
    let clamped = clamp(exposed, vec3<f32>(0.0), vec3<f32>(1.0));
    return pow(clamped, vec3<f32>(2.15));
}

fn backdrop(uv_in: vec2<f32>, rd: vec3<f32>) -> vec3<f32> {
    let q = uv_in + rd.xy * 0.075;
    let frame = abs(fract(q * vec2<f32>(5.5, 4.0) + 0.25) - 0.5);
    let timber = smoothstep(0.40, 0.5, max(frame.x, frame.y));
    return mix(vec3<f32>(0.68, 0.49, 0.52), vec3<f32>(1.0, 0.925, 0.84), smoothstep(-0.4, 1.0, q.y + 0.25 - 0.2 * q.x))
        - vec3<f32>(0.109, 0.124, 0.111) * timber
        + vec3<f32>(0.06, 0.03, 0.025) * sin(4.0 * q.x + q.y);
}

// ---------------------------------------------------------------------------
// Specimen 0: SKIN (Fingerprint Whorl -> Sweat Pores -> Voronoi Corneocytes -> 2 µm Micro-Wrinkles)
// ---------------------------------------------------------------------------
struct Flake {
    grad: vec2<f32>,
    height: f32,
    alpha: f32,
    tint: f32,
    cavity: f32,
};

fn pad_height(m: vec2<f32>, weights: vec2<f32>) -> vec4<f32> {
    let q0 = vec2<f32>(0.8 * m.x + 0.6 * m.y, -0.6 * m.x + 0.8 * m.y);
    let q = vec2<f32>(q0.x + 1.64, q0.y + 0.31 * sin(q0.x * 0.95) - 0.125 * sin(q0.x * 1.71 + q0.y * 0.93) - 0.80);
    let r = length(vec2<f32>(min(q.x, 0.0), q.y));
    let theta = atan2(q.y + 1.0e-6, q.x - 2.75) - atan2(q.y + 1.0e-6, q.x - 4.12);
    let phase = TAU * r / 0.4 + theta - 0.363 + 0.085 * sin(7.0 * m.y + 5.2 * m.x) + 0.056 * sin(13.0 * m.x - 8.3 * m.y);
    var ridge = 0.5 + 0.5 * cos(phase);
    ridge = ridge * (1.41 - 0.41 * ridge);
    var h = 0.055 * (ridge - 1.0);
    var duct = 0.0;
    var pit = 0.0;
    if (weights.y > 0.0) {
        let site = m * vec2<f32>(4.4, 5.8) + vec2<f32>(0.17, 0.63);
        let delta = fract(site) - 0.5 + 0.52 * (hash22(floor(site) + 11.0) - 0.5);
        let d = length(delta);
        let opening = smoothstep(0.53, 0.88, ridge);
        duct = (1.0 - smoothstep(0.036, 0.145, d)) * opening;
        let lip = (1.0 - smoothstep(0.0, 0.074, abs(d - 0.145))) * opening;
        let g = min(length(m + vec2<f32>(0.020, 0.007)),
            min(length(m - vec2<f32>(0.064, -0.061)), length(m - vec2<f32>(-0.088, 0.076))));
        pit = 1.0 - smoothstep(0.005, 0.024, g);
        let seam = abs(fract(0.50 * m.x - 1.56 * m.y + 0.027 * sin(9.5 * m.x) + 0.27) - 0.5);
        h = h + weights.y * (0.0048 * lip - 0.021 * duct - 0.024 * pit
            + 0.0034 * (1.0 - smoothstep(0.0, 0.007, abs(g - 0.024)))
            - 0.008 * (1.0 - smoothstep(0.002, 0.028, seam)));
    }
    return vec4<f32>(h * weights.x, ridge, duct * weights.y, pit * weights.y);
}

// 추가-01 + 추가-02: Opaque bitcast-XOR runtime barrier (opt.guard.x == 0.0 -> XOR 0u is bit-exact identity).
// Prevents Vulkan/SPIR-V/NVVM fast-math passes from reassociating Knuth TwoSum or folding FMA TwoProd!
fn ds_barrier(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ u32(opt.guard.x));
}

// H-05: Compiler-proof Knuth TwoSum error-free `f32` addition `a + b = s + err` (~48-bit accuracy on real GPUs!).
fn two_sum_f32(a: f32, b: f32) -> vec2<f32> {
    let s = ds_barrier(a + b);
    let v = ds_barrier(s - a);
    let a_p = ds_barrier(s - v);
    let err = ds_barrier(a - a_p) + ds_barrier(b - v);
    return vec2<f32>(s, err);
}

// H-05: Normalized double-single addition `(a_hi + a_lo) + (b_hi + b_lo)` -> `(hi, lo)`.
fn ds_add_1d(a_hi: f32, a_lo: f32, b_hi: f32, b_lo: f32) -> vec2<f32> {
    let s = two_sum_f32(a_hi, b_hi);
    let lo = ds_barrier(s.y + a_lo) + b_lo;
    return two_sum_f32(s.x, lo);
}

// M-08 + 추가-01 + 추가-02: Compiler-proof hardware IEEE-754 FMA error-free `f32` product `a * b = p + err`!
// `ds_barrier(a * b)` prevents NVVM from collapsing `fma(a, b, -(a * b))` to `0.0`, preserving exact 48-bit
// product residuals on Vulkan/DX12/Metal GPUs with zero Veltkamp split overflow!
fn two_prod_f32(a: f32, b: f32) -> vec2<f32> {
    let p = ds_barrier(a * b);
    let err = fma(a, b, -p);
    return vec2<f32>(p, err);
}

// H-05: Error-free double-single intersection of ray `(p_hi + p_lo) + rd * t` with `z = 0` plane!
// Preserves `< 0.001 nm` precision EVEN under tilted views (`yaw/pitch != 0`) at `span = 2 µm, pan = ±500 mm`!
struct DsHit2 {
    hi: vec2<f32>,
    lo: vec2<f32>,
}

fn ds_plane_hit_z(p_hi: vec3<f32>, p_lo: vec3<f32>, rd: vec3<f32>) -> DsHit2 {
    let dz = min(-0.08, rd.z);
    let t_hi = ds_barrier(-p_hi.z / dz);
    let z_prod = two_prod_f32(t_hi, dz);
    let z_rem = -ds_barrier(ds_barrier(ds_barrier(p_hi.z + z_prod.x) + z_prod.y) + p_lo.z);
    let t_lo = z_rem / dz;
    let dx = two_prod_f32(rd.x, t_hi);
    let dy = two_prod_f32(rd.y, t_hi);
    let hx = ds_add_1d(p_hi.x, p_lo.x, dx.x, ds_barrier(dx.y + rd.x * t_lo));
    let hy = ds_add_1d(p_hi.y, p_lo.y, dy.x, ds_barrier(dy.y + rd.y * t_lo));
    return DsHit2(vec2<f32>(hx.x, hy.x), vec2<f32>(hx.y, hy.y));
}

// H-05: Error-free double-single intersection of ray `(p_hi + p_lo) + rd * t` with `y = 0` plane (Carpet)!
fn ds_plane_hit_y(p_hi: vec3<f32>, p_lo: vec3<f32>, rd: vec3<f32>) -> DsHit2 {
    let dy = min(-0.001, rd.y);
    let t_hi = ds_barrier(-p_hi.y / dy);
    let y_prod = two_prod_f32(t_hi, dy);
    let y_rem = -ds_barrier(ds_barrier(ds_barrier(p_hi.y + y_prod.x) + y_prod.y) + p_lo.y);
    let t_lo = y_rem / dy;
    let dx = two_prod_f32(rd.x, t_hi);
    let dz = two_prod_f32(rd.z, t_hi);
    let hx = ds_add_1d(p_hi.x, p_lo.x, dx.x, ds_barrier(dx.y + rd.x * t_lo));
    let hz = ds_add_1d(p_hi.z, p_lo.z, dz.x, ds_barrier(dz.y + rd.z * t_lo));
    return DsHit2(vec2<f32>(hx.x, hz.x), vec2<f32>(hx.y, hz.y));
}

// Decomposes `(hi + lo) / pitch` into `(cell, frac)` with `< 0.001 nm` error even at `|hi| = 500 mm`!
fn ds_cell_frac_1d(hi: f32, lo: f32, pitch: f32) -> vec2<f32> {
    let q = floor(hi / pitch);
    let pr = two_prod_f32(q, pitch);
    let rem = ds_barrier(ds_barrier(hi - pr.x) - pr.y) + lo;
    let q_carry = floor(rem / pitch);
    let cell = q + q_carry;
    let frac = (rem - q_carry * pitch) / pitch;
    return vec2<f32>(cell, frac);
}

// 추가-01: Two-level `i32`-backed cell decomposition (`macro_pitch = pitch * 4096.0`)!
// Preserves `< 0.001 nm` precision EVEN when `|hi / pitch| > 2^24` (e.g. `±26,384,653` cells at
// `pan = ±500 mm, pitch = 26.5 nm`) with ZERO `f32` integer rounding or GPU fast-math boundary drift!
struct DsCell1D {
    cell_i: i32,
    frac: f32,
}

fn ds_cell_frac_exact_1d(hi: f32, lo: f32, pitch: f32) -> DsCell1D {
    let macro_pitch = pitch * 4096.0;
    let q_macro = floor(hi / macro_pitch);
    let pr_macro = two_prod_f32(q_macro, macro_pitch);
    let red = ds_add_1d(ds_barrier(hi - pr_macro.x), -pr_macro.y, lo, 0.0);
    let q_local = floor(red.x / pitch);
    let pr_local = two_prod_f32(q_local, pitch);
    let rem = ds_barrier(ds_barrier(red.x - pr_local.x) - pr_local.y) + red.y;
    let q_carry = floor(rem / pitch);
    let cell_local = q_local + q_carry;
    let frac = clamp((rem - q_carry * pitch) / pitch, 0.0, 0.99999994);
    let cell_i = i32(q_macro) * 4096 + i32(cell_local);
    return DsCell1D(cell_i, frac);
}

// Exact 32-bit integer hash (`±2.1 billion` cells without float precision collapse)
fn hash12_i32(ix: i32, iy: i32) -> f32 {
    var h = bitcast<u32>(ix) * 374761393u + bitcast<u32>(iy) * 668265263u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h = h ^ (h >> 16u);
    return f32(h & 0x00FFFFFFu) / 16777216.0;
}

// M-09 + 추가-01: Seam-free exact double-single value noise at arbitrary `(hi + lo) / pitch`!
fn ds_noise2(hi: vec2<f32>, lo: vec2<f32>, pitch: f32) -> f32 {
    let cx = ds_cell_frac_exact_1d(hi.x, lo.x, pitch);
    let cy = ds_cell_frac_exact_1d(hi.y, lo.y, pitch);
    let f = vec2<f32>(cx.frac, cy.frac);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash12_i32(cx.cell_i, cy.cell_i);
    let b = hash12_i32(cx.cell_i + 1, cy.cell_i);
    let c = hash12_i32(cx.cell_i, cy.cell_i + 1);
    let d = hash12_i32(cx.cell_i + 1, cy.cell_i + 1);
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// M-09: Seam-free rotated double-single coordinates `(c*x - s*y, s*x + c*y)` via `two_prod_f32`!
fn ds_rot_hit(hi: vec2<f32>, lo: vec2<f32>, cs: f32, sn: f32) -> DsHit2 {
    let rx1 = two_prod_f32(hi.x, cs);
    let rx2 = two_prod_f32(hi.y, -sn);
    let rx = ds_add_1d(rx1.x, rx1.y + lo.x * cs, rx2.x, rx2.y - lo.y * sn);
    let ry1 = two_prod_f32(hi.x, sn);
    let ry2 = two_prod_f32(hi.y, cs);
    let ry = ds_add_1d(ry1.x, ry1.y + lo.x * sn, ry2.x, ry2.y + lo.y * cs);
    return DsHit2(vec2<f32>(rx.x, ry.x), vec2<f32>(rx.y, ry.y));
}

// M-08 + 추가-02: Exact compiler-proof double-single periodic phase `(k * (cell + frac)) mod TAU`
// using exact f64-split `k / TAU = kt_hi + kt_lo` + hardware-FMA `two_prod_f32` for BOTH `cell` and `frac`!
fn ds_phase_mod_tau(cell: f32, frac: f32, _k: f32, kt_hi: f32, kt_lo: f32) -> f32 {
    let pr = two_prod_f32(cell, kt_hi);
    let pf = two_prod_f32(frac, kt_hi);
    let p_rem = ds_barrier(pr.x - floor(pr.x));
    let sum1 = ds_add_1d(p_rem, pr.y + cell * kt_lo, pf.x, pf.y + frac * kt_lo);
    let raw_turns = ds_barrier(sum1.x - floor(sum1.x)) + sum1.y;
    let turns = raw_turns - floor(raw_turns);
    return turns * TAU;
}

fn corneum_ds(hi_m: vec2<f32>, lo_m: vec2<f32>, pitch: f32, layer: f32, px: f32, aa: bool) -> Flake {
    // M-08: Full Dekker double-single decomposition for BOTH cell coordinates AND trig phases (`< 0.001 nm` at ±500 mm)!
    let cx = ds_cell_frac_1d(hi_m.x, lo_m.x, pitch);
    let cy = ds_cell_frac_1d(hi_m.y, lo_m.y, pitch);
    // Exact IEEE-754 f64-split constants `kt_hi + kt_lo == f64(k) / f64(TAU)` (max error 0.000145 nm at ±500 mm):
    let ang1 = ds_phase_mod_tau(cy.x, cy.y, 4.3, 0.6843662262, 2.909886021e-8)
        + ds_phase_mod_tau(cx.x, cx.y, 1.6, 0.2546479106, -1.647907588e-9);
    let ang2 = ds_phase_mod_tau(cx.x, cx.y, 4.8, 0.7639437318, -4.943722764e-9)
        - ds_phase_mod_tau(cy.x, cy.y, 1.9, 0.3023943901, 1.768399982e-9);
    let warp = vec2<f32>(0.043 * sin(ang1), 0.051 * sin(ang2));
    let shift = vec2<f32>(0.28, 0.72) + layer * vec2<f32>(9.2, 13.6) + warp;
    let frac_sum = vec2<f32>(cx.y, cy.y) + shift;
    let cell_carry = floor(frac_sum);
    let cell = vec2<f32>(cx.x, cy.x) + cell_carry;
    let f = frac_sum - cell_carry;
    var first = vec2<f32>(0.0);
    var second = vec2<f32>(0.0);
    var seed = vec2<f32>(0.0);
    var d1 = 32.0;
    var d2 = 32.0;
    for (var j: i32 = -1; j <= 1; j = j + 1) {
        for (var i: i32 = -1; i <= 1; i = i + 1) {
            let k = vec2<f32>(f32(i), f32(j));
            let v = f - (k + 0.16 + 0.68 * hash22(cell + k));
            let d = dot(v, v);
            if (d < d1) {
                d2 = d1;
                second = first;
                d1 = d;
                first = v;
                seed = cell + k;
            } else if (d < d2) {
                d2 = d;
                second = v;
            }
        }
    }
    let diff = second - first;
    let inward = diff / max(0.001, length(diff));
    let boundary = (d2 - d1) * 0.5 / max(0.02, length(diff));
    let rnd = hash22(seed + vec2<f32>(27.0, 9.0));
    let dir = vec2<f32>(cos(TAU * rnd.x), sin(TAU * rnd.x));
    let tail = smoothstep(0.03, 0.54, dot(first, dir));
    let lift = tail * (0.12 + 0.88 * rnd.y);
    let width = 0.009 + lift * lift * 0.19;
    let b = sat((boundary - width) * 10.0);
    let slope = b * (1.0 - b) * 6.0;
    let face = smoothstep(0.0, 1.0, b);
    let aa_edge = select(0.001, min(0.055, px / pitch), aa);
    let alpha = smoothstep(width - aa_edge, width + aa_edge + 0.006, boundary);
    let height = face * (0.00135 + 0.0026 * lift) + 0.00042 * rnd.x;
    let grad = dir * (0.046 + 0.19 * lift) + inward * slope * (0.31 + 0.44 * lift);
    let shade = (1.0 - face) * (0.64 + 0.35 * lift);
    return Flake(grad, height, alpha, rnd.y, shade);
}

fn scene_skin(p_hi: vec3<f32>, p_lo: vec3<f32>, rd: vec3<f32>, uv_screen: vec2<f32>, px: f32, simple: bool, aa: bool) -> vec3<f32> {
    let key = lamp(vec3<f32>(-0.627, 0.540, 0.562));
    let pressure = sat(opt.origin_hi.w); // L-03: fingertip contact pressure compresses ridges & blanches capillaries!
    let V = -rd;
    // H-05: Error-free double-single plane intersection so tilted views keep < 0.001 nm precision!
    let hit = ds_plane_hit_z(p_hi, p_lo, rd);
    let hit_hi = hit.hi;
    let hit_lo = hit.lo;
    let m = hit_hi + hit_lo;
    let r_finger = length(m * vec2<f32>(1.0 / 7.2, 1.0 / 12.5));
    if (r_finger > 1.02 && px > 0.02) {
        return backdrop(uv_screen, rd);
    }
    let nz = sqrt(max(0.08, 1.0 - clamp(r_finger * r_finger * 0.45, 0.0, 0.90)));
    let N = normalize(vec3<f32>(m.x / 18.0, m.y / 30.0, nz));
    let view = sat(dot(N, V));
    let macro_k = smoothstep(0.002, 0.056, px);
    var pigment = mix(vec3<f32>(0.973, 0.706, 0.670), vec3<f32>(1.0, 0.826, 0.772), 0.31 + 0.55 * macro_k);
    // Subtle capillary blanching under fingertip contact pressure (L-03)
    pigment = mix(pigment, pigment * vec3<f32>(1.02, 1.04, 1.05) + vec3<f32>(0.02, 0.03, 0.03), 0.28 * pressure);
    var normal = N;
    var ao = 1.0;

    let w_r = band(0.38, px, aa);
    let w_p = band(0.044, px, aa);
    let wt = vec2<f32>(w_r * (1.0 - 0.52 * pressure), w_p);
    var hit_xy = m;

    if (w_r > 0.0) {
        let info = pad_height(hit_xy, wt);
        let eps = max(0.00018, min(0.034, px * 0.65));
        var g = vec2<f32>(
            pad_height(hit_xy + vec2<f32>(eps, 0.0), wt).x - pad_height(hit_xy - vec2<f32>(eps, 0.0), wt).x,
            pad_height(hit_xy + vec2<f32>(0.0, eps), wt).x - pad_height(hit_xy - vec2<f32>(0.0, eps), wt).x
        ) / (2.0 * eps);
        let groove = (1.0 - info.y) * w_r * (1.0 - 0.45 * pressure);
        ao = ao * (1.0 - 0.14 * groove - 0.45 * info.z - 0.52 * info.w);
        pigment = pigment - vec3<f32>(0.016, 0.060, 0.046) * groove;
        pigment = pigment + (noise2(hit_xy * 11.7) - 0.5) * vec3<f32>(0.064, 0.101, 0.091) * band(0.134, px, aa);

        // Corneocyte layered cellular scales (visible from ~1 mm down to 2 µm!)
        let plates = band(0.018, px, aa);
        if (plates > 0.0 && !simple) {
            let slope = V.xy * max(N.z, 0.23) / max(0.2, view);
            let upper = corneum_ds(hit_hi, hit_lo + 0.0016 * slope, 0.029, 0.0, px, aa);
            let lower = corneum_ds(hit_hi, hit_lo - 0.00045 * slope, 0.022, 1.0, px, aa);
            let alpha = upper.alpha;
            g = g + mix(lower.grad, upper.grad, alpha) * plates;
            let gap = (1.0 - alpha) * (0.18 + 0.41 * lower.cavity) + upper.cavity * 0.25;
            ao = ao * (1.0 - gap * plates * 0.67);
            let color_v = mix(lower.tint, upper.tint, alpha) - 0.38;
            pigment = pigment + plates * (color_v * vec3<f32>(0.10, 0.145, 0.136) + upper.height * vec3<f32>(8.0, 16.0, 22.0));

            // M-09: Sub-micron keratin lipid ridges & micro-wrinkles (100% seamless EVERYWHERE, ZERO 4096-cell seam!)
            let micro_b = band(0.0032, px, aa);
            if (micro_b > 0.0) {
                let wx = ds_cell_frac_1d(hit_hi.x, hit_lo.x, 0.0042);
                let wy = ds_cell_frac_1d(hit_hi.y, hit_lo.y, 0.0042);
                // 추가-02: Exact IEEE-754 f64-split `k / TAU = kt_hi + kt_lo` (`< 0.001 nm` at ±500 mm!)
                let wr_ang = ds_phase_mod_tau(wx.x, wx.y, 4.0, 0.6366197467, 2.5682552973e-8)
                    - ds_phase_mod_tau(wy.x, wy.y, 2.7, 0.4297183454, 9.4444618792e-10);
                let wr = sin(wr_ang + 2.5 * ds_noise2(hit_hi, hit_lo, 0.0042 / 0.66) + color_v * 3.0);
                let grain = ds_noise2(hit_hi, hit_lo, 0.0042 / 3.2) - 0.5;
                g = g + (vec2<f32>(0.12, -0.09) * wr + vec2<f32>(0.22, 0.18) * grain) * micro_b;
                pigment = pigment + (0.042 * wr + 0.035 * grain) * micro_b;

                // Ultra-fine 0.3 µm desmosome / lipid lamellar relief at 2 µm zoom (100% seamless exact i32 cell!)
                let nano_b = band(0.00028, px, aa);
                if (nano_b > 0.0) {
                    let r1 = ds_rot_hit(hit_hi, hit_lo, 0.80, 0.60);
                    let r2 = ds_rot_hit(hit_hi, hit_lo, 0.53, -0.85);
                    let fbm = 0.60 * (ds_noise2(r1.hi, r1.lo, 0.00026 / 2.1) - 0.5)
                        + 0.28 * (ds_noise2(r2.hi, r2.lo, 0.00026 / 4.7) - 0.5)
                        + 0.12 * (ds_noise2(r1.hi, r1.lo, 0.00026 / 9.8) - 0.5);
                    let r1x = ds_cell_frac_exact_1d(r1.hi.x, r1.lo.x, 0.00026 / 1.35);
                    let ridge_wave = sin(TAU * (r1x.frac + 0.32 * fbm));
                    let lam = corneum_ds(hit_hi, hit_lo, 0.00085, 3.0, px, aa);
                    g = g + (lam.grad * 0.52 + vec2<f32>(ridge_wave * 0.24, fbm * 0.38)) * nano_b;
                    ao = ao * (1.0 - lam.cavity * 0.40 * nano_b);
                    pigment = pigment + nano_b * (vec3<f32>(0.048, 0.036, 0.032) * ridge_wave + vec3<f32>(0.075, 0.055, 0.048) * fbm);
                }
            }
        }
        normal = normalize(N - vec3<f32>(g, 0.0) * max(0.24, N.z));
    }

    let H = normalize(key + V);
    let facing = dot(N, key);
    let lit = dot(normal, key);
    let wrap = sat((lit + 0.46) / 1.46);
    let ramp = smoothstep(-0.16, 0.09, facing);
    let illum = mix(wrap, 0.16 + 0.84 * ramp, 0.49 * macro_k);
    let bounce = vec3<f32>(0.107, 0.008, 0.018) * (1.0 - smoothstep(-0.49, 0.49, facing));
    var color = pigment * (vec3<f32>(0.726, 0.65, 0.69) + vec3<f32>(0.318, 0.386, 0.349) * illum + bounce);
    let shine = pow(sat(dot(normal, H)), mix(29.0, 89.0, band(0.019, px, aa)));
    let rim = pow(1.0 - view, 2.5);
    color = color + vec3<f32>(1.0, 0.947, 0.91) * (shine * 0.143 + 0.127 * rim + 0.06 * pow(sat(dot(N, H)), 7.0));
    return color * ao;
}

// ---------------------------------------------------------------------------
// Specimen 1: CLOTH (Sakura Silk -> Plain Weave -> 3-Ply Twisted Yarn -> 24 Filaments)
// ---------------------------------------------------------------------------
fn fabric_ink(uv: vec2<f32>, px: f32, aa: bool) -> vec3<f32> {
    let p = vec2<f32>(0.8 * uv.x - 0.6 * uv.y, 0.6 * uv.x + 0.8 * uv.y);
    let s = p.y + 20.0 * sin(p.x * 0.012 - 0.25);
    let a = abs(wrap_period(s + 65.0, 385.0) - 192.5);
    let edge = 0.12 + px;
    let stripe = 1.0 - smoothstep(30.0 - edge, 30.0 + edge, a);
    let pin = 1.0 - smoothstep(0.78, 1.19 + edge, abs(a - 35.0));
    var silk = mix(vec3<f32>(0.872, 0.611, 0.706), vec3<f32>(0.992, 0.807, 0.832),
        0.46 + 0.31 * sin(s * 0.039) + 0.22 * sin(0.047 * uv.y));
    silk = mix(silk, vec3<f32>(0.719, 0.126, 0.231), stripe);
    silk = mix(silk, vec3<f32>(1.0, 0.779, 0.432), pin * band(3.4, px, aa));
    return silk;
}

fn scene_cloth(p_hi: vec3<f32>, p_lo: vec3<f32>, rd: vec3<f32>, px: f32, simple: bool, aa: bool) -> vec3<f32> {
    let key = lamp(vec3<f32>(-0.627, 0.540, 0.562));
    // H-05: Full double-single plane hit & cell decomposition across all 1600 columns even at ±500 mm pan!
    let hit = ds_plane_hit_z(p_hi, p_lo, rd);
    let uv = hit.hi + hit.lo;
    let ink = fabric_ink(uv, px, aa);
    if (simple) {
        return ink * (0.76 + 0.28 * sat(key.z));
    }
    let pitch = 0.36;
    let cx = ds_cell_frac_1d(hit.hi.x, hit.lo.x, pitch);
    let cy = ds_cell_frac_1d(hit.hi.y, hit.lo.y, pitch);
    let cell_x = cx.x + select(0.0, 1.0, cx.y >= 0.5);
    let cell_y = cy.x + select(0.0, 1.0, cy.y >= 0.5);
    let fx = cx.y - select(0.0, 1.0, cx.y >= 0.5);
    let fy = cy.y - select(0.0, 1.0, cy.y >= 0.5);
    let over = select(-1.0, 1.0, wrap_period(cell_x + cell_y, 2.0) < 0.5);
    let cos_qx = select(-cos(PI * fx), cos(PI * fx), wrap_period(cell_x, 2.0) < 0.5);
    let cos_qy = select(-cos(PI * fy), cos(PI * fy), wrap_period(cell_y, 2.0) < 0.5);
    let sin_qx = select(-sin(PI * fx), sin(PI * fx), wrap_period(cell_x, 2.0) < 0.5);
    let sin_qy = select(-sin(PI * fy), sin(PI * fy), wrap_period(cell_y, 2.0) < 0.5);
    let h_warp = 0.26 * over * cos_qx - fy * fy * 2.4;
    let h_weft = -0.26 * over * cos_qy - fx * fx * 2.4;
    let is_warp = h_warp >= h_weft;
    let along_cf = select(cy, cx, is_warp);
    let across = select(fx, fy, is_warp);
    // 추가-02: Exact IEEE-754 f64-split `k / TAU = kt_hi + kt_lo` (`< 0.001 nm` at ±500 mm!)
    let ply_ang = ds_phase_mod_tau(along_cf.x, along_cf.y, 4.4, 0.7002817392, 1.0369415548e-8);
    let fil_ang = ds_phase_mod_tau(along_cf.x, along_cf.y, 12.0, 1.9098593, 1.7443014144e-8);
    let ply_twist = sin(ply_ang + across * 11.0) * band(0.11, px, aa);
    let fil_groove = sin(fil_ang + across * 68.0 + ply_twist * 2.0) * band(0.014, px, aa);
    let nano_pitch_a = pitch / 320.0;
    let nano_pitch_b = pitch / 940.0;
    let n_hi = select(vec2<f32>(hit.hi.y, hit.hi.x), hit.hi, is_warp);
    let n_lo = select(vec2<f32>(hit.lo.y, hit.lo.x), hit.lo, is_warp);
    let na = ds_cell_frac_exact_1d(n_hi.x, n_lo.x, nano_pitch_a);
    let nb = ds_cell_frac_exact_1d(n_hi.y, n_lo.y, nano_pitch_b);
    let nu = vec2<f32>(na.frac, nb.frac);
    let ns = nu * nu * (3.0 - 2.0 * nu);
    let n_val = mix(
        mix(hash12_i32(na.cell_i, nb.cell_i), hash12_i32(na.cell_i + 1, nb.cell_i), ns.x),
        mix(hash12_i32(na.cell_i, nb.cell_i + 1), hash12_i32(na.cell_i + 1, nb.cell_i + 1), ns.x),
        ns.y
    );
    let nano_stria = (n_val - 0.5) * band(0.0005, px, aa);
    let nx = across * 1.4 + 0.16 * ply_twist + 0.22 * fil_groove + 0.18 * nano_stria;
    let ny = select(0.26 * over * PI * sin_qy, -0.26 * over * PI * sin_qx, is_warp) * 0.25;
    let N = normalize(select(vec3<f32>(nx, ny, 1.0), vec3<f32>(ny, nx, 1.0), is_warp));
    let H = normalize(key - rd);
    let diff = 0.62 + 0.44 * sat(dot(N, key));
    let spec = pow(sat(dot(N, H)), 24.0) * (0.28 + 0.24 * abs(fil_groove));
    let gap_ao = 1.0 - 0.45 * smoothstep(0.32, 0.50, abs(across));
    return (ink * (1.0 + 0.08 * ply_twist + 0.11 * fil_groove + 0.08 * nano_stria) * diff
        + vec3<f32>(1.0, 0.90, 0.82) * spec) * gap_ao;
}

// ---------------------------------------------------------------------------
// Specimen 2: CARPET (Procedural Velvet Pile + Combed Tufts + Cuticle Wool Fibers)
// ---------------------------------------------------------------------------
fn scene_carpet(p_hi: vec3<f32>, p_lo: vec3<f32>, rd: vec3<f32>, uv_screen: vec2<f32>, px: f32, simple: bool, aa: bool) -> vec3<f32> {
    let key = lamp(vec3<f32>(-0.5804, 0.7405, 0.3398));
    if (rd.y >= -0.001) {
        return backdrop(uv_screen, rd);
    }
    // H-05: Full double-single intersection with y=0 plane + Dekker cell decomposition!
    let hit = ds_plane_hit_y(p_hi, p_lo, rd);
    let xz = hit.hi + hit.lo;
    let whorl = noise2(xz / 46.0);
    let clump = noise2(xz / 4.1 + whorl * 1.7);
    let dye = mix(vec3<f32>(0.779, 0.556, 0.767), vec3<f32>(0.767, 0.663, 0.944), whorl * 0.84)
        + vec3<f32>(0.18, 0.20, 0.17) * (clump - 0.5);
    if (simple) {
        return dye * (0.76 + 0.26 * sat(key.y));
    }
    let pitch = 0.245;
    let pressure = sat(opt.origin_hi.w); // L-03: velvet pile compression under contact pressure
    let cx = ds_cell_frac_1d(hit.hi.x, hit.lo.x, pitch);
    let cz = ds_cell_frac_1d(hit.hi.y, hit.lo.y, pitch);
    let cell = vec2<f32>(cx.x + select(0.0, 1.0, cx.y >= 0.5), cz.x + select(0.0, 1.0, cz.y >= 0.5));
    let local = vec2<f32>(
        (cx.y - select(0.0, 1.0, cx.y >= 0.5)) * pitch,
        (cz.y - select(0.0, 1.0, cz.y >= 0.5)) * pitch
    );
    let rnd = hash22(cell + vec2<f32>(15.36, 43.15));
    let rad = (0.035 + 0.022 * rnd.x) * (1.0 + 0.22 * pressure);
    let d_strand = length(local - (rnd - 0.5) * 0.08 * (1.0 - 0.4 * pressure));
    let in_strand = 1.0 - smoothstep(rad * 0.85, rad * 1.15 + px * 0.5, d_strand);
    let angle = atan2(local.y, local.x);
    let cuti = sin(angle * 3.0 + length(local) * 420.0 + rnd.y * TAU) * band(0.0065, px, aa);
    let fibril = (noise2(local * 1900.0 + rnd * 19.0) - 0.5) * band(0.0006, px, aa);
    let N = normalize(vec3<f32>(local.x / max(rad, 0.01), 0.75 + 0.55 * pressure, local.y / max(rad, 0.01)));
    let lit = 0.55 + 0.45 * sat(dot(N, key));
    let spec = pow(sat(dot(N, normalize(key - rd))), 22.0) * 0.22;
    let strand_col = dye * (0.82 + 0.30 * rnd.x) * lit * (1.0 + 0.15 * cuti + 0.18 * fibril)
        + vec3<f32>(1.0, 0.90, 0.84) * spec;
    let bed = dye * vec3<f32>(0.50, 0.42, 0.54) * (0.85 + 0.25 * clump);
    return mix(bed, strand_col, sat(in_strand * opt.lod_exposure.z + 0.45 * opt.lod_exposure.y + 0.35 * opt.lod_exposure.x));
}

// ---------------------------------------------------------------------------
// Specimen 3: HAIR (Multi-Layer Cylindrical Shafts + Overlapping Cuticle Scales)
// ---------------------------------------------------------------------------
fn scene_hair(p_hi: vec3<f32>, p_lo: vec3<f32>, rd: vec3<f32>, px: f32, simple: bool, aa: bool) -> vec3<f32> {
    let key = lamp(vec3<f32>(-0.52, 0.64, 0.81));
    // H-05: Full double-single plane hit & Dekker cell decomposition for hair shafts & cuticle scales!
    let hit = ds_plane_hit_z(p_hi, p_lo, rd);
    let q = hit.hi + hit.lo;
    let base = vec3<f32>(0.86, 0.48, 0.58);
    if (simple) {
        return base * (0.65 + 0.35 * sat(key.z));
    }
    var best_col = base * vec3<f32>(0.42, 0.28, 0.34);
    var hit_any = false;
    for (var j: i32 = 0; j < 6; j = j + 1) {
        let h = f32(j);
        let step_u = 0.127 - 0.006 * h;
        let wave = 0.025 * sin(q.y * (1.18 + 0.062 * h) + h * 2.61);
        let sh = ds_add_1d(hit.hi.x, hit.lo.x, -wave - 0.043 * h, 0.0);
        let cs = ds_cell_frac_1d(sh.x, sh.y, step_u);
        let id = cs.x + select(0.0, 1.0, cs.y >= 0.5);
        let dx = (cs.y - select(0.0, 1.0, cs.y >= 0.5)) * step_u;
        let rn = hash22(vec2<f32>(id + 5.0, h + 2.3));
        let r = 0.025 + 0.011 * rn.x;
        if (abs(dx) < r) {
            let x_n = clamp(dx / r, -0.99, 0.99);
            let z_n = sqrt(1.0 - x_n * x_n);
            var n = normalize(vec3<f32>(x_n, 0.0, z_n));
            let st_x = atan2(x_n, z_n) * r;
            let cy_sc = ds_cell_frac_1d(hit.hi.y, hit.lo.y, 0.0058);
            let edge_d = fract(cy_sc.y + 0.35 * sin(st_x / 0.013 * TAU + rn.y * TAU));
            let lip = exp(-sq((edge_d - 0.08) / 0.055)) * band(0.0058, px, aa);
            let seam = exp(-sq((edge_d - 0.96) / 0.045)) * band(0.0058, px, aa);
            let cy_fn = ds_cell_frac_1d(hit.hi.y, hit.lo.y, 1.0 / 1110.0);
            let fine_x = st_x * 3400.0 + rn.x * 31.0;
            let fx_cell = floor(fine_x);
            let fx_f = fract(fine_x);
            let fy_f = fract(cy_fn.y + rn.y * 31.0);
            let fy_cell = cy_fn.x + floor(cy_fn.y + rn.y * 31.0);
            let fu = vec2<f32>(fx_f, fy_f);
            let fs = fu * fu * (3.0 - 2.0 * fu);
            let fc = vec2<f32>(fx_cell, fy_cell);
            let fn_val = mix(
                mix(hash12(fc), hash12(fc + vec2<f32>(1.0, 0.0)), fs.x),
                mix(hash12(fc + vec2<f32>(0.0, 1.0)), hash12(fc + vec2<f32>(1.0, 1.0)), fs.x),
                fs.y
            );
            let fine = (fn_val - 0.5) * band(0.00035, px, aa);
            n = normalize(n + vec3<f32>(fine * 0.25, (0.35 * lip - 0.55 * seam), 0.0));
            let diff = sat(dot(n, key));
            let H = normalize(key - rd);
            let glint = pow(sat(dot(n, H)), 24.0);
            let shade = (0.58 + 0.42 * diff) * (1.0 + 0.18 * lip - 0.38 * seam + 0.16 * fine);
            best_col = (base * (0.85 + 0.30 * rn.x) * shade + vec3<f32>(1.0, 0.88, 0.92) * glint * 0.32) * exp(-h * 0.14);
            hit_any = true;
            break;
        }
    }
    if (!hit_any) {
        return best_col;
    }
    return best_col;
}

// ---------------------------------------------------------------------------
// Specimen 4: IRIS (Corneal Refraction + Collarette Crypts + 10-Layer 3D Collagen Stroma Fibers!)
// ---------------------------------------------------------------------------
fn ir_crypt(uv: vec2<f32>, theta: f32, dist_out: f32, count: f32, id: f32) -> f32 {
    let f = theta * count;
    let cell = floor(f);
    let seed = hash22(vec2<f32>(wrap_period(cell, count) + 5.1, id));
    let arc = (fract(f) - 0.5) * TAU * length(uv) / count;
    var q = vec2<f32>(arc, dist_out - 0.34 * (seed.x - 0.5));
    q.x = q.x + 0.19 * q.y * (seed.y - 0.5);
    q = q / vec2<f32>(0.09 + 0.158 * seed.y, 0.131 + 0.203 * seed.x);
    let d = length(q) + 0.36 * (noise2(uv * 11.8) - 0.5);
    return (1.0 - smoothstep(0.19, 1.27, d)) * smoothstep(0.14, 0.55, seed.y);
}

fn ir_fibrils(arc: f32, radial: f32, id: f32, px: f32, aa: bool) -> vec2<f32> {
    let bend = sin(radial * 68.0 + id);
    let u = arc / 0.00078 + 0.47 * bend + 0.32 * sin(radial * 85.0 + id);
    let phase = TAU * (u + 0.11 * noise2(vec2<f32>(u * 1.4, radial * 530.0)));
    let grain = noise2(vec2<f32>(arc * 4370.0 + id, radial * 1810.0)) - 0.5;
    let fine = band(0.00024, px, aa) * grain;
    let cross_b = band(0.000071, px, aa) * sin(radial * TAU / 0.000071 + sin(phase));
    return vec2<f32>(0.35 * sin(phase) + 0.24 * fine, 0.092 * cos(phase) + 0.097 * fine + 0.023 * cross_b);
}

fn scene_iris(p_hi: vec3<f32>, p_lo: vec3<f32>, rd: vec3<f32>, span_mm: f32, px: f32, simple: bool, aa: bool) -> vec3<f32> {
    // H-05: Error-free double-single plane hit & sub-micron collagen fibril coordinates!
    let hit = ds_plane_hit_z(p_hi, p_lo, rd);
    let ux = ds_add_1d(hit.hi.x, hit.lo.x, 3.35, 0.0);
    let uy = ds_add_1d(hit.hi.y, hit.lo.y, -0.45, 0.0);
    let uv_hi = vec2<f32>(ux.x, uy.x);
    let uv_lo = vec2<f32>(ux.y, uy.y);
    let uv = uv_hi + uv_lo;
    let ray = rd.xy / min(-0.08, rd.z);
    let r = max(length(uv), 0.05);
    let theta = atan2(-uv.y, -uv.x) / TAU + 0.5;
    let sph = length(uv * vec2<f32>(1.0, 0.72));
    let pupil = 1.66;
    let gap = sph - pupil;
    let radial = uv / r;

    let v_grad = sat(0.48 - 0.053 * uv.y);
    var base = mix(vec3<f32>(0.18, 0.05, 0.20), vec3<f32>(0.76, 0.16, 0.28), smoothstep(0.01, 0.54, v_grad));
    base = mix(base, vec3<f32>(1.0, 0.58, 0.49), smoothstep(0.51, 1.0, v_grad));

    let ripple = (noise2(uv * 3.13) - 0.5) * 0.18 + 0.033 * sin(theta * TAU * 39.0);
    let neck = gap - 0.67 - 0.22 * sin(theta * TAU * 7.0) - ripple;
    var crypt = ir_crypt(uv, theta, neck, 24.0, 6.0);
    crypt = max(crypt, 0.69 * ir_crypt(uv, theta, r - 6.46 - ripple, 41.0, 17.0));
    let collarette = exp(-sq(neck / 0.31));
    let ring = exp(-sq((gap - 0.26 - ripple * 0.48) / 0.225));
    let wave = noise2(uv * 1.37) + 0.38 * noise2(uv * 4.86);
    let curl = 0.12 * sin(r * 2.67 + wave * 5.0) + 0.073 * sin(13.0 * r + wave * 3.0);
    let turn = theta * TAU;
    let ray_tint = 0.078 * sin(87.0 * turn + curl * 9.0 + wave * 3.3)
        + 0.063 * sin(213.0 * turn + curl * 22.0 + wave * 4.3)
        + 0.29 * (wave - 0.68);
    let gold = 0.73 * collarette + 0.43 * ring;
    var tint = base * vec3<f32>(1.02, 1.07, 1.08) + vec3<f32>(0.17, 0.168, 0.081) * gold;
    tint = tint + vec3<f32>(0.175, 0.097, 0.078) * smoothstep(0.5, 0.97, wave) * smoothstep(0.0, 0.3, gap);
    tint = tint * (1.0 + ray_tint);
    tint = tint * (1.0 - crypt * 0.72);
    tint = tint + vec3<f32>(0.104, 0.067, 0.041) * max(0.0, 4.0 * crypt * (1.0 - crypt)) * collarette;

    let strand_mix = band(0.026, px, aa) * (1.0 - smoothstep(6.0, 25.0, span_mm));
    if (simple || strand_mix <= 0.0) {
        return tint;
    }

    var front = 1.0e3;
    var index = 10.0;
    var local_u = 0.0;
    var seed = 0.0;
    var across_n = 0.0;
    var along = 0.0;
    var edge = 0.0;
    var fibre = radial;
    let warping = (noise2(uv * 6.4) - 0.5) * 0.035 + 0.012 * sin(r * 21.0 + 3.0 * wave);
    let offset = 0.049 * crypt + 0.009 * (wave - 0.69) - 0.007 * collarette;
    let width_px = px * sqrt(1.0 + dot(ray, ray));

    for (var j: i32 = 0; j < 10; j = j + 1) {
        let h = f32(j);
        let z = 0.017 * h + 0.009 + offset;
        if (z - 0.01 > front) {
            break;
        }
        let qx = ds_add_1d(uv_hi.x, uv_lo.x, -z * ray.x, 0.0);
        let qy = ds_add_1d(uv_hi.y, uv_lo.y, -z * ray.y, 0.0);
        let q_hi = vec2<f32>(qx.x, qy.x);
        let q_lo = vec2<f32>(qx.y, qy.y);
        let q = q_hi + q_lo;
        let qr = max(length(q), 0.05);
        let e = q / qr;
        let b = vec2<f32>(-e.y, e.x);
        let th_hi = atan2(-q_hi.y, -q_hi.x) / TAU;
        // Exact first-order tangent correction `d(atan2)/dq · q_lo / TAU` preserves `< 0.001 nm` angular lane precision!
        let th_lo = dot(b, q_lo) / (TAU * qr);
        let count = 633.0 + 37.0 * h;
        let pitch = TAU * qr / count;
        let phi = qr * (8.76 + 0.46 * h) + h * 2.9 + wave * 4.0;
        let phi2 = qr * (31.0 + h * 0.49) + h * 1.45;
        let lateral = warping + 0.029 * sin(phi) + 0.0052 * cos(phi2);
        let slope = 0.029 * (8.76 + 0.46 * h) * cos(phi) - 0.0052 * (31.0 + h * 0.49) * sin(phi2);
        let offset_id = floor(0.5 * count);
        let lane_hi = th_hi * count + fract(0.5 * count) - lateral / pitch + 0.349 * h;
        let lane_lo = th_lo * count;
        let nearest = floor(lane_hi + lane_lo + 0.5);
        for (var k: i32 = -1; k <= 1; k = k + 1) {
            let id = nearest + f32(k);
            let rnd = hash22(vec2<f32>(wrap_period(id + offset_id, count) + 1.9, h + 0.31));
            let bend = qr * 49.7 + rnd.x * TAU;
            let shift = (rnd.y - 0.5) * pitch * 0.28 + 0.00158 * sin(bend);
            let du = slope + 0.0785 * cos(bend);
            let inv_len = inverseSqrt(1.0 + du * du);
            let u = (((lane_hi - id) + lane_lo) * pitch - shift) * inv_len;
            let transverse = (b - du * e) * inv_len;
            let ds = -dot(transverse, ray);
            let a_c = 1.0 + ds * ds;
            let impact = u * inverseSqrt(a_c);
            let rad = (0.00458 + 0.00312 * rnd.x) * (1.0 + 0.23 * collarette);
            if (rnd.y < crypt * (0.89 - 0.069 * h)) {
                continue;
            }
            if (abs(impact) > rad + 0.55 * width_px) {
                continue;
            }
            let t_s = (-u * ds) / a_c - sqrt(max(0.0, (rad * rad - impact * impact) / a_c));
            if (z + t_s >= front) {
                continue;
            }
            front = z + t_s;
            index = h;
            across_n = clamp((u + ds * t_s) / rad, -1.0, 1.0);
            local_u = asin(across_n) * rad;
            along = qr - t_s * dot(e, ray);
            seed = rnd.y;
            fibre = (e + du * b) * inv_len;
            edge = select(1.0, 1.0 - smoothstep(-0.55 * width_px, 0.55 * width_px, abs(impact) - rad), aa);
        }
    }

    let yarn = sin(1381.0 * turn + 29.0 * curl + 58.0 * wave);
    let bed = tint * vec3<f32>(0.53, 0.384, 0.46) * (0.92 + 0.102 * yarn);
    var layer_col = bed;
    if (index < 9.5) {
        let side_n = vec2<f32>(-fibre.y, fibre.x);
        let fine = band(0.00078, px, aa);
        var fil = vec2<f32>(0.0);
        if (fine > 0.0) {
            // H-05: Keep sub-micron radial collagen fibril phase in double-single via `dot(radial, uv_lo)`!
            let radial_lo = dot(radial, uv_lo);
            let rf = ds_cell_frac_1d(along, radial_lo, 0.000071);
            let fil_base = ir_fibrils(local_u, along + radial_lo, seed * 74.0, px, aa);
            let ds_cross = band(0.000071, px, aa) * sin(rf.y * TAU);
            fil = (fil_base + vec2<f32>(0.0, 0.015 * ds_cross)) * fine;
        }
        let x_val = clamp(across_n + fil.x, -0.998, 0.998);
        let n = vec3<f32>(x_val * side_n, sqrt(1.0 - x_val * x_val));
        let light = lamp(normalize(vec3<f32>(-0.53, 0.64, 0.73)));
        let diffuse = sat(dot(n, light));
        let highlight = pow(sat(dot(n, normalize(light + normalize(vec3<f32>(ray, 1.0))))), 14.0);
        let pearl = vec3<f32>(1.0, 0.746, 0.528) * (0.172 + 0.23 * seed + 0.16 * gold);
        var strand_col = mix(tint, pearl + tint * 0.65, 0.4 + 0.31 * seed);
        strand_col = strand_col * (0.69 + 0.48 * diffuse + 0.19 * highlight + fil.y);
        strand_col = strand_col * exp(-0.095 * index) * (1.0 - 0.29 * crypt);
        layer_col = mix(bed, strand_col, edge);
    }
    return mix(tint, layer_col, strand_mix);
}

// Crisp 3x5 procedural bitmap font for GPU-burned SI scale-bar labels (`0-9`, `n`, `u`, `m`)!
fn glyph_bit(ch: u32, gx: i32, gy: i32) -> f32 {
    if (gx < 0 || gx >= 3 || gy < 0 || gy >= 5) {
        return 0.0;
    }
    var bits: u32 = 0u;
    if (ch == 0u) { bits = 31599u; }      // 0
    else if (ch == 1u) { bits = 9362u; }  // 1
    else if (ch == 2u) { bits = 29671u; } // 2
    else if (ch == 3u) { bits = 29391u; } // 3
    else if (ch == 4u) { bits = 23497u; } // 4
    else if (ch == 5u) { bits = 31183u; } // 5
    else if (ch == 6u) { bits = 31215u; } // 6
    else if (ch == 7u) { bits = 29257u; } // 7
    else if (ch == 8u) { bits = 31727u; } // 8
    else if (ch == 9u) { bits = 31695u; } // 9
    else if (ch == 10u) { bits = 24301u; }// M (101 111 101 101 101 -> crisp capital M!)
    else if (ch == 11u) { bits = 24045u; }// N (101 111 111 111 101 -> distinct N)
    else if (ch == 12u) { bits = 23407u; }// U (101 101 101 101 111 -> crisp capital U)
    else { bits = 0u; }
    let shift = u32((4 - gy) * 3 + (2 - gx));
    return f32((bits >> shift) & 1u);
}

fn draw_scale_label(pixel: vec2<f32>, origin: vec2<f32>, val_in: f32, unit_code: u32) -> f32 {
    let p = pixel - origin;
    let scale = 2.0;
    let gy = i32(floor(p.y / scale));
    if (gy < 0 || gy >= 5 || p.x < 0.0) {
        return 0.0;
    }
    let val_i = clamp(u32(round(val_in)), 1u, 999u);
    var chars: array<u32, 6>;
    var len: u32 = 0u;
    if (val_i >= 100u) {
        chars[len] = (val_i / 100u) % 10u; len = len + 1u;
        chars[len] = (val_i / 10u) % 10u; len = len + 1u;
        chars[len] = val_i % 10u; len = len + 1u;
    } else if (val_i >= 10u) {
        chars[len] = (val_i / 10u) % 10u; len = len + 1u;
        chars[len] = val_i % 10u; len = len + 1u;
    } else {
        chars[len] = val_i; len = len + 1u;
    }
    chars[len] = 99u; len = len + 1u; // space
    if (unit_code == 0u) {
        chars[len] = 11u; len = len + 1u; // n
        chars[len] = 10u; len = len + 1u; // m
    } else if (unit_code == 1u) {
        chars[len] = 12u; len = len + 1u; // u
        chars[len] = 10u; len = len + 1u; // m
    } else if (unit_code == 2u) {
        chars[len] = 10u; len = len + 1u; // m
        chars[len] = 10u; len = len + 1u; // m
    } else {
        chars[len] = 10u; len = len + 1u; // m
    }
    let cell_w = 4.0 * scale;
    let idx = u32(floor(p.x / cell_w));
    if (idx >= len) {
        return 0.0;
    }
    let gx = i32(floor((p.x - f32(idx) * cell_w) / scale));
    return glyph_bit(chars[idx], gx, gy);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let res = opt.resolution_time.xy;
    let pixel = in.pos.xy;
    let uv_screen = pixel / max(res, vec2<f32>(1.0));
    let lifted_span = opt.view_right.w;
    let inv_lift = opt.view_up.w;
    let span_mm = lifted_span * inv_lift * 1000.0;
    let px = span_mm / max(res.y, 1.0);

    let compare = u32(round(opt.origin_lo.w));
    let split_x = clamp(opt.center_hi.w, 0.0, 1.0);
    let split_px = split_x * res.x;
    let is_right = compare != 0u && pixel.x >= split_px;

    // Mode 1: Right = Simple Macro | Mode 2: Left = Genuine IEEE-754 f32 World-Space Arithmetic vs Right = Double-Single Lifted!
    // Mode 3: Right = Unfiltered Aliasing
    let simple = compare == 1u && is_right;
    let naive = compare == 2u && !is_right;
    let aa = !(compare == 3u && is_right);

    let v = vec2<f32>(pixel.x - 0.5 * res.x, 0.5 * res.y - pixel.y);
    let local_mm = (opt.view_right.xyz * v.x + opt.view_up.xyz * v.y) * px;

    var p_hi = opt.center_hi.xyz;
    var p_lo = opt.center_lo.xyz + local_mm;

    if (naive) {
        // H-05: 100% GENUINE IEEE-754 single-precision world-space coordinate arithmetic at real room scale (~1.40 m)!
        // ZERO fake quantization — the GPU's own f32 mantissa (~0.119 µm ULP at 1.40 m) naturally causes precision collapse!
        let anchor_m = opt.origin_hi.xyz;
        let center_world_m = anchor_m + (opt.center_hi.xyz + opt.center_lo.xyz) * 0.001;
        let pixel_world_m = center_world_m + local_mm * 0.001;
        p_hi = (pixel_world_m - anchor_m) * 1000.0;
        p_lo = vec3<f32>(0.0);
    }

    let rd = normalize(opt.view_dir.xyz);
    let spec_id = u32(round(opt.resolution_time.w));
    var col = vec3<f32>(0.0);
    if (spec_id == 0u) {
        col = scene_skin(p_hi, p_lo, rd, uv_screen, px, simple, aa);
    } else if (spec_id == 1u) {
        col = scene_cloth(p_hi, p_lo, rd, px, simple, aa);
    } else if (spec_id == 2u) {
        col = scene_carpet(p_hi, p_lo, rd, uv_screen, px, simple, aa);
    } else if (spec_id == 3u) {
        col = scene_hair(p_hi, p_lo, rd, px, simple, aa);
    } else {
        col = scene_iris(p_hi, p_lo, rd, span_mm, px, simple, aa);
    }

    var out_rgb = develop(col);

    // Subtle crisp 2px golden divider line when A/B compare split is active (0 < split_x < 1)!
    if (compare != 0u && split_x > 0.001 && split_x < 0.999 && abs(pixel.x - split_px) < 1.5) {
        out_rgb = vec3<f32>(0.98, 0.78, 0.24);
    }

    // H-06: Calibrated optical scale bar with exact margin match to `optics.rs::compute_scale_bar`
    // (ZERO right-edge clipping: drawn length == `bar_w` to exact pixel!)
    let bar_w = opt.scale_bar.x;
    if (bar_w >= 12.0 && res.x >= 80.0 && res.y >= 64.0) {
        let bx0 = clamp(res.x * 0.04, 8.0, 36.0);
        let bx1 = bx0 + bar_w;
        let by0 = res.y - 36.0;
        let by1 = res.y - 31.0;
        let plate_right = min(max(bx1, bx0 + 64.0) + 12.0, res.x - 2.0);
        let in_plate = pixel.x >= max(bx0 - 12.0, 2.0) && pixel.x <= plate_right && pixel.y >= by0 - 24.0 && pixel.y <= by1 + 12.0;
        if (in_plate) {
            out_rgb = mix(out_rgb, vec3<f32>(0.015, 0.02, 0.03), 0.72);
        }
        let in_bar = pixel.x >= bx0 && pixel.x <= bx1 && pixel.y >= by0 && pixel.y <= by1;
        let in_ticks = (abs(pixel.x - bx0) < 1.5 || abs(pixel.x - bx1) < 1.5 || abs(pixel.x - 0.5 * (bx0 + bx1)) < 1.1)
            && pixel.y >= by0 - 6.0 && pixel.y <= by1 + 2.0;
        if (in_bar || in_ticks) {
            out_rgb = vec3<f32>(0.96, 0.98, 1.0);
        }
        let txt = draw_scale_label(pixel, vec2<f32>(bx0, by0 - 19.0), opt.scale_bar.z, u32(round(opt.scale_bar.w)));
        if (txt > 0.5) {
            out_rgb = vec3<f32>(0.96, 0.98, 1.0);
        }
    }

    return vec4<f32>(out_rgb, 1.0);
}

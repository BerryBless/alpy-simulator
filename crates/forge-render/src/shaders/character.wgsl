// Unified Physics Forge Studio Character Shader (WGSL)
// Modes:
//   0 = Standard PBR (Cook-Torrance GGX + URP MaskMap R=Metal/G=AO/A=Smooth + ACES Filmic + Cornea Catchlight)
//   1 = Endfield Cel-NPR (+ Inverted-Hull Outline pass)
//   2 = Silver Palace Hybrid PBR-NPR (Porcelain SSS / Dual-Shifted Kajiya-Kay Hair / Gem Iris / GGX)
//   3 = Calibrated Linear-Space FEM Soft-Tissue Heatmap (exact 6-stop 0/4/8/14/20/28+ mm stops)
//   4 = Solid Studio Clay (Sculptor Matcap + Rim)
//   5 = Density-Adaptive Barycentric Wireframe

struct SceneUniforms {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    key_dir: vec4<f32>,
    key_color: vec4<f32>,
    fill_dir: vec4<f32>,
    fill_color: vec4<f32>,
    rim_dir: vec4<f32>,
    rim_color: vec4<f32>,
    ambient_exposure: vec4<f32>,
    render_flags: vec4<u32>, // x=shading_mode, y=wire_overlay, z=outline_pass, w=soft_node_count
    soft_nodes_pos_rad: array<vec4<f32>, 24>,
    soft_nodes_disp_mm: array<vec4<f32>, 6>,
    skin_dent_pos_rad: vec4<f32>,   // xyz = world pos, w = radius_m
    skin_dent_nrm_depth: vec4<f32>, // xyz = surface normal, w = depth_m
    phase2_params: vec4<f32>,       // x = denier, y = garter_tension, z = textile_kind, w = sim_time_s
    garter_groove: vec4<f32>,       // xyz = thigh garter ring center, w = indent_m (M08)
    garter_axis: vec4<f32>,         // xyz = normalized thigh bone axis, w = unused (M08)
    skin_dent_plane: vec4<f32>,     // xyz = leg axis hint, w = topological target_leg_id (1=left, 2=right, 0=none; H-04)
    nylon_native_params: vec4<f32>, // x = active flag, yzw = actor linear skin RGB for native stocking tear
};

struct MaterialUniforms {
    base_color: vec4<f32>,
    shade_color: vec4<f32>,
    mat_params: vec4<f32>, // x=metallic, y=roughness, z=alpha_cutoff, w=flip_normal_green
    mat_flags: vec4<u32>,  // x=surface_role, y=has_urp_mask, z=is_cornea_catchlight, w=is_occluder
};

@group(0) @binding(0) var<uniform> scene: SceneUniforms;
@group(0) @binding(1) var nylon_dmg_tex: texture_2d<f32>;
@group(0) @binding(2) var nylon_dmg_samp: sampler;
@group(1) @binding(0) var<uniform> mat: MaterialUniforms;
@group(1) @binding(1) var albedo_tex: texture_2d<f32>;
@group(1) @binding(2) var normal_tex: texture_2d<f32>;
@group(1) @binding(3) var mask_tex: texture_2d<f32>;
@group(1) @binding(4) var linear_samp: sampler;

struct VertexIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) bary: vec3<f32>,
    @location(5) color: vec4<f32>,
    @location(6) leg_id: f32,
    @location(7) leg_uv: vec2<f32>,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_n: vec3<f32>,
    @location(2) world_t: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) bary: vec3<f32>,
    @location(5) color: vec4<f32>,
    @location(6) leg_id: f32,
    @location(7) leg_uv: vec2<f32>,
};

@vertex
fn vs_main(v: VertexIn) -> VertexOut {
    var out: VertexOut;
    var wp = v.pos;
    var n = normalize(v.normal);

    // Phase 2 (H-04): Volume-preserving Mexican-hat skin indentation (`Contact.cginc` exact formula!)
    // Strictly isolated by per-vertex bone-weight topological ownership:
    // - `target_leg_id == 1.0 or 2.0`: single-leg isolation (`abs(v.leg_id - target_leg_id) < 0.25`)
    //   so large-radius (`80 mm`, `18 mm`) dents NEVER deform the opposite thigh under ANY leg pose!
    // - `target_leg_id == 3.0`: non-leg torso/belly/arm/cheek body surface (`v.leg_id < 0.5`)!
    // Supports Skin (1), built-in Stockings (12), tight Fabric/Tights (0), Silk (5), and Face (11).
    let dent_role_ok = mat.mat_flags.x == 1u
        || mat.mat_flags.x == 12u
        || mat.mat_flags.x == 0u
        || mat.mat_flags.x == 5u
        || mat.mat_flags.x == 11u;
    let dent_region_ok = (scene.skin_dent_plane.w > 0.5
        && scene.skin_dent_plane.w < 2.5
        && abs(v.leg_id - scene.skin_dent_plane.w) < 0.25)
        || (scene.skin_dent_plane.w > 2.5 && v.leg_id < 0.5);
    if (dent_role_ok
        && scene.skin_dent_nrm_depth.w > 0.00005
        && scene.skin_dent_pos_rad.w > 0.001
        && dent_region_ok) {
        let dvec = wp - scene.skin_dent_pos_rad.xyz;
        let rad = max(scene.skin_dent_pos_rad.w, 0.006);
        let s = dot(dvec, dvec) / (rad * rad);
        if (s < 6.0) {
            let dent_n = normalize(scene.skin_dent_nrm_depth.xyz);
            let depth = scene.skin_dent_nrm_depth.w;
            let ex = exp(-s);
            let h = depth * (s - 1.0) * ex;
            wp = wp + dent_n * h;
            // Analytic Mexican-hat radial slope normal perturbation
            let tang_vec = dvec - dent_n * dot(dvec, dent_n);
            let dh_dr = depth * (2.0 - s) * ex * (2.0 / (rad * rad));
            n = normalize(n - tang_vec * clamp(dh_dr, -18.0, 18.0));
        }
    }

    // Phase 2 (M08): Circumferential thigh garter groove aligned to the actual tilted thigh bone axis!
    // Compresses thigh skin inward under the strap AND bulges soft flesh above/below with analytic normal tilt!
    if (mat.mat_flags.x == 1u && scene.garter_groove.w > 0.00005) {
        let gvec = wp - scene.garter_groove.xyz;
        let gaxis = normalize(scene.garter_axis.xyz);
        let g_along = dot(gvec, gaxis);
        let g_rad_vec = gvec - gaxis * g_along;
        let gr = length(g_rad_vec);
        if (abs(g_along) < 0.055 && gr < 0.14 && gr > 0.02) {
            let w_g = 0.017;
            let s_g = (g_along * g_along) / (w_g * w_g);
            let ex_g = exp(-s_g);
            let h_g = scene.garter_groove.w * (s_g - 1.0) * ex_g;
            let rad_dir = g_rad_vec / gr;
            wp = wp + rad_dir * h_g;
            let dh_dz = scene.garter_groove.w * (2.0 - s_g) * ex_g * (2.0 * g_along / (w_g * w_g));
            n = normalize(n - gaxis * clamp(dh_dz, -1.6, 1.6));
        }
    }

    if (scene.render_flags.z == 1u) {
        let dist = distance(scene.cam_pos.xyz, wp);
        let width = min(0.0011, dist * 0.00042);
        wp = wp + n * width;
    }
    out.clip_pos = scene.view_proj * vec4<f32>(wp, 1.0);
    out.world_pos = wp;
    out.world_n = n;
    out.world_t = v.tangent;
    out.uv = v.uv;
    out.bary = v.bary;
    out.color = v.color;
    out.leg_id = v.leg_id;
    out.leg_uv = v.leg_uv;
    return out;
}

fn srgb_to_linear_c(c: f32) -> f32 {
    if (c <= 0.04045) {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

fn srgb_to_linear(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(srgb_to_linear_c(rgb.x), srgb_to_linear_c(rgb.y), srgb_to_linear_c(rgb.z));
}

fn linear_to_srgb_c(c: f32) -> f32 {
    let x = max(c, 0.0);
    if (x <= 0.0031308) {
        return x * 12.92;
    }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

fn linear_to_srgb(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(linear_to_srgb_c(rgb.x), linear_to_srgb_c(rgb.y), linear_to_srgb_c(rgb.z));
}

// Analytic bandlimited ultra-fine 30D Stockinette micro-knit shader
// matching UE5 Silver Palace `MI_AlfDefault_C_Body01_B02` (`T_Common_Detail_Stocks02_N` FFT: ~912 wales x ~888 courses/UV,
// Silk Color #BBBFD2, AnisotropyHighLight01 #FFE0D6, AnisotropyHighLight02 #D5F0FF).
fn shade_silk_stocking(
    base_c: vec3<f32>,
    n_in: vec3<f32>,
    t_ortho: vec3<f32>,
    b_vec: vec3<f32>,
    v: vec3<f32>,
    l_dir: vec3<f32>,
    uv: vec2<f32>,
    ao: f32,
) -> vec3<f32> {
    // 1. Exact UE5 gossamer 30D micro-denier knit frequency (~1240 wales x ~1120 courses/UV)
    // Bandlimited with fwidth so full/mid shots are silky-smooth (zero moire or ribbed stripes)
    // while close-up macro zoom reveals delicate translucent vertical nylon filaments & V-stitch loops!
    let u_w = uv.x * 1240.0;
    let v_c = uv.y * 1120.0;
    let fw = max(fwidth(u_w), fwidth(v_c));
    let aa_fine = clamp(1.0 - smoothstep(0.20, 0.68, fw), 0.0, 1.0);

    let tau = 6.2831853;
    let fx = fract(u_w);
    let x_sym = abs(fx - 0.5) * 2.0; // 0 at center of each stitch, 1 at column seam
    let wale_phase = u_w * tau;
    let course_phase = (v_c - x_sym * 0.34) * tau;

    // Gossamer vertical nylon wale + delicate nested V-stitch loop (no chunky waffle or stripes!)
    let wale_rib = cos(wale_phase);
    let stitch_v = cos(course_phase);
    let knit_signed = (0.58 * wale_rib + 0.42 * stitch_v) * aa_fine;
    let knit_crown = clamp(knit_signed * 0.5 + 0.5, 0.0, 1.0);
    let micro_pore = clamp(-knit_signed, 0.0, 1.0) * aa_fine;

    // Subtle analytic tangent-space micro-normal derivatives of fine translucent nylon filaments
    let dn_u = (-sin(wale_phase) * 0.24 + sin(course_phase) * select(-1.0, 1.0, fx >= 0.5) * 0.11) * aa_fine;
    let dn_v = (-sin(course_phase) * 0.20) * aa_fine;

    let n_knit = normalize(n_in + (t_ortho * dn_u + b_vec * dn_v) * 0.28);
    let nl_macro = dot(n_in, l_dir);
    let nl = dot(n_knit, l_dir);
    let nl_sat = max(nl, 0.0);
    let nv_macro = clamp(dot(n_in, v), 0.001, 1.0);
    let nv = clamp(dot(n_knit, v), 0.001, 1.0);
    let h = normalize(l_dir + v);
    let nh = clamp(dot(n_knit, h), 0.0, 1.0);

    // 2. Physically-based Beer-Lambert sheer silk-nylon optical transmission (works for BOTH white & black stockings!):
    // - Light/White sheer nylon (Alf, Gratia, Cynthia, Susan): center shows warm skin through thin weave,
    //   grazing edge thickens into luminous pearlescent #BBBFD2 silk.
    // - Dark/Black sheer nylon (Bentham, Cordelia, Faessy, Munin, Ashley_World): center shows warm translucent
    //   skin glow through thin dark mesh, grazing edge thickens into deep velvety jet-black nylon (NEVER bleached white!).
    let base_luma = dot(base_c, vec3<f32>(0.2126, 0.7152, 0.0722));
    let is_dark_nylon = 1.0 - smoothstep(0.16, 0.44, base_luma);
    let cyl_lit = smoothstep(-0.28, 0.58, nl_macro * 0.78 + nl * 0.22);

    let skin_shadow = base_c * mix(vec3<f32>(0.68, 0.59, 0.65), vec3<f32>(0.42, 0.36, 0.44), is_dark_nylon);
    let skin_lit = base_c * mix(vec3<f32>(0.97, 0.94, 0.95), vec3<f32>(1.10, 0.96, 0.94), is_dark_nylon);
    let skin_core = mix(skin_shadow, skin_lit, cyl_lit);

    let fres = pow(1.0 - nv_macro, mix(1.85, 2.55, cyl_lit));
    let thread_cover = clamp(0.10 + fres * 0.78 + (knit_crown - 0.5) * 0.08 * aa_fine - micro_pore * 0.05, 0.04, 0.90);

    let light_silk_col = vec3<f32>(0.78, 0.80, 0.89); // pearlescent #BBBFD2 white sheer silk
    let dark_silk_col = max(base_c * vec3<f32>(0.16, 0.15, 0.20), vec3<f32>(0.012, 0.012, 0.018)); // deep jet-black stacked nylon
    let silk_col = mix(light_silk_col, dark_silk_col, is_dark_nylon);
    let silk_lit = silk_col * mix(vec3<f32>(0.62, 0.61, 0.69), vec3<f32>(1.02, 1.01, 1.05), cyl_lit);
    let micro_ao = 1.0 - micro_pore * mix(0.065, 0.12, is_dark_nylon);
    let sheer_base = mix(skin_core, silk_lit, thread_cover) * micro_ao * (0.82 + 0.18 * ao);

    // 3. Dual-lobe anisotropic nylon filament sheen running cleanly down the cylindrical leg axis
    // (UE5 AnisotropyHighLight01 #FFE0D6 warm silk + AnisotropyHighLight02 #D5F0FF crisp pearl glint)
    var leg_axis = b_vec - n_knit * dot(b_vec, n_knit);
    if (dot(leg_axis, leg_axis) < 0.05) {
        leg_axis = vec3<f32>(0.0, 1.0, 0.0) - n_knit * n_knit.y;
    }
    leg_axis = normalize(leg_axis + vec3<f32>(0.0001));
    let th1 = dot(normalize(leg_axis - n_knit * 0.10), h);
    let lobe1 = pow(sqrt(max(1.0 - th1 * th1, 0.0001)), 12.0) * pow(nh, 1.6) * (0.28 + 0.72 * nl_sat);
    let th2 = dot(normalize(leg_axis - n_knit * 0.20), h);
    let lobe2 = pow(sqrt(max(1.0 - th2 * th2, 0.0001)), 40.0) * pow(nh, 3.2) * (0.20 + 0.80 * nl_sat);

    let hi1_col = mix(vec3<f32>(1.0, 0.740, 0.669), vec3<f32>(0.42, 0.34, 0.36), is_dark_nylon);
    let hi2_col = mix(vec3<f32>(0.662, 0.864, 1.0), vec3<f32>(0.44, 0.50, 0.64), is_dark_nylon);
    let fiber_sparkle = mix(1.0, 0.80 + 0.45 * knit_crown, aa_fine);
    let aniso_spec = (hi1_col * lobe1 * 0.17 + hi2_col * lobe2 * 0.25) * fiber_sparkle;
    let rim_col = mix(light_silk_col, vec3<f32>(0.18, 0.19, 0.25), is_dark_nylon);
    let rim_fuzz = rim_col * pow(1.0 - nv, 3.4) * (0.14 + 0.07 * knit_crown * aa_fine) * (0.45 + 0.55 * cyl_lit);

    return sheer_base + aniso_spec + rim_fuzz;
}

fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Exact Arknights: Endfield HGRP UberPost + LutBuilder2D GameTonemap (ported from tm_nodes.py).
// Preserves saturated crimson hair, deep matte-satin black cloth, and clean warm anime skin without pastel blowout!
fn endfield_hgrp_tonemap(rgb: vec3<f32>, exposure: f32) -> vec3<f32> {
    let v = min(max(rgb * exposure, vec3<f32>(0.0)), vec3<f32>(58.73));
    // M_IN = M_AP0_AP1 * M_709_AP0 * M_LMS2LIN * M_LIN2LMS
    let a = max(vec3<f32>(
        dot(v, vec3<f32>(0.6130974, 0.3395231, 0.0473795)),
        dot(v, vec3<f32>(0.0701937, 0.9163539, 0.0134524)),
        dot(v, vec3<f32>(0.0206156, 0.1095698, 0.8698146)),
    ), vec3<f32>(0.0));
    let num = a * (2.785085 * a + 0.107772);
    let den = a * (2.936045 * a + 0.887122) + 0.806889;
    let y = clamp(num / max(den, vec3<f32>(1e-5)), vec3<f32>(0.0), vec3<f32>(1.0));
    let lum_ap1 = vec3<f32>(0.272228986, 0.674081981, 0.0536894985);
    let ly = dot(y, lum_ap1);
    let d = 0.93 * y + 0.07 * vec3<f32>(ly);
    // M_AP1_709
    let o = vec3<f32>(
        dot(d, vec3<f32>(1.70505154, -0.621790707, -0.0832586810)),
        dot(d, vec3<f32>(-0.130257145, 1.14080286, -0.0105481902)),
        dot(d, vec3<f32>(-0.0240032692, -0.128968775, 1.15297163)),
    );
    let w = clamp((dot(a, lum_ap1) - 0.5) * 0.6666667, 0.0, 1.0);
    let mx = max(max(o.x, o.y), max(o.z, 1e-5));
    let nrm = clamp(o / mx, vec3<f32>(0.0), vec3<f32>(1.0));
    return clamp(o + (nrm - o) * w, vec3<f32>(0.0), vec3<f32>(1.0));
}

// Clean Khronos PBR-Neutral soft-shoulder tonemap for Silver Palace pastel/velvet UE5 look:
// preserves exact pastel hair/skin & muted slate-blue fabrics without hue shift or chalky clipping.
fn silver_neutral_tonemap(color_in: vec3<f32>, exposure: f32) -> vec3<f32> {
    var color = max(color_in * exposure, vec3<f32>(0.0));
    let start_compression = 0.78;
    let desat = 0.12;
    let x = min(color.x, min(color.y, color.z));
    let offset = select(0.04, x - 6.25 * x * x, x < 0.08);
    color = max(color - vec3<f32>(offset), vec3<f32>(0.0));
    let peak = max(color.x, max(color.y, color.z));
    if (peak < start_compression) {
        return clamp(color, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    let d = 1.0 - start_compression;
    let new_peak = 1.0 - d * d / (peak + d - start_compression);
    color = color * (new_peak / peak);
    let g = 1.0 - 1.0 / (desat * (peak - new_peak) + 1.0);
    return clamp(mix(color, vec3<f32>(new_peak), g), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn studio_ggx(f0: vec3<f32>, rough: f32, nl: f32, nv: f32, nh: f32, vh: f32) -> vec3<f32> {
    let r2 = rough * rough;
    let a2 = r2 * r2;
    let d = nh * nh * (a2 - 1.0) + 1.0;
    let k = (rough + 1.0) * (rough + 1.0) * 0.125;
    let vis = 0.25 / max(0.001, mix(nv, 1.0, k) * mix(nl, 1.0, k));
    let fresnel = mix(f0, vec3<f32>(1.0), pow(1.0 - vh, 5.0));
    return fresnel * a2 * vis * nl / max(0.00001, d * d);
}

fn get_soft_disp_mm(idx: u32) -> f32 {
    let vec_i = idx / 4u;
    let lane = idx % 4u;
    let v = scene.soft_nodes_disp_mm[vec_i];
    if (lane == 0u) { return v.x; }
    if (lane == 1u) { return v.y; }
    if (lane == 2u) { return v.z; }
    return v.w;
}

// Exact proportional 0–32 mm sRGB scientific colormap (even 8 mm steps + crisp >32 mm overflow magenta)
// matching UI colorbar legend AND burned PNG colorbar pixel-for-pixel (applied post-tonemap!).
fn fem_colormap_srgb(mm: f32) -> vec3<f32> {
    let c0 = vec3<f32>(0.10, 0.24, 0.58); // 0 mm   -> (26, 61, 148)
    let c1 = vec3<f32>(0.07, 0.64, 0.78); // 8 mm   -> (18, 163, 199)
    let c2 = vec3<f32>(0.24, 0.80, 0.38); // 16 mm  -> (61, 204, 97)
    let c3 = vec3<f32>(0.96, 0.84, 0.16); // 24 mm  -> (245, 214, 41)
    let c4 = vec3<f32>(0.94, 0.22, 0.14); // 32 mm  -> (240, 56, 36)
    let c_over = vec3<f32>(0.95, 0.16, 0.78); // >32 mm -> (242, 41, 199) exact overflow step

    if (mm > 32.0) {
        return c_over;
    }
    let t = clamp(mm / 32.0, 0.0, 1.0) * 4.0;
    if (t <= 1.0) { return mix(c0, c1, t); }
    if (t <= 2.0) { return mix(c1, c2, t - 1.0); }
    if (t <= 3.0) { return mix(c2, c3, t - 2.0); }
    return mix(c3, c4, t - 3.0);
}

fn evaluate_fem_field_mm(wp: vec3<f32>) -> vec2<f32> {
    let n_count = min(scene.render_flags.w, 24u);
    var max_mm = 0.0;
    var max_influence = 0.0;
    for (var i = 0u; i < n_count; i = i + 1u) {
        let nr = scene.soft_nodes_pos_rad[i];
        let rad = max(nr.w, 0.04);
        let d = distance(wp, nr.xyz);
        if (d < rad * 2.2) {
            let u = d / rad;
            let w = exp(-1.65 * u * u);
            let disp = get_soft_disp_mm(i) * w;
            max_mm = max(max_mm, disp);
            max_influence = max(max_influence, w);
        }
    }
    return vec2<f32>(max_mm, max_influence);
}

fn wireframe_edge_factor(bary: vec3<f32>) -> f32 {
    let g = sqrt(dpdx(bary) * dpdx(bary) + dpdy(bary) * dpdy(bary));
    let dist_px = bary / max(g, vec3<f32>(1e-6));
    let w = 0.92;
    let line = 1.0 - smoothstep(w - 0.35, w + 0.35, min(dist_px.x, min(dist_px.y, dist_px.z)));
    // Density-aware screen-space fade: hides sub-pixel hair/face clumping (<1.35px) while keeping body topology crisp!
    let tri_height_px = 1.0 / max(max(g.x, g.y), max(g.z, 1e-6));
    let density_fade = smoothstep(1.35, 3.8, tri_height_px);
    return line * density_fade;
}

@fragment
fn fs_main(in: VertexOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    if (mat.mat_flags.w == 1u) {
        discard;
    }

    let albedo_sample = textureSample(albedo_tex, linear_samp, in.uv);

    // Inverted-hull Endfield outline pass (subtle dark-albedo contour; skip face/iris/cornea/detail!)
    if (scene.render_flags.z == 1u) {
        if (mat.mat_params.z > 0.0 || mat.mat_flags.z == 1u || mat.mat_flags.x == 3u || mat.mat_flags.x == 6u || mat.mat_flags.x == 11u) {
            discard;
        }
        let base_lin = albedo_sample.rgb * mat.base_color.rgb;
        let out_col = linear_to_srgb(0.18 * base_lin + vec3<f32>(0.014, 0.011, 0.015));
        return vec4<f32>(out_col, 1.0);
    }

    // Cornea catchlight overlay (T_Eye_REF.png): render bright specular catchlights transparently, NEVER black eyes!
    if (mat.mat_flags.z == 1u) {
        let mode = scene.render_flags.x;
        if (mode >= 3u) {
            discard;
        }
        let luma = dot(albedo_sample.rgb, vec3<f32>(0.299, 0.587, 0.114));
        if (luma < 0.04) {
            discard;
        }
        let glow = clamp(albedo_sample.rgb * 1.45, vec3<f32>(0.0), vec3<f32>(1.0));
        return vec4<f32>(glow, clamp(luma * 1.35, 0.0, 0.92));
    }

    var out_alpha = 1.0;
    // L9-03: Clamp vertex COLOR_0 to [0, 1] per Khronos glTF 2.0 before multiplying into alpha & baseColor!
    let vcol = clamp(in.color, vec4<f32>(0.0), vec4<f32>(1.0));
    let eff_alpha = albedo_sample.a * mat.base_color.a * vcol.a;
    if (mat.mat_flags.z == 2u) {
        // M-09 + M8-04: True glTF/VRM1 AlphaMode::Blend translucency (`baseColorFactor.a * albedo.a * COLOR_0.a`)!
        out_alpha = clamp(eff_alpha, 0.0, 1.0);
        if (out_alpha < 0.004) {
            discard;
        }
    } else if (mat.mat_params.z > 0.0) {
        // M5-05 + M7-06 + M8-04: Exact Khronos glTF 2.0 Section 5.19.10 MASK rule including `COLOR_0.a`:
        // discard whenever `alpha < alphaCutoff`, otherwise render fully opaque (`out_alpha = 1.0`)!
        let cut = mat.mat_params.z;
        if (eff_alpha < cut) {
            discard;
        }
        out_alpha = 1.0;
    }

    var n = normalize(in.world_n);
    if (!front_facing) {
        n = -n;
    }

    // Perturb normal via tangent-space normal map (supports BOTH RGB XYZ and BC5 2-channel RG where B=0!)
    let t_raw = in.world_t.xyz;
    let t_ortho = normalize(t_raw - n * dot(t_raw, n));
    let b_vec = cross(n, t_ortho) * in.world_t.w;
    let nmap_s = textureSample(normal_tex, linear_samp, in.uv);
    let nx_raw = nmap_s.x * 2.0 - 1.0;
    var ny_raw = nmap_s.y * 2.0 - 1.0;
    if (mat.mat_params.w > 0.5) {
        ny_raw = -ny_raw;
    }
    let is_bc5_rg = nmap_s.z < 0.12;
    let nz_recon = sqrt(max(1.0 - nx_raw * nx_raw - ny_raw * ny_raw, 0.001));
    let nz_raw = select(max(nmap_s.z * 2.0 - 1.0, 0.05), nz_recon, is_bc5_rg);
    if (length(vec2<f32>(nx_raw, ny_raw)) > 0.004) {
        let n_strength = select(1.0, 0.35, mat.mat_flags.x == 11u);
        n = normalize(t_ortho * (nx_raw * n_strength) + b_vec * (ny_raw * n_strength) + n * nz_raw);
    }

    let v = normalize(scene.cam_pos.xyz - in.world_pos);
    let l = normalize(scene.key_dir.xyz);
    let h = normalize(l + v);
    let nl = dot(n, l);
    let nl_sat = max(nl, 0.0);
    let nv = clamp(dot(n, v), 0.001, 1.0);
    let nh = clamp(dot(n, h), 0.0, 1.0);
    let vh = clamp(dot(v, h), 0.0, 1.0);
    let fill_nl = max(dot(n, normalize(scene.fill_dir.xyz)), 0.0);
    let rim_nl = max(dot(n, normalize(scene.rim_dir.xyz)), 0.0);
    let edge = pow(1.0 - nv, 3.0);

    var metal = clamp(mat.mat_params.x, 0.0, 1.0);
    var rough = clamp(mat.mat_params.y, 0.14, 0.96);
    var ao = 1.0;
    if (mat.mat_flags.y == 1u) {
        // Unity URP MaskMap: R=Metal, G=AO, A=Smoothness
        let m = textureSample(mask_tex, linear_samp, in.uv);
        metal = clamp(m.r, 0.0, 1.0);
        ao = clamp(m.g, 0.25, 1.0);
        rough = clamp(1.0 - m.a, 0.16, 0.95);
    } else if (mat.mat_flags.y == 2u) {
        // Standard glTF 2.0 ORM / MetallicRoughness: R=AO, G=Roughness, B=Metallic
        let m = textureSample(mask_tex, linear_samp, in.uv);
        ao = clamp(m.r, 0.25, 1.0);
        rough = clamp(m.g * mat.mat_params.y, 0.12, 0.96);
        metal = clamp(m.b * mat.mat_params.x, 0.0, 1.0);
    }

    var base_c = albedo_sample.rgb * mat.base_color.rgb * vcol.rgb;
    var role = mat.mat_flags.x;
    let mode = scene.render_flags.x;
    let exposure = scene.ambient_exposure.w;
    let amb = scene.ambient_exposure.xyz;

    // Direct Native Stocking Tear / Ladder Run on Clothed Characters (Faessy, Xaihi, Alf, Catalog):
    // When snags exist without the synthetic outer nylon sleeve, tear the character's OWN stockings/tights
    // in-shader, revealing their sampled warm skin tone inside the open teardrop hole + vertical sheer ladder!
    if (scene.nylon_native_params.x > 0.5
        && mode < 3u
        && in.leg_id > 0.5
        && in.leg_uv.y >= 0.0
        && in.leg_uv.y <= 0.96
        && (role == 0u || role == 12u || role == 5u))
    {
        let half_texel = 0.5 / 256.0;
        let cu = select(
            clamp(in.leg_uv.x, half_texel, 0.5 - half_texel),
            clamp(in.leg_uv.x, 0.5 + half_texel, 1.0 - half_texel),
            in.leg_id >= 1.5,
        );
        let ndmg = textureSampleLevel(
            nylon_dmg_tex,
            nylon_dmg_samp,
            vec2<f32>(cu, clamp(in.leg_uv.y, 0.0, 1.0)),
            0.0,
        );
        let ap = ndmg.r;
        let run = ndmg.g;
        let rung = ndmg.b;
        let rim = ndmg.a;
        if (ap + run + rim > 0.01) {
            let native_skin = scene.nylon_native_params.yzw;
            let orig_stocking = base_c;
            let hole = smoothstep(0.28, 0.56, ap);
            let run_sheer = clamp(run * 0.74 * (1.0 - rung * 0.62), 0.0, 0.84);
            let rim_ring = clamp(
                rim * 0.68 + smoothstep(0.14, 0.36, ap) * (1.0 - smoothstep(0.46, 0.68, ap)) * 0.60,
                0.0,
                0.88,
            );
            // Vertical sheer ladder reveals faint skin through pulled knit, with crisp horizontal rungs
            base_c = mix(orig_stocking, native_skin, run_sheer);
            base_c = mix(base_c, orig_stocking * 0.72, rung * 0.55 * (1.0 - hole));
            // Rolled/bunched frayed tear perimeter
            base_c = base_c * (1.0 - rim_ring * 0.36);
            ao = ao * (1.0 - rim_ring * 0.24);
            // Open teardrop aperture exposes real warm skin with soft skin roughness & SSS
            base_c = mix(base_c, native_skin, hole);
            let skin_blend = max(hole, run_sheer * 0.65);
            metal = mix(metal, 0.0, skin_blend);
            rough = mix(rough, 0.52, skin_blend);
            if (hole > 0.55) {
                role = 1u;
            }
        }
    }

    // Phase 2 (H-04): Concave indentation crease AO + capillary pressure flush (topologically isolated!)
    let frag_dent_role_ok = role == 1u || role == 12u || role == 0u || role == 5u || role == 11u;
    let frag_dent_region_ok = (scene.skin_dent_plane.w > 0.5
        && scene.skin_dent_plane.w < 2.5
        && abs(in.leg_id - scene.skin_dent_plane.w) < 0.25)
        || (scene.skin_dent_plane.w > 2.5 && in.leg_id < 0.5);
    if (frag_dent_role_ok
        && scene.skin_dent_nrm_depth.w > 0.0002
        && scene.skin_dent_pos_rad.w > 0.001
        && frag_dent_region_ok)
    {
        let dd = in.world_pos - scene.skin_dent_pos_rad.xyz;
        let rad = max(scene.skin_dent_pos_rad.w, 0.006);
        let s = dot(dd, dd) / (rad * rad);
        if (s < 3.5) {
            let pit_ao = (1.0 - smoothstep(0.0, 1.15, s)) * clamp(scene.skin_dent_nrm_depth.w * 48.0, 0.0, 0.46);
            ao = ao * (1.0 - pit_ao);
            let flush = smoothstep(0.25, 1.1, s) * (1.0 - smoothstep(1.2, 3.2, s)) * clamp(scene.skin_dent_nrm_depth.w * 75.0, 0.0, 0.42);
            base_c = mix(base_c, base_c * vec3<f32>(1.14, 0.84, 0.82) + vec3<f32>(0.05, 0.01, 0.012), flush);
        }
    }
    // Phase 2: Subtle flesh-compression AO & capillary warmth along the thigh garter crease
    if (role == 1u && scene.garter_groove.w > 0.0002) {
        let gvec = in.world_pos - scene.garter_groove.xyz;
        let gaxis = normalize(scene.garter_axis.xyz);
        let g_along = dot(gvec, gaxis);
        let gr = length(gvec - gaxis * g_along);
        if (abs(g_along) < 0.055 && gr < 0.14 && gr > 0.02) {
            let s_g = (g_along * g_along) / (0.017 * 0.017);
            let groove_ao = exp(-s_g * 1.4) * clamp(scene.garter_groove.w * 65.0, 0.0, 0.42);
            ao = ao * (1.0 - groove_ao);
            let rim_flush = smoothstep(0.5, 1.3, s_g) * (1.0 - smoothstep(1.6, 3.6, s_g)) * clamp(scene.garter_groove.w * 50.0, 0.0, 0.28);
            base_c = mix(base_c, base_c * vec3<f32>(1.10, 0.86, 0.84), rim_flush);
        }
    }

    // Phase 2: Procedural Chantilly Floral Lace (role == 8) alpha & sheen modulation
    if (role == 8u && mode < 3u) {
        let lu = in.uv.x * 14.0;
        let lv = in.uv.y * 22.0;
        let cell = fract(vec2<f32>(lu, lv)) - vec2<f32>(0.5);
        let ring = abs(length(cell) - 0.30);
        let floral = smoothstep(0.11, 0.03, ring);
        let vine = smoothstep(0.16, 0.04, abs(sin(lu * 3.14159) * cos(lv * 3.14159)));
        let mesh_tulle = 0.26 + 0.14 * (sin(in.uv.x * 260.0) * sin(in.uv.y * 260.0) * 0.5 + 0.5);
        let scallop = smoothstep(0.92, 0.99, in.uv.y + 0.03 * sin(in.uv.x * 38.0));
        if (scallop > 0.65) {
            discard;
        }
        let lace_solid = max(floral, vine * 0.85);
        out_alpha = clamp(mix(mesh_tulle, 0.94, lace_solid), 0.18, 0.96);
        base_c = mix(base_c * 0.82, base_c * 1.25 + vec3<f32>(0.06, 0.05, 0.08), lace_solid);
    }

    // Phase 2: Beer-Lambert Optical Nylon Stocking + Live Snag/Run/Rung Damage Mask (role == 10, `Nylon.shader` port!)
    if (role == 10u && mode < 3u) {
        // M05: Half-texel clamp inside each leg's half-domain ([0,0.5) left, [0.5,1] right)
        // so bilinear GPU filtering NEVER bleeds damage across the u=0.5 leg boundary!
        let half_texel = 0.5 / 256.0;
        let clamped_u = select(
            clamp(in.uv.x, half_texel, 0.5 - half_texel),
            clamp(in.uv.x, 0.5 + half_texel, 1.0 - half_texel),
            in.uv.x >= 0.5,
        );
        let dmg = textureSample(mask_tex, linear_samp, vec2<f32>(clamped_u, in.uv.y));
        let aperture = dmg.r;
        let run = dmg.g;
        let rung = dmg.b;
        let rim = dmg.a;
        if (aperture > 0.52) {
            discard;
        }
        let denier = clamp(scene.phase2_params.x, 8.0, 120.0);
        let denier_k = clamp(denier / 42.0, 0.22, 2.8);
        // Grazing Beer-Lambert optical path length (`tau = k / nv`)
        let tau = (0.36 * denier_k) / max(nv, 0.22);
        var coverage = 1.0 - exp(-tau);
        // Micro-knit course/wale weave shimmer
        let weave = 0.5 + 0.5 * sin(in.uv.x * 280.0) * sin(in.uv.y * 240.0);
        // Ladder run opens sheer channel with horizontal cross-rungs & rolled rim
        coverage = coverage * (1.0 - 0.78 * run) + rung * 0.52 + rim * 0.38;
        // Top cuff reinforcement band (v < 0.07)
        let cuff = 1.0 - smoothstep(0.04, 0.08, in.uv.y);
        coverage = mix(coverage, 0.92, cuff);
        out_alpha = clamp(coverage, 0.08, 0.96);

        // Topologically leg-isolated concave pit AO & stretched-rim sheen on the indented nylon stocking
        var nylon_ao = 1.0;
        var dent_rim_boost = 0.0;
        if (scene.skin_dent_nrm_depth.w > 0.0002
            && scene.skin_dent_pos_rad.w > 0.001
            && scene.skin_dent_plane.w > 0.5
            && abs(in.leg_id - scene.skin_dent_plane.w) < 0.25)
        {
            let dd = in.world_pos - scene.skin_dent_pos_rad.xyz;
            let rad = max(scene.skin_dent_pos_rad.w, 0.006);
            let s = dot(dd, dd) / (rad * rad);
            if (s < 3.5) {
                let pit = (1.0 - smoothstep(0.0, 1.05, s)) * clamp(scene.skin_dent_nrm_depth.w * 45.0, 0.0, 0.44);
                nylon_ao = 1.0 - pit;
                dent_rim_boost = smoothstep(0.45, 1.1, s) * (1.0 - smoothstep(1.2, 2.8, s))
                    * clamp(scene.skin_dent_nrm_depth.w * 42.0, 0.0, 0.26);
            }
        }
        let sheer_tint = mix(vec3<f32>(0.18, 0.13, 0.12), vec3<f32>(0.04, 0.038, 0.055), coverage);
        let knit_sheen = pow(1.0 - nv, 2.4) * (0.14 + 0.08 * weave) + rim * 0.18 + rung * 0.14 + dent_rim_boost;
        let nylon_lit = sheer_tint * (0.28 + 0.72 * nl_sat * nylon_ao + 0.28 * fill_nl * nylon_ao)
            + vec3<f32>(0.42, 0.36, 0.38) * knit_sheen
            + vec3<f32>(0.32, 0.28, 0.32) * pow(nh, 36.0) * (0.18 + dent_rim_boost * 0.65);
        return vec4<f32>(linear_to_srgb(aces_filmic(nylon_lit * exposure)), out_alpha);
    }

    // Mode 3: Exact Unshaded Calibrated Displacement Heatmap (1:1 sRGB match with HUD & PNG colorbar!)
    if (mode == 3u) {
        let fem = evaluate_fem_field_mm(in.world_pos);
        let disp_mm = fem.x;
        let hm_srgb = fem_colormap_srgb(disp_mm);
        return vec4<f32>(hm_srgb, out_alpha);
    }

    // Mode 4: Solid Studio Clay
    if (mode == 4u) {
        let clay_albedo = vec3<f32>(0.76, 0.72, 0.68);
        let wrap = clamp((nl + 0.32) / 1.32, 0.0, 1.0);
        let spec = pow(nh, 28.0) * 0.14;
        let col = clay_albedo * (0.20 + 0.76 * wrap * ao + 0.16 * fill_nl) + vec3<f32>(spec) + vec3<f32>(0.10, 0.12, 0.16) * edge;
        return vec4<f32>(linear_to_srgb(aces_filmic(col * exposure)), out_alpha);
    }

    // Mode 5: Pro Blender-Style Dark Charcoal Achromatic Wireframe over Neutral Studio Clay
    if (mode == 5u) {
        let clay = vec3<f32>(0.54, 0.56, 0.59) * (0.28 + 0.72 * (0.5 * nl + 0.5));
        let wf = wireframe_edge_factor(in.bary);
        let line_col = vec3<f32>(0.07, 0.08, 0.09);
        let final_srgb = mix(linear_to_srgb(aces_filmic(clay * exposure)), line_col, wf * 0.64);
        return vec4<f32>(final_srgb, out_alpha);
    }

    var rgb = vec3<f32>(0.0);

    if (mode == 1u) {
        // Arknights: Endfield HGRP_CharacterNPR (authentic in-game PBR-Toon hybrid + HGRP GameTonemap!)
        let ef_l = normalize(vec3<f32>(0.22, 0.52, 0.82));
        let ef_h = normalize(ef_l + v);
        let ef_nl = dot(n, ef_l);
        let ef_nl_sat = max(ef_nl, 0.0);
        let ef_nh = clamp(dot(n, ef_h), 0.0, 1.0);
        let ef_vh = clamp(dot(v, ef_h), 0.0, 1.0);
        let half_lambert = clamp(0.5 * ef_nl + 0.5, 0.0, 1.0);

        if (role == 11u) {
            // Endfield Anime Face: clean flat-lit porcelain skin, subtle warm peach shadow ONLY on deep side
            let face_ramp = smoothstep(0.24, 0.54, half_lambert);
            let face_shadow = base_c * vec3<f32>(0.83, 0.67, 0.66);
            rgb = mix(face_shadow, base_c * 0.98, face_ramp) * (0.94 + 0.08 * ao);
        } else if (role == 1u) {
            // Endfield Body Skin: soft anime wrap, warm rose-terracotta shadow, subtle terminator SSS, ZERO chalky blowout
            let skin_ramp = smoothstep(0.22, 0.56, half_lambert);
            let skin_shadow = base_c * vec3<f32>(0.73, 0.55, 0.56);
            let sss = exp(-8.0 * ef_nl * ef_nl) * 0.065 * vec3<f32>(1.0, 0.36, 0.28) * base_c;
            rgb = mix(skin_shadow, base_c * 0.96, skin_ramp) * (0.90 + 0.12 * ao) + sss;
            rgb = rgb + vec3<f32>(0.04, 0.035, 0.04) * pow(1.0 - nv, 3.2) * ef_nl_sat;
        } else if (role == 2u) {
            // Endfield Hair (HGRP_CharacterNPR_Hair): deep saturated crimson/hair body + crisp dual-ring Kajiya-Kay halo
            let hair_ramp = smoothstep(0.24, 0.54, half_lambert);
            let luma_eh = dot(base_c, vec3<f32>(0.2126, 0.7152, 0.0722));
            let rich_hair = max(vec3<f32>(luma_eh) + (base_c - vec3<f32>(luma_eh)) * 1.14, vec3<f32>(0.0));
            let hair_shadow = rich_hair * vec3<f32>(0.48, 0.30, 0.36);
            var h_tan = normalize(b_vec - n * dot(b_vec, n) + vec3<f32>(0.0, 0.0001, 0.0));
            let c1 = dot(normalize(h_tan - n * 0.08), ef_h);
            let s1 = sqrt(max(1.0 - c1 * c1, 0.0001));
            let ring1 = pow(s1, 44.0) * 0.16;
            let c2 = dot(normalize(h_tan + n * 0.16), ef_h);
            let s2 = sqrt(max(1.0 - c2 * c2, 0.0001));
            let ring2 = pow(s2, 108.0) * 0.22;
            let edge_fade = pow(nv, 0.85);
            let spec_col = mix(rich_hair * 1.35, vec3<f32>(1.0, 0.88, 0.90), 0.22);
            rgb = mix(hair_shadow, rich_hair * 0.86, hair_ramp) * (0.88 + 0.14 * ao)
                + spec_col * (ring1 + ring2) * edge_fade * (0.30 + 0.70 * hair_ramp);
        } else if (role == 3u) {
            // Endfield Eye Iris: crisp unmuddy glowing anime eye + sharp white specular catchlight
            let sparkle = pow(clamp(dot(n, normalize(v + vec3<f32>(0.22, 0.28, 0.0))), 0.0, 1.0), 160.0);
            rgb = base_c * (0.94 + 0.14 * half_lambert) + vec3<f32>(0.95, 0.96, 1.0) * sparkle * 0.65;
        } else if (role == 12u) {
            // Sheer Silk Stockings in Endfield NPR mode (micro-knit weave + Beer-Lambert rim + dual aniso sheen)
            rgb = shade_silk_stocking(base_c, n, t_ortho, b_vec, v, ef_l, in.uv, ao) * 1.02;
        } else {
            // Endfield Cloth / Leather / Metal: authentic HGRP PBR-NPR hybrid + dual-softbox studio env
            let cloth_ramp = smoothstep(0.26, 0.58, half_lambert);
            let f0 = mix(vec3<f32>(0.04), base_c, metal);
            let spec = studio_ggx(f0, rough, ef_nl_sat, nv, ef_nh, ef_vh);
            let diff_base = base_c * (1.0 - 0.85 * metal);
            let shadow_col = diff_base * vec3<f32>(0.42, 0.41, 0.47);
            let diff_lit = mix(shadow_col, diff_base * 0.96, cloth_ramp) * (0.80 + 0.22 * ao);
            // Studio dual softbox environment reflection (from build_endfield_char_blend.py::_studio_env)
            let refl = reflect(-v, n);
            let sm = clamp(1.0 - rough, 0.0, 1.0);
            let s2 = sm * sm;
            let box_exp = 3.0 + 37.0 * s2;
            let d1 = normalize(vec3<f32>(0.25, 0.45, 0.85));
            let d2 = normalize(vec3<f32>(-0.55, 0.50, 0.65));
            let room = mix(0.08, 0.34, smoothstep(-0.35, 0.15, refl.y))
                + 0.42 * smoothstep(0.0, 0.55, refl.y)
                + 1.35 * (pow(max(dot(refl, d1), 0.0), box_exp) + 0.75 * pow(max(dot(refl, d2), 0.0), box_exp));
            let fres = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - nv, 5.0);
            let env_spec = fres * (room * s2 * ao * 0.42);
            let rim_e = vec3<f32>(0.88, 0.90, 0.98) * pow(1.0 - nv, 3.6) * (0.06 + 0.08 * ef_nl_sat);
            rgb = diff_lit + min(vec3<f32>(1.1), spec) * 0.72 + env_spec + rim_e;
        }
        var final_srgb = linear_to_srgb(endfield_hgrp_tonemap(rgb, exposure));
        if (scene.render_flags.y == 1u) {
            let wf = wireframe_edge_factor(in.bary);
            final_srgb = mix(final_srgb, vec3<f32>(0.08, 0.09, 0.10), wf * 0.60);
        }
        return vec4<f32>(final_srgb, out_alpha);
    } else if (mode == 2u) {
        // Silver Palace UE5 Cel-PBR Hybrid (direct port of Alf_Default.blend shader graphs!)
        let sp_l = normalize(vec3<f32>(0.26, 0.48, 0.84));
        let sp_h = normalize(sp_l + v);
        let sp_nl = dot(n, sp_l);
        let sp_nl_sat = max(sp_nl, 0.0);
        let sp_nh = clamp(dot(n, sp_h), 0.0, 1.0);
        let sp_vh = clamp(dot(v, sp_h), 0.0, 1.0);

        if (role == 11u) {
            // Silver Palace Face (MI_AlfDefault_C_Face01_A): luminous velvety porcelain (Emission=1.15 match!)
            let face_lit = smoothstep(-0.26, 0.14, sp_nl);
            let face_shd = base_c * vec3<f32>(0.94, 0.831, 0.832);
            let term_band = exp(-12.0 * sp_nl * sp_nl) * 0.06;
            rgb = mix(face_shd, base_c, face_lit) * 1.18
                + term_band * vec3<f32>(1.0, 0.567, 0.448) * base_c;
        } else if (role == 1u) {
            // Silver Palace Skin (MI_AlfDefault_C_Skin01_A): exact 0.12..0.36 soft ramp (Emission=1.12 match!)
            let skin_lit = smoothstep(0.12, 0.36, sp_nl_sat);
            let skin_shd = base_c * vec3<f32>(0.919, 0.834, 0.830);
            rgb = mix(skin_shd, base_c, skin_lit) * 1.14;
        } else if (role == 2u) {
            // Silver Palace Hair (MI_AlfDefault_C_Hair01_A01): 0.14..0.34 ramp + saturated darker shadow + warm peach halo
            let hair_lit = smoothstep(0.14, 0.34, sp_nl_sat);
            let luma_h = dot(base_c, vec3<f32>(0.2126, 0.7152, 0.0722));
            let sat_h = max(vec3<f32>(luma_h) + (base_c - vec3<f32>(luma_h)) * 1.14, vec3<f32>(0.0));
            let hair_shd = sat_h * 0.68;
            let halo = (1.0 - smoothstep(0.0, 0.16, abs(nv - 0.68))) * 0.24 * hair_lit;
            rgb = mix(hair_shd, base_c, hair_lit) * 1.02
                + vec3<f32>(0.724, 0.458, 0.351) * halo * (0.45 + 0.55 * base_c);
        } else if (role == 3u) {
            // Silver Palace Eye Pupil (MI_AlfDefault_C_Pupil01_A): luminous crystalline anime iris + starry catchlight
            let sparkle = pow(clamp(dot(n, normalize(v + vec3<f32>(0.24, 0.32, 0.0))), 0.0, 1.0), 180.0);
            rgb = base_c * 1.06 + vec3<f32>(0.92, 0.96, 1.0) * sparkle * 0.68;
        } else if (role == 12u) {
            // Silver Palace Sheer Silk Stockings (MI_AlfDefault_C_Body01_B02: micro-knit weave + Beer-Lambert rim + dual aniso sheen!)
            rgb = shade_silk_stocking(base_c, n, t_ortho, b_vec, v, sp_l, in.uv, ao) * 1.04;
        } else {
            // Silver Palace Body/Outfit (MI_AlfDefault_C_Body01_A): real MRA Principled PBR + 0.58 cool slate floor + subtle rim
            let f0 = mix(vec3<f32>(0.04), base_c, metal);
            let spec = studio_ggx(f0, rough, sp_nl_sat, nv, sp_nh, sp_vh);
            let diff_pbr = base_c * (1.0 - 0.85 * metal) * (0.28 + 0.78 * sp_nl_sat) * (0.80 + 0.20 * ao);
            let refl = reflect(-v, n);
            let env_lobe = mix(0.20, 0.52, smoothstep(-0.3, 0.6, refl.y)) * (1.0 - rough * 0.60);
            let env_metal = f0 * env_lobe * (0.40 + 1.20 * metal);
            let pbr_part = diff_pbr + min(vec3<f32>(1.15), spec) * 0.72 + env_metal;
            let slate_floor = base_c * vec3<f32>(0.44, 0.43, 0.49) * (0.74 + 0.26 * ao);
            let rim_sp = pow(1.0 - nv, 3.2) * 0.14 * vec3<f32>(0.88, 0.91, 1.0);
            rgb = (pbr_part * 0.68 + slate_floor * 0.58 + rim_sp) * 1.02;
        }
        var final_srgb = linear_to_srgb(silver_neutral_tonemap(rgb, exposure));
        if (scene.render_flags.y == 1u) {
            let wf = wireframe_edge_factor(in.bary);
            final_srgb = mix(final_srgb, vec3<f32>(0.08, 0.09, 0.10), wf * 0.60);
        }
        return vec4<f32>(final_srgb, out_alpha);
    } else {
        // Mode 0: Standard Studio PBR (Cook-Torrance GGX + Subtle Skin/Face Wrap)
        let f0 = mix(vec3<f32>(0.04), base_c, metal);
        let spec = studio_ggx(f0, rough, nl_sat, nv, nh, vh);
        let is_skin = (role == 1u || role == 11u);
        let wrap = select(nl_sat, clamp((nl + 0.24) / 1.24, 0.0, 1.0), is_skin);
        let diff_col = base_c * (1.0 - metal * 0.82);
        let key_lit = scene.key_color.rgb * scene.key_color.w * wrap;
        let fill_lit = scene.fill_color.rgb * scene.fill_color.w * (0.35 + 0.65 * fill_nl);
        let rim_lit = scene.rim_color.rgb * scene.rim_color.w * rim_nl * (0.25 + 0.75 * edge);
        let hemi = mix(amb * 0.65, amb * 1.25, n.y * 0.5 + 0.5) * ao;
        rgb = diff_col * (hemi + key_lit + fill_lit) + min(vec3<f32>(2.0), spec) * scene.key_color.rgb * scene.key_color.w + rim_lit * (0.20 + 0.80 * diff_col);
        if (role == 12u) {
            rgb = shade_silk_stocking(base_c, n, t_ortho, b_vec, v, l, in.uv, ao) * (0.78 + 0.28 * scene.key_color.w);
        } else if (role == 3u) {
            // Keep iris vibrant and clear under PBR too
            let sparkle = pow(clamp(dot(n, normalize(v + vec3<f32>(0.25, 0.30, 0.0))), 0.0, 1.0), 140.0);
            rgb = rgb * 1.12 + vec3<f32>(0.55, 0.85, 0.95) * sparkle;
        } else if (role == 5u) {
            // Phase 2: Atelier Jacquard Anisotropic Warp/Weft Silk + Diagonal Twill & Fine Gold Brocade Lattice
            let t_h = dot(t_ortho, h);
            let b_h = dot(b_vec, h);
            let warp_spec = exp(-22.0 * t_h * t_h - 4.0 * b_h * b_h) * pow(nh, 6.0);
            let weft_spec = exp(-4.0 * t_h * t_h - 26.0 * b_h * b_h) * pow(nh, 6.0);
            let twill = 0.5 + 0.5 * sin((in.uv.x * 160.0 + in.uv.y * 160.0) * 3.14159);
            let du_l = abs(fract(in.uv.x * 9.0 + in.uv.y * 12.0) - 0.5);
            let dv_l = abs(fract(in.uv.x * 9.0 - in.uv.y * 12.0) - 0.5);
            let lattice = smoothstep(0.055, 0.015, min(du_l, dv_l));
            let border = smoothstep(0.91, 0.96, in.uv.y) * (1.0 - smoothstep(0.97, 0.995, in.uv.y));
            let gold = vec3<f32>(0.86, 0.66, 0.24);
            let brocade = clamp(lattice * 0.28 + border * 0.85, 0.0, 0.90);
            rgb = rgb * (0.94 + 0.08 * twill);
            rgb = mix(rgb, gold * (0.35 + 0.85 * nl_sat + pow(nh, 42.0) * 0.45), brocade);
            rgb = rgb + (base_c * 0.85 + vec3<f32>(0.24, 0.09, 0.11)) * (warp_spec * 0.34 + weft_spec * 0.22)
                + mix(base_c * 1.4, gold, 0.35) * edge * 0.26;
        } else if (role == 9u) {
            // Phase 2: Velvet & Garter Band with retro-reflective sheen + gold piping edge
            let velvet_sheen = pow(1.0 - nv, 2.2) * (0.28 + 0.72 * nl_sat);
            let piping = 1.0 - smoothstep(0.06, 0.14, min(in.uv.y, 1.0 - in.uv.y));
            rgb = rgb * 0.82 + (base_c * 1.45 + vec3<f32>(0.18, 0.10, 0.22)) * velvet_sheen * 0.55;
            rgb = mix(rgb, vec3<f32>(0.88, 0.70, 0.30) * (0.45 + 0.85 * nl_sat + pow(nh, 48.0) * 0.5), piping * 0.85);
        }
    }

    var final_srgb = linear_to_srgb(aces_filmic(rgb * exposure));

    // Optional dark achromatic wireframe overlay on top of any shaded mode
    if (scene.render_flags.y == 1u) {
        let wf = wireframe_edge_factor(in.bary);
        final_srgb = mix(final_srgb, vec3<f32>(0.08, 0.09, 0.10), wf * 0.60);
    }

    return vec4<f32>(final_srgb, out_alpha);
}

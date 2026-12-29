use crate::camera::OrbitCamera;
use bytemuck::{Pod, Zeroable};
use forge_assets::{DecodedTexture, ForgeActor, SubMesh};
use forge_core::{ForgeDocument, LightingPreset, ShadingMode, TextileKind, ViewportTool};
use forge_physics::{
    DAMAGE_MASK_SIZE, DeformedSubMesh, DynamicRenderSurface, DynamicSurfaceKind, SimulationEngine,
    collect_leg_bone_sets, compute_rest_leg_uv, vertex_leg_id,
};
use glam::{Mat4, Vec3};
use rayon::prelude::*;
use std::path::Path;
use thiserror::Error;
use wgpu::util::DeviceExt;

#[derive(Debug, Error)]
pub enum RenderError {
    #[error("No suitable GPU adapter found")]
    NoAdapter,
    #[error("Failed to create GPU device: {0}")]
    Device(String),
    #[error("Image save failed: {0}")]
    Image(#[from] image::ImageError),
    #[error("GPU readback failed: {0}")]
    Readback(String),
}

/// Per-frame dynamic geometry stream (40 bytes — 2.2x smaller PCIe upload than interleaved 88B!).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DynamicVertex {
    pos: [f32; 3],
    normal: [f32; 3],
    tangent: [f32; 4],
}

/// Static attribute stream uploaded ONCE on `upload_actor` (48 bytes — 0 bytes/frame during playback!).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct StaticVertex {
    uv: [f32; 2],
    bary: [f32; 3],
    color: [f32; 4],
    /// H-04: Per-vertex topological leg ownership (`0.0 = non-leg`, `1.0 = left leg`, `2.0 = right leg`)
    leg_id: f32,
    /// Pose-invariant cylindrical stocking UV (`[-1,-1]` outside leg).
    leg_uv: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LineVertex {
    pos: [f32; 3],
    color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SceneUniforms {
    view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    key_dir: [f32; 4],
    key_color: [f32; 4],
    fill_dir: [f32; 4],
    fill_color: [f32; 4],
    rim_dir: [f32; 4],
    rim_color: [f32; 4],
    ambient_exposure: [f32; 4],
    render_flags: [u32; 4],
    soft_nodes_pos_rad: [[f32; 4]; 24],
    soft_nodes_disp_mm: [[f32; 4]; 6],
    skin_dent_pos_rad: [f32; 4],
    skin_dent_nrm_depth: [f32; 4],
    phase2_params: [f32; 4],
    garter_groove: [f32; 4],
    garter_axis: [f32; 4],
    skin_dent_plane: [f32; 4],
    /// `x = 1.0` when native in-shader stocking tearing is active, `yzw` = actor linear skin RGB.
    nylon_native_params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MaterialUniforms {
    base_color: [f32; 4],
    shade_color: [f32; 4],
    mat_params: [f32; 4],
    mat_flags: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LineUniforms {
    view_proj: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct OpticsUniformsGpu {
    resolution_time: [f32; 4],
    view_right: [f32; 4],
    view_up: [f32; 4],
    view_dir: [f32; 4],
    origin_hi: [f32; 4],
    origin_lo: [f32; 4],
    center_hi: [f32; 4],
    center_lo: [f32; 4],
    lod_exposure: [f32; 4],
    scale_bar: [f32; 4],
    guard: [f32; 4],
}

struct GpuMaterial {
    bind_group: wgpu::BindGroup,
    double_sided: bool,
    has_alpha_cutout: bool,
    is_alpha_blend: bool,
    is_cornea_catchlight: bool,
    is_transparent_occluder: bool,
}

struct GpuSubMesh {
    dyn_buffer: wgpu::Buffer,
    static_buffer: wgpu::Buffer,
    vertex_count: u32,
    material_index: usize,
    scratch_dyn: Vec<DynamicVertex>,
    /// L5-01: Exact filtered vertex indices matching `scratch_dyn` 1:1 even if malformed triangles were skipped!
    valid_indices: Vec<u32>,
}

pub struct OffscreenTargets {
    pub width: u32,
    pub height: u32,
    pub msaa_tex: wgpu::Texture,
    pub msaa_view: wgpu::TextureView,
    pub resolve_tex: wgpu::Texture,
    pub resolve_view: wgpu::TextureView,
    pub depth_tex: wgpu::Texture,
    pub depth_view: wgpu::TextureView,
}

impl OffscreenTargets {
    pub fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let extent = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        let msaa_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("forge_msaa_color"),
            size: extent,
            mip_level_count: 1,
            sample_count: 4,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let resolve_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("forge_resolve_color"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("forge_msaa_depth"),
            size: extent,
            mip_level_count: 1,
            sample_count: 4,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        Self {
            width: w,
            height: h,
            msaa_view: msaa_tex.create_view(&wgpu::TextureViewDescriptor::default()),
            resolve_view: resolve_tex.create_view(&wgpu::TextureViewDescriptor::default()),
            depth_view: depth_tex.create_view(&wgpu::TextureViewDescriptor::default()),
            msaa_tex,
            resolve_tex,
            depth_tex,
        }
    }
}

/// Pure `wgpu 30.0.2` 4x MSAA renderer usable identically in live `eframe`/`egui_dock`
/// AND standalone headless CLI proof/MCP PNG capture!
pub struct ForgeRenderer {
    scene_buf: wgpu::Buffer,
    outline_scene_buf: wgpu::Buffer,
    scene_bg: wgpu::BindGroup,
    outline_scene_bg: wgpu::BindGroup,
    mat_bgl: wgpu::BindGroupLayout,
    linear_sampler: wgpu::Sampler,

    pipe_opaque_cull: wgpu::RenderPipeline,
    pipe_opaque_double: wgpu::RenderPipeline,
    pipe_alpha_cutout_cull: wgpu::RenderPipeline,
    pipe_alpha_cutout_double: wgpu::RenderPipeline,
    pipe_alpha_blend_cull: wgpu::RenderPipeline,
    pipe_alpha_blend_double: wgpu::RenderPipeline,
    pipe_outline: wgpu::RenderPipeline,

    line_uniform_buf: wgpu::Buffer,
    line_bg: wgpu::BindGroup,
    pipe_lines: wgpu::RenderPipeline,
    pipe_lines_overlay: wgpu::RenderPipeline,
    line_vb: wgpu::Buffer,
    line_vb_cap: usize,

    optics_buf: wgpu::Buffer,
    optics_bg: wgpu::BindGroup,
    pipe_optics: wgpu::RenderPipeline,

    fallback_white_tex: wgpu::Texture,
    fallback_normal_tex: wgpu::Texture,
    fallback_mask_tex: wgpu::Texture,
    nylon_damage_tex: wgpu::Texture,
    nylon_damage_version: u64,
    uploaded_deformed_generation: u64,
    native_skin_linear: [f32; 3],

    gpu_materials: Vec<GpuMaterial>,
    gpu_submeshes: Vec<GpuSubMesh>,
    gpu_dynamic_meshes: Vec<(GpuSubMesh, GpuMaterial)>,
    weapon_actor: Option<ForgeActor>,
    weapon_materials: Vec<GpuMaterial>,
    weapon_submeshes: Vec<GpuSubMesh>,
    pub targets: OffscreenTargets,
}

impl ForgeRenderer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, width: u32, height: u32) -> Self {
        let char_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("forge_character_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/character.wgsl").into()),
        });
        let line_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("forge_lines_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/lines.wgsl").into()),
        });
        let optics_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("forge_optics_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/optics.wgsl").into()),
        });

        let bgl_uniform = |binding: u32, visibility: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bgl_tex2d = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let bgl_sampler = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };

        let scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene_bgl"),
            entries: &[
                bgl_uniform(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                bgl_tex2d(1),
                bgl_sampler(2),
            ],
        });

        let mat_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mat_bgl"),
            entries: &[
                bgl_uniform(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                bgl_tex2d(1),
                bgl_tex2d(2),
                bgl_tex2d(3),
                bgl_sampler(4),
            ],
        });

        let char_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("char_pl"),
            bind_group_layouts: &[Some(&scene_bgl), Some(&mat_bgl)],
            immediate_size: 0,
        });

        let dyn_attrs = [
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 12,
                shader_location: 1,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 24,
                shader_location: 2,
            },
        ];
        let static_attrs = [
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: 0,
                shader_location: 3,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 8,
                shader_location: 4,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 20,
                shader_location: 5,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32,
                offset: 36,
                shader_location: 6,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: 40,
                shader_location: 7,
            },
        ];
        let dyn_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<DynamicVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &dyn_attrs,
        };
        let static_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<StaticVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &static_attrs,
        };

        let make_char_pipe = |label: &str,
                              cull_mode: Option<wgpu::Face>,
                              blend: Option<wgpu::BlendState>,
                              depth_write: bool,
                              alpha_to_coverage: bool| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&char_pl),
                vertex: wgpu::VertexState {
                    module: &char_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[Some(dyn_layout.clone()), Some(static_layout.clone())],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &char_shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode,
                    front_face: wgpu::FrontFace::Ccw,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(depth_write),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: 4,
                    mask: !0,
                    alpha_to_coverage_enabled: alpha_to_coverage,
                },
                multiview_mask: None,
                cache: None,
            })
        };

        let pipe_opaque_cull = make_char_pipe("char_opaque_cull", Some(wgpu::Face::Back), None, true, false);
        let pipe_opaque_double = make_char_pipe("char_opaque_double", None, None, true, false);
        // M5-05: Separate single-sided and double-sided 4x MSAA Alpha-to-Coverage pipelines so
        // MASK materials respect `mat.double_sided`!
        let pipe_alpha_cutout_cull =
            make_char_pipe("char_alpha_cutout_cull", Some(wgpu::Face::Back), None, true, true);
        let pipe_alpha_cutout_double =
            make_char_pipe("char_alpha_cutout_double", None, None, true, true);
        // M4-11: Separate single-sided and double-sided alpha-blend pipelines so single-sided
        // translucent materials (e.g. BEACON_VRM1 HairF/Film) respect backface culling!
        let pipe_alpha_blend_cull = make_char_pipe(
            "char_alpha_blend_cull",
            Some(wgpu::Face::Back),
            Some(wgpu::BlendState::ALPHA_BLENDING),
            false,
            false,
        );
        let pipe_alpha_blend_double = make_char_pipe(
            "char_alpha_blend_double",
            None,
            Some(wgpu::BlendState::ALPHA_BLENDING),
            false,
            false,
        );
        let pipe_outline = make_char_pipe("char_outline", Some(wgpu::Face::Front), None, false, false);

        // Lines pipeline (depth-tested grid + always-on-top skeleton/CoM overlay)
        let line_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("line_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let line_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("line_pl"),
            bind_group_layouts: &[Some(&line_bgl)],
            immediate_size: 0,
        });
        let lv_attrs = [
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 12,
                shader_location: 1,
            },
        ];
        let lv_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<LineVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &lv_attrs,
        };
        let make_line_pipe = |label: &str, depth_compare: wgpu::CompareFunction| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&line_pl),
                vertex: wgpu::VertexState {
                    module: &line_shader,
                    entry_point: Some("vs_line"),
                    buffers: &[Some(lv_layout.clone())],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &line_shader,
                    entry_point: Some("fs_line"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::LineList,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(depth_compare),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: 4,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview_mask: None,
                cache: None,
            })
        };
        let pipe_lines = make_line_pipe("lines_depth", wgpu::CompareFunction::LessEqual);
        let pipe_lines_overlay = make_line_pipe("lines_overlay", wgpu::CompareFunction::Always);

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("forge_linear_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });

        let fallback_white_tex = create_1x1_texture(device, queue, [255, 255, 255, 255], true);
        let fallback_normal_tex = create_1x1_texture(device, queue, [128, 128, 255, 255], false);
        let fallback_mask_tex = create_1x1_texture(device, queue, [0, 255, 0, 90], false);
        let nylon_damage_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("nylon_damage_mask"),
            size: wgpu::Extent3d {
                width: DAMAGE_MASK_SIZE,
                height: DAMAGE_MASK_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let nylon_dmg_view_init =
            nylon_damage_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let zero_scene = SceneUniforms::zeroed();
        let scene_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("scene_uniform"),
            contents: bytemuck::bytes_of(&zero_scene),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let outline_scene_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("outline_scene_uniform"),
            contents: bytemuck::bytes_of(&zero_scene),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let scene_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene_bg"),
            layout: &scene_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: scene_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&nylon_dmg_view_init),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&linear_sampler),
                },
            ],
        });
        let outline_scene_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("outline_scene_bg"),
            layout: &scene_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: outline_scene_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&nylon_dmg_view_init),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&linear_sampler),
                },
            ],
        });

        let line_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("line_uniform"),
            contents: bytemuck::bytes_of(&LineUniforms {
                view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let line_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("line_bg"),
            layout: &line_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: line_uniform_buf.as_entire_binding(),
            }],
        });

        let line_vb_cap = 16384;
        let line_vb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("line_vb"),
            size: (line_vb_cap * std::mem::size_of::<LineVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let optics_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("optics_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let optics_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("optics_uniform"),
            contents: bytemuck::bytes_of(&OpticsUniformsGpu::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let optics_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("optics_bg"),
            layout: &optics_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: optics_buf.as_entire_binding(),
            }],
        });
        let optics_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("optics_pl"),
            bind_group_layouts: &[Some(&optics_bgl)],
            immediate_size: 0,
        });
        let pipe_optics = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pipe_optics"),
            layout: Some(&optics_pl),
            vertex: wgpu::VertexState {
                module: &optics_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &optics_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState {
                count: 4,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview_mask: None,
            cache: None,
        });

        Self {
            scene_buf,
            outline_scene_buf,
            scene_bg,
            outline_scene_bg,
            mat_bgl,
            linear_sampler,
            pipe_opaque_cull,
            pipe_opaque_double,
            pipe_alpha_cutout_cull,
            pipe_alpha_cutout_double,
            pipe_alpha_blend_cull,
            pipe_alpha_blend_double,
            pipe_outline,
            line_uniform_buf,
            line_bg,
            pipe_lines,
            pipe_lines_overlay,
            line_vb,
            line_vb_cap,
            optics_buf,
            optics_bg,
            pipe_optics,
            fallback_white_tex,
            fallback_normal_tex,
            fallback_mask_tex,
            nylon_damage_tex,
            nylon_damage_version: 0,
            uploaded_deformed_generation: 0,
            native_skin_linear: [0.84, 0.62, 0.54],
            gpu_materials: Vec::new(),
            gpu_submeshes: Vec::new(),
            gpu_dynamic_meshes: Vec::new(),
            weapon_actor: None,
            weapon_materials: Vec::new(),
            weapon_submeshes: Vec::new(),
            targets: OffscreenTargets::new(device, width, height),
        }
    }

    pub fn resize_if_needed(&mut self, device: &wgpu::Device, width: u32, height: u32) -> bool {
        let w = width.max(1);
        let h = height.max(1);
        if self.targets.width == w && self.targets.height == h {
            return false;
        }
        self.targets = OffscreenTargets::new(device, w, h);
        true
    }

    pub fn upload_actor(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, actor: &ForgeActor) {
        self.gpu_materials.clear();
        self.gpu_submeshes.clear();
        // M10: Force fresh damage-mask & deformed-vertex GPU upload whenever switching actors!
        self.nylon_damage_version = 0;
        self.uploaded_deformed_generation = 0;

        let fb_white_view = self
            .fallback_white_tex
            .create_view(&wgpu::TextureViewDescriptor::default());
        let fb_norm_view = self
            .fallback_normal_tex
            .create_view(&wgpu::TextureViewDescriptor::default());
        let fb_mask_view = self
            .fallback_mask_tex
            .create_view(&wgpu::TextureViewDescriptor::default());

        for mat in &actor.materials {
            let alb_tex = mat
                .albedo_tex
                .as_ref()
                .map(|t| upload_decoded_tex(device, queue, t));
            let nrm_tex = mat
                .normal_tex
                .as_ref()
                .map(|t| upload_decoded_tex(device, queue, t));
            let msk_tex = mat
                .mask_tex
                .as_ref()
                .map(|t| upload_decoded_tex(device, queue, t));

            let alb_view = alb_tex
                .as_ref()
                .map(|t| t.create_view(&wgpu::TextureViewDescriptor::default()));
            let nrm_view = nrm_tex
                .as_ref()
                .map(|t| t.create_view(&wgpu::TextureViewDescriptor::default()));
            let msk_view = msk_tex
                .as_ref()
                .map(|t| t.create_view(&wgpu::TextureViewDescriptor::default()));

            let mu = MaterialUniforms {
                base_color: mat.base_color,
                shade_color: [mat.shade_color[0], mat.shade_color[1], mat.shade_color[2], 1.0],
                mat_params: [
                    mat.metallic,
                    mat.roughness,
                    mat.alpha_cutoff,
                    if mat.flip_normal_green { 1.0 } else { 0.0 },
                ],
                mat_flags: [
                    mat.surface_role as u32,
                    if mat.has_urp_mask {
                        1u32
                    } else if mat.has_gltf_orm {
                        2u32
                    } else {
                        0u32
                    },
                    if mat.is_cornea_catchlight {
                        1u32
                    } else if mat.alpha_blend {
                        2u32
                    } else {
                        0u32
                    },
                    u32::from(mat.is_transparent_occluder),
                ],
            };
            let mbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&mat.name),
                contents: bytemuck::bytes_of(&mu),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&mat.name),
                layout: &self.mat_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: mbuf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(
                            alb_view.as_ref().unwrap_or(&fb_white_view),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(
                            nrm_view.as_ref().unwrap_or(&fb_norm_view),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(
                            msk_view.as_ref().unwrap_or(&fb_mask_view),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                    },
                ],
            });
            self.gpu_materials.push(GpuMaterial {
                bind_group: bg,
                double_sided: mat.double_sided,
                has_alpha_cutout: mat.alpha_cutoff > 0.0,
                is_alpha_blend: mat.alpha_blend,
                is_cornea_catchlight: mat.is_cornea_catchlight,
                is_transparent_occluder: mat.is_transparent_occluder,
            });
        }

        // Auto-sample character's own skin albedo (linear RGB) so native stocking tears reveal
        // that exact character's real skin tone (porcelain on Faessy/Alf, warm olive-peach on Xaihi)!
        self.native_skin_linear = sample_actor_skin_linear(actor);

        // Expand triangle lists with per-triangle barycentric coordinates [(1,0,0), (0,1,0), (0,0,1)],
        // per-vertex topological leg IDs, and pose-invariant cylindrical stocking UVs!
        let (l_leg_bones, r_leg_bones) = collect_leg_bone_sets(actor);
        for sm in &actor.submeshes {
            let (dyn_verts, static_verts, valid_indices) = build_expanded_vertices(
                Some(actor),
                sm,
                &sm.base_positions,
                &sm.base_normals,
                &l_leg_bones,
                &r_leg_bones,
            );
            let vcount = dyn_verts.len() as u32;
            let dyn_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&sm.name),
                contents: bytemuck::cast_slice(&dyn_verts),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            });
            let static_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("static_vb"),
                contents: bytemuck::cast_slice(&static_verts),
                usage: wgpu::BufferUsages::VERTEX,
            });
            self.gpu_submeshes.push(GpuSubMesh {
                dyn_buffer,
                static_buffer,
                vertex_count: vcount,
                material_index: sm.material_index.min(self.gpu_materials.len().saturating_sub(1)),
                scratch_dyn: dyn_verts,
                valid_indices,
            });
        }
    }

    /// Streams ONLY the compact 40-byte dynamic stream (pos/normal/tangent) in parallel with `rayon`
    /// and skips GPU uploads completely (`0 bytes`) when `deformed_generation` is unchanged!
    pub fn update_deformed_meshes(
        &mut self,
        queue: &wgpu::Queue,
        actor: &ForgeActor,
        deformed: &[DeformedSubMesh],
        deformed_generation: u64,
    ) {
        if deformed_generation != 0 && deformed_generation == self.uploaded_deformed_generation {
            return;
        }
        for ((_sm, def), gpu_sm) in actor
            .submeshes
            .iter()
            .zip(deformed.iter())
            .zip(self.gpu_submeshes.iter_mut())
        {
            if gpu_sm.vertex_count == 0 {
                continue;
            }
            let pos = &def.positions;
            let nrm = &def.normals;
            let tan = &def.tangents;
            gpu_sm
                .scratch_dyn
                .par_iter_mut()
                .zip(gpu_sm.valid_indices.par_iter())
                .for_each(|(out_v, &src_i)| {
                    let si = src_i as usize;
                    if let (Some(&p), Some(&n), Some(&t)) = (pos.get(si), nrm.get(si), tan.get(si)) {
                        out_v.pos = p.to_array();
                        out_v.normal = n.to_array();
                        out_v.tangent = t.to_array();
                    }
                });
            queue.write_buffer(&gpu_sm.dyn_buffer, 0, bytemuck::cast_slice(&gpu_sm.scratch_dyn));
        }
        self.uploaded_deformed_generation = deformed_generation;
    }

    fn sync_dynamic_surfaces(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        doc: &ForgeDocument,
        sim: &SimulationEngine,
    ) {
        if sim.nylon_snag.damage_mask_version != self.nylon_damage_version {
            let expected = (DAMAGE_MASK_SIZE * DAMAGE_MASK_SIZE * 4) as usize;
            if sim.nylon_snag.damage_mask_rgba.len() == expected {
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &self.nylon_damage_tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    &sim.nylon_snag.damage_mask_rgba,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(DAMAGE_MASK_SIZE * 4),
                        rows_per_image: Some(DAMAGE_MASK_SIZE),
                    },
                    wgpu::Extent3d {
                        width: DAMAGE_MASK_SIZE,
                        height: DAMAGE_MASK_SIZE,
                        depth_or_array_layers: 1,
                    },
                );
            }
            self.nylon_damage_version = sim.nylon_snag.damage_mask_version;
        }

        let surfs = sim.collect_dynamic_surfaces(doc);
        self.gpu_dynamic_meshes.clear();
        if surfs.is_empty() {
            return;
        }

        let fb_white_view = self
            .fallback_white_tex
            .create_view(&wgpu::TextureViewDescriptor::default());
        let fb_norm_view = self
            .fallback_normal_tex
            .create_view(&wgpu::TextureViewDescriptor::default());
        let fb_mask_view = self
            .fallback_mask_tex
            .create_view(&wgpu::TextureViewDescriptor::default());
        let nylon_view = self
            .nylon_damage_tex
            .create_view(&wgpu::TextureViewDescriptor::default());

        for surf in &surfs {
            let (dyn_verts, static_verts) = build_dynamic_expanded_vertices(surf);
            if dyn_verts.is_empty() {
                continue;
            }
            let vcount = dyn_verts.len() as u32;
            let dyn_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&surf.name),
                contents: bytemuck::cast_slice(&dyn_verts),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let static_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("dyn_static_vb"),
                contents: bytemuck::cast_slice(&static_verts),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let mu = MaterialUniforms {
                base_color: surf.base_color,
                shade_color: [
                    surf.base_color[0] * 0.65,
                    surf.base_color[1] * 0.60,
                    surf.base_color[2] * 0.72,
                    1.0,
                ],
                mat_params: [surf.metallic, surf.roughness, -1.0, 0.0],
                mat_flags: [
                    surf.kind as u32,
                    0,
                    if surf.alpha_blend { 2u32 } else { 0u32 },
                    0,
                ],
            };
            let mbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&surf.name),
                contents: bytemuck::bytes_of(&mu),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let mask_ref = if surf.kind == DynamicSurfaceKind::NylonStocking {
                &nylon_view
            } else {
                &fb_mask_view
            };
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&surf.name),
                layout: &self.mat_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: mbuf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&fb_white_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&fb_norm_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(mask_ref),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                    },
                ],
            });
            self.gpu_dynamic_meshes.push((
                GpuSubMesh {
                    dyn_buffer,
                    static_buffer,
                    vertex_count: vcount,
                    material_index: 0,
                    scratch_dyn: Vec::new(),
                    valid_indices: Vec::new(),
                },
                GpuMaterial {
                    bind_group: bg,
                    double_sided: surf.double_sided,
                    has_alpha_cutout: false,
                    is_alpha_blend: surf.alpha_blend,
                    is_cornea_catchlight: false,
                    is_transparent_occluder: false,
                },
            ));
        }
    }

    /// Phase 3: Uploads (or clears) a textured False Ledger rigid weapon prop (`Pistol`, `MP7`, `Shotgun`, etc.)!
    pub fn upload_weapon_prop(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        weapon: Option<ForgeActor>,
    ) {
        self.weapon_materials.clear();
        self.weapon_submeshes.clear();
        self.weapon_actor = None;
        let Some(actor) = weapon else {
            return;
        };

        let fb_white_view = self
            .fallback_white_tex
            .create_view(&wgpu::TextureViewDescriptor::default());
        let fb_norm_view = self
            .fallback_normal_tex
            .create_view(&wgpu::TextureViewDescriptor::default());
        let fb_mask_view = self
            .fallback_mask_tex
            .create_view(&wgpu::TextureViewDescriptor::default());

        for mat in &actor.materials {
            let alb_tex = mat
                .albedo_tex
                .as_ref()
                .map(|t| upload_decoded_tex(device, queue, t));
            let nrm_tex = mat
                .normal_tex
                .as_ref()
                .map(|t| upload_decoded_tex(device, queue, t));
            let msk_tex = mat
                .mask_tex
                .as_ref()
                .map(|t| upload_decoded_tex(device, queue, t));

            let alb_view = alb_tex
                .as_ref()
                .map(|t| t.create_view(&wgpu::TextureViewDescriptor::default()));
            let nrm_view = nrm_tex
                .as_ref()
                .map(|t| t.create_view(&wgpu::TextureViewDescriptor::default()));
            let msk_view = msk_tex
                .as_ref()
                .map(|t| t.create_view(&wgpu::TextureViewDescriptor::default()));

            let mu = MaterialUniforms {
                base_color: mat.base_color,
                shade_color: [mat.shade_color[0], mat.shade_color[1], mat.shade_color[2], 1.0],
                mat_params: [
                    mat.metallic,
                    mat.roughness,
                    mat.alpha_cutoff,
                    if mat.flip_normal_green { 1.0 } else { 0.0 },
                ],
                mat_flags: [
                    mat.surface_role as u32,
                    u32::from(mat.has_urp_mask),
                    0u32,
                    0u32,
                ],
            };
            let mbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&mat.name),
                contents: bytemuck::bytes_of(&mu),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&mat.name),
                layout: &self.mat_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: mbuf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(
                            alb_view.as_ref().unwrap_or(&fb_white_view),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(
                            nrm_view.as_ref().unwrap_or(&fb_norm_view),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(
                            msk_view.as_ref().unwrap_or(&fb_mask_view),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                    },
                ],
            });
            self.weapon_materials.push(GpuMaterial {
                bind_group: bg,
                double_sided: mat.double_sided,
                has_alpha_cutout: false,
                is_alpha_blend: false,
                is_cornea_catchlight: false,
                is_transparent_occluder: false,
            });
        }

        let no_legs = std::collections::HashSet::new();
        for sm in &actor.submeshes {
            let (dyn_verts, static_verts, valid_indices) = build_expanded_vertices(
                None,
                sm,
                &sm.base_positions,
                &sm.base_normals,
                &no_legs,
                &no_legs,
            );
            let vcount = dyn_verts.len() as u32;
            let dyn_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&sm.name),
                contents: bytemuck::cast_slice(&dyn_verts),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            });
            let static_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("weapon_static_vb"),
                contents: bytemuck::cast_slice(&static_verts),
                usage: wgpu::BufferUsages::VERTEX,
            });
            self.weapon_submeshes.push(GpuSubMesh {
                dyn_buffer,
                static_buffer,
                vertex_count: vcount,
                material_index: sm.material_index.min(self.weapon_materials.len().saturating_sub(1)),
                scratch_dyn: dyn_verts,
                valid_indices,
            });
        }
        self.weapon_actor = Some(actor);
    }

    fn update_weapon_prop_vertices(&mut self, queue: &wgpu::Queue, world_mat: Mat4) {
        let Some(actor) = self.weapon_actor.as_ref() else {
            return;
        };
        for (sm, gsm) in actor.submeshes.iter().zip(self.weapon_submeshes.iter_mut()) {
            let m = world_mat * sm.static_world_mat;
            let n_mat = glam::Mat3::from_mat4(m);
            gsm.scratch_dyn
                .par_iter_mut()
                .zip(gsm.valid_indices.par_iter())
                .for_each(|(dst, &vi_u32)| {
                    let vi = vi_u32 as usize;
                    let wp = m.transform_point3(sm.base_positions[vi]);
                    let wn = (n_mat * sm.base_normals[vi]).normalize_or_zero();
                    let t = sm.base_tangents[vi];
                    let wt = (n_mat * Vec3::new(t.x, t.y, t.z)).normalize_or_zero();
                    dst.pos = wp.to_array();
                    dst.normal = wn.to_array();
                    dst.tangent = [wt.x, wt.y, wt.z, t.w];
                });
            if !gsm.scratch_dyn.is_empty() {
                queue.write_buffer(&gsm.dyn_buffer, 0, bytemuck::cast_slice(&gsm.scratch_dyn));
            }
        }
    }

    pub fn render_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &OrbitCamera,
        doc: &ForgeDocument,
        sim: &SimulationEngine,
    ) {
        // Phase 3: Fullscreen 2 m – 2 µm Lifted-Origin Optical Bench Pass!
        if doc.optics.enabled {
            let (op, _bar) = forge_physics::build_optics_frame(
                &doc.optics,
                self.targets.width,
                self.targets.height,
                sim.sim_clock_s,
            );
            let gpu_op = OpticsUniformsGpu {
                resolution_time: op.resolution_time,
                view_right: op.view_right,
                view_up: op.view_up,
                view_dir: op.view_dir,
                origin_hi: op.origin_hi,
                origin_lo: op.origin_lo,
                center_hi: op.center_hi,
                center_lo: op.center_lo,
                lod_exposure: op.lod_exposure,
                scale_bar: op.scale_bar,
                guard: op.guard,
            };
            queue.write_buffer(&self.optics_buf, 0, bytemuck::bytes_of(&gpu_op));
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("forge_optics_encoder"),
            });
            {
                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("forge_optics_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.msaa_view,
                        depth_slice: None,
                        resolve_target: Some(&self.targets.resolve_view),
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.04,
                                g: 0.04,
                                b: 0.05,
                                a: 1.0,
                            }),
                            store: wgpu::StoreOp::Discard,
                        },
                    })],
                    depth_stencil_attachment: None,
                    ..Default::default()
                });
                rpass.set_pipeline(&self.pipe_optics);
                rpass.set_bind_group(0, &self.optics_bg, &[]);
                rpass.draw(0..3, 0..1);
            }
            queue.submit(std::iter::once(encoder.finish()));
            return;
        }

        self.update_deformed_meshes(queue, &sim.actor, &sim.deformed, sim.deformed_generation);
        self.sync_dynamic_surfaces(device, queue, doc, sim);
        if sim.retarget_metrics.weapon_active && self.weapon_actor.is_some() {
            self.update_weapon_prop_vertices(queue, sim.retarget_metrics.weapon_world_mat());
        }

        let aspect = self.targets.width as f32 / self.targets.height.max(1) as f32;
        let vp = camera.view_proj(aspect);
        let eye = camera.eye_pos();

        let (key_dir, key_col, fill_dir, fill_col, rim_dir, rim_col, amb, bg_clear) =
            lighting_params(doc.viewport.lighting_preset, doc.viewport.shading_mode);

        let tet_active = doc.soft_tissue.enabled
            && doc.soft_tissue.preset != forge_core::SoftPhysicsPreset::Off;
        let mut packed_disp = [[0.0f32; 4]; 6];
        for i in 0..24 {
            // M2-04: Match `TetFem240HzSolver::apply_to_deformed_skin` gating 1:1 so disabled,
            // Off preset, intensity == 0, or max_disp_scale == 0 NEVER inject phantom heatmap values!
            let tet_bonus = if tet_active {
                sim.soft_tissue
                    .nodes
                    .get(i)
                    .map(|n| {
                        let reg = &doc.soft_tissue.regions
                            [n.region_idx.min(doc.soft_tissue.regions.len().saturating_sub(1))];
                        let inten = reg.intensity.clamp(
                            forge_core::ForgeRanges::MIN_INTENSITY,
                            forge_core::ForgeRanges::MAX_INTENSITY,
                        );
                        let disp_scale = reg.max_disp_scale.clamp(
                            forge_core::ForgeRanges::MIN_MAX_DISP,
                            forge_core::ForgeRanges::MAX_MAX_DISP,
                        );
                        if inten <= 1e-4 || disp_scale <= 1e-4 {
                            0.0
                        } else {
                            (sim.tet_fem.zone_dermal_disp_mm(n.region_idx) * 0.30 * inten.min(1.5))
                                .min(18.0)
                        }
                    })
                    .unwrap_or(0.0)
            } else {
                0.0
            };
            packed_disp[i / 4][i % 4] = sim.soft_tissue.gpu_node_disp_mm[i] + tet_bonus;
        }
        let mut node_pos = [[0.0f32; 4]; 24];
        for i in 0..24 {
            node_pos[i] = sim.soft_tissue.gpu_node_pos_radius[i].to_array();
        }

        let shading_id = match doc.viewport.shading_mode {
            ShadingMode::StandardPbr => 0u32,
            ShadingMode::EndfieldNpr => 1u32,
            ShadingMode::SilverPalace => 2u32,
            ShadingMode::FemHeatmap => 3u32,
            ShadingMode::SolidClay => 4u32,
            ShadingMode::Wireframe => 5u32,
        };
        let (dent_pos_rad, dent_nrm_depth) = sim.nylon_snag.gpu_skin_dent_uniforms();
        let skin_dent_plane = sim.nylon_snag.gpu_skin_dent_leg_plane(&sim.pose);
        let (garter_groove, garter_axis) = sim.silk_cloth.gpu_garter_groove_uniforms(doc.cloth.enabled);
        let textile_id = match doc.cloth.textile {
            TextileKind::Jacquard => 0.0,
            TextileKind::Chantilly => 1.0,
            TextileKind::Velvet => 2.0,
        };

        let su = SceneUniforms {
            view_proj: vp.to_cols_array_2d(),
            cam_pos: [eye.x, eye.y, eye.z, 1.0],
            key_dir,
            key_color: key_col,
            fill_dir,
            fill_color: fill_col,
            rim_dir,
            rim_color: rim_col,
            ambient_exposure: [amb[0], amb[1], amb[2], doc.viewport.exposure],
            render_flags: [
                shading_id,
                u32::from(doc.viewport.show_wireframe_overlay),
                0,
                sim.soft_tissue.nodes.len() as u32,
            ],
            soft_nodes_pos_rad: node_pos,
            soft_nodes_disp_mm: packed_disp,
            skin_dent_pos_rad: dent_pos_rad,
            skin_dent_nrm_depth: dent_nrm_depth,
            phase2_params: [
                doc.cloth.denier,
                doc.cloth.garter_tension,
                textile_id,
                sim.sim_clock_s,
            ],
            garter_groove,
            garter_axis,
            skin_dent_plane,
            nylon_native_params: [
                if !doc.cloth.nylon_snags.is_empty() && !doc.cloth.nylon_enabled {
                    1.0
                } else {
                    0.0
                },
                self.native_skin_linear[0],
                self.native_skin_linear[1],
                self.native_skin_linear[2],
            ],
        };
        queue.write_buffer(&self.scene_buf, 0, bytemuck::bytes_of(&su));

        let mut su_outline = su;
        su_outline.render_flags[2] = 1;
        queue.write_buffer(&self.outline_scene_buf, 0, bytemuck::bytes_of(&su_outline));

        queue.write_buffer(
            &self.line_uniform_buf,
            0,
            bytemuck::bytes_of(&LineUniforms {
                view_proj: vp.to_cols_array_2d(),
            }),
        );

        // Build depth-tested studio metric grid + overlay lines (bones, soft nodes, CoM/Fulcrum)
        let mut grid_verts = Vec::with_capacity(512);
        if doc.viewport.show_grid {
            push_studio_grid(&mut grid_verts);
        }
        let grid_count = grid_verts.len();

        let mut overlay_verts = Vec::with_capacity(2048);
        if doc.viewport.show_bones {
            push_skeleton_lines(&mut overlay_verts, sim);
        }
        if doc.viewport.show_soft_nodes {
            push_soft_node_markers(&mut overlay_verts, sim);
        }
        if doc.viewport.show_com_fulcrum {
            push_com_fulcrum_overlay(&mut overlay_verts, sim);
        }
        push_phase2_gizmos(&mut overlay_verts, doc, sim);

        let mut all_lines = grid_verts;
        all_lines.extend_from_slice(&overlay_verts);
        let total_line_verts = all_lines.len().min(self.line_vb_cap);
        if total_line_verts > 0 {
            queue.write_buffer(
                &self.line_vb,
                0,
                bytemuck::cast_slice(&all_lines[..total_line_verts]),
            );
        }

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("forge_render_encoder"),
        });

        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("forge_main_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.msaa_view,
                    depth_slice: None,
                    resolve_target: Some(&self.targets.resolve_view),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: bg_clear[0],
                            g: bg_clear[1],
                            b: bg_clear[2],
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });

            // 1. Depth-tested studio ground grid
            if grid_count > 0 {
                rpass.set_pipeline(&self.pipe_lines);
                rpass.set_bind_group(0, &self.line_bg, &[]);
                rpass.set_vertex_buffer(0, self.line_vb.slice(..));
                rpass.draw(0..grid_count.min(total_line_verts) as u32, 0..1);
            }

            // 2. Opaque & alpha-tested character submeshes (excluding AlphaMode::Blend translucent meshes!)
            rpass.set_bind_group(0, &self.scene_bg, &[]);
            for sm in &self.gpu_submeshes {
                let mat = &self.gpu_materials[sm.material_index];
                if mat.is_transparent_occluder
                    || mat.is_cornea_catchlight
                    || mat.is_alpha_blend
                    || sm.vertex_count == 0
                {
                    continue;
                }
                rpass.set_pipeline(if mat.has_alpha_cutout {
                    if mat.double_sided {
                        &self.pipe_alpha_cutout_double
                    } else {
                        &self.pipe_alpha_cutout_cull
                    }
                } else if mat.double_sided {
                    &self.pipe_opaque_double
                } else {
                    &self.pipe_opaque_cull
                });
                rpass.set_bind_group(1, &mat.bind_group, &[]);
                rpass.set_vertex_buffer(0, sm.dyn_buffer.slice(..));
                rpass.set_vertex_buffer(1, sm.static_buffer.slice(..));
                rpass.draw(0..sm.vertex_count, 0..1);
            }

            // 2b. Phase 2 Opaque Dynamic Surfaces (Silk Jacquard, Velvet, Garter)
            for (dsm, dmat) in &self.gpu_dynamic_meshes {
                if dmat.is_alpha_blend || dsm.vertex_count == 0 {
                    continue;
                }
                rpass.set_pipeline(if dmat.double_sided {
                    &self.pipe_opaque_double
                } else {
                    &self.pipe_opaque_cull
                });
                rpass.set_bind_group(1, &dmat.bind_group, &[]);
                rpass.set_vertex_buffer(0, dsm.dyn_buffer.slice(..));
                rpass.set_vertex_buffer(1, dsm.static_buffer.slice(..));
                rpass.draw(0..dsm.vertex_count, 0..1);
            }

            // 2c. Phase 3 Attached Rigid Weapon Prop (False Ledger FBX + Real PBR Textures!)
            if sim.retarget_metrics.weapon_active && !self.weapon_submeshes.is_empty() {
                for wsm in &self.weapon_submeshes {
                    if wsm.vertex_count == 0 {
                        continue;
                    }
                    let wmat = &self.weapon_materials[wsm.material_index];
                    rpass.set_pipeline(if wmat.double_sided {
                        &self.pipe_opaque_double
                    } else {
                        &self.pipe_opaque_cull
                    });
                    rpass.set_bind_group(1, &wmat.bind_group, &[]);
                    rpass.set_vertex_buffer(0, wsm.dyn_buffer.slice(..));
                    rpass.set_vertex_buffer(1, wsm.static_buffer.slice(..));
                    rpass.draw(0..wsm.vertex_count, 0..1);
                }
            }

            // 3. Endfield Inverted-Hull Outline pass
            if doc.viewport.shading_mode == ShadingMode::EndfieldNpr {
                rpass.set_pipeline(&self.pipe_outline);
                rpass.set_bind_group(0, &self.outline_scene_bg, &[]);
                for sm in &self.gpu_submeshes {
                    let mat = &self.gpu_materials[sm.material_index];
                    if mat.is_transparent_occluder
                        || mat.is_cornea_catchlight
                        || mat.is_alpha_blend
                        || sm.vertex_count == 0
                    {
                        continue;
                    }
                    rpass.set_bind_group(1, &mat.bind_group, &[]);
                    rpass.set_vertex_buffer(0, sm.dyn_buffer.slice(..));
                    rpass.set_vertex_buffer(1, sm.static_buffer.slice(..));
                    rpass.draw(0..sm.vertex_count, 0..1);
                }
            }

            // 4. Translucent Alpha-Blend pass (M4-11: back-to-front sorted by camera distance + respects mat.double_sided!)
            let mut blend_order: Vec<(usize, f32)> = self
                .gpu_submeshes
                .iter()
                .enumerate()
                .filter_map(|(idx, sm)| {
                    let mat = &self.gpu_materials[sm.material_index];
                    if (!mat.is_cornea_catchlight && !mat.is_alpha_blend) || sm.vertex_count == 0 {
                        return None;
                    }
                    let center = sim
                        .deformed
                        .get(idx)
                        .and_then(|d| {
                            if d.positions.is_empty() {
                                None
                            } else {
                                let sum = d.positions.iter().copied().fold(Vec3::ZERO, |a, b| a + b);
                                Some(sum / d.positions.len() as f32)
                            }
                        })
                        .unwrap_or(Vec3::ZERO);
                    Some((idx, (center - eye).length_squared()))
                })
                .collect();
            blend_order.sort_by(|a, b| b.1.total_cmp(&a.1));

            rpass.set_bind_group(0, &self.scene_bg, &[]);
            for (idx, _) in blend_order {
                let sm = &self.gpu_submeshes[idx];
                let mat = &self.gpu_materials[sm.material_index];
                rpass.set_pipeline(if mat.double_sided || mat.is_cornea_catchlight {
                    &self.pipe_alpha_blend_double
                } else {
                    &self.pipe_alpha_blend_cull
                });
                rpass.set_bind_group(1, &mat.bind_group, &[]);
                rpass.set_vertex_buffer(0, sm.dyn_buffer.slice(..));
                rpass.set_vertex_buffer(1, sm.static_buffer.slice(..));
                rpass.draw(0..sm.vertex_count, 0..1);
            }

            // 4b. Phase 2 Translucent Dynamic Surfaces (Chantilly Lace + Beer-Lambert Nylon Stockings)
            for (dsm, dmat) in &self.gpu_dynamic_meshes {
                if !dmat.is_alpha_blend || dsm.vertex_count == 0 {
                    continue;
                }
                rpass.set_pipeline(if dmat.double_sided {
                    &self.pipe_alpha_blend_double
                } else {
                    &self.pipe_alpha_blend_cull
                });
                rpass.set_bind_group(1, &dmat.bind_group, &[]);
                rpass.set_vertex_buffer(0, dsm.dyn_buffer.slice(..));
                rpass.set_vertex_buffer(1, dsm.static_buffer.slice(..));
                rpass.draw(0..dsm.vertex_count, 0..1);
            }

            // 5. Always-on-top Pro Overlay Lines (Bones / Soft-Tissue Nodes / Cascadeur CoM & Fulcrum)
            if total_line_verts > grid_count {
                rpass.set_pipeline(&self.pipe_lines_overlay);
                rpass.set_bind_group(0, &self.line_bg, &[]);
                rpass.set_vertex_buffer(0, self.line_vb.slice(..));
                rpass.draw(grid_count as u32..total_line_verts as u32, 0..1);
            }
        }

        queue.submit(std::iter::once(encoder.finish()));
    }

    /// Renders one frame and reads back the resolved RGBA8 pixel buffer cleanly (used by M-09 same-coordinate A/B verification).
    pub fn render_to_rgba(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &OrbitCamera,
        doc: &ForgeDocument,
        sim: &SimulationEngine,
    ) -> Result<Vec<u8>, RenderError> {
        self.render_frame(device, queue, camera, doc, sim);
        self.read_resolve_rgba(device, queue)
    }

    /// Reads back the resolved RGBA8 viewport texture into a tightly packed `w * h * 4` buffer.
    pub fn read_resolve_rgba(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<u8>, RenderError> {
        let w = self.targets.width;
        let h = self.targets.height;
        let unpadded_bpr = w * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;
        let buf_size = (padded_bpr * h) as u64;

        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("forge_png_readback"),
            size: buf_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("forge_readback_enc"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.targets.resolve_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(std::iter::once(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx.recv()
            .map_err(|e| RenderError::Readback(e.to_string()))?
            .map_err(|e| RenderError::Readback(format!("{e:?}")))?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|e| RenderError::Readback(format!("{e:?}")))?;
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for row in 0..h as usize {
            let start = row * padded_bpr as usize;
            rgba.extend_from_slice(&mapped[start..start + unpadded_bpr as usize]);
        }
        drop(mapped);
        staging.unmap();
        Ok(rgba)
    }

    /// Reads back the resolved RGBA8 viewport texture and writes a crisp PNG to disk.
    pub fn save_resolve_to_png(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        path: &Path,
    ) -> Result<(), RenderError> {
        self.save_resolve_to_png_with_legend(device, queue, path, ShadingMode::StandardPbr)
    }

    /// Reads back the resolved RGBA8 viewport texture, optionally burning a pixel-exact
    /// calibrated 0–32 mm (+ >32 mm overflow) colorbar legend when in `FemHeatmap` mode.
    pub fn save_resolve_to_png_with_legend(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        path: &Path,
        shading_mode: ShadingMode,
    ) -> Result<(), RenderError> {
        let w = self.targets.width;
        let h = self.targets.height;
        let mut rgba = self.read_resolve_rgba(device, queue)?;

        if shading_mode == ShadingMode::FemHeatmap && w >= 320 && h >= 280 {
            burn_fem_colorbar_legend(&mut rgba, w, h);
        }

        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = std::fs::create_dir_all(parent);
        }
        image::save_buffer(path, &rgba, w, h, image::ColorType::Rgba8)?;
        Ok(())
    }
}

/// Burns a pixel-exact calibrated 0–32 mm (+ >32 mm overflow) legend matching `character.wgsl::fem_colormap_srgb`.
fn burn_fem_colorbar_legend(rgba: &mut [u8], w: u32, h: u32) {
    let box_w = 144u32;
    let box_h = 278u32;
    let bx = w.saturating_sub(box_w + 20);
    let by = 20u32;

    let mut blend_px = |x: u32, y: u32, c: [u8; 4]| {
        if x >= w || y >= h {
            return;
        }
        let idx = ((y * w + x) * 4) as usize;
        let a = c[3] as f32 / 255.0;
        for ch in 0..3 {
            let dst = rgba[idx + ch] as f32;
            rgba[idx + ch] = (dst * (1.0 - a) + c[ch] as f32 * a).round() as u8;
        }
        rgba[idx + 3] = 255;
    };

    // Panel backdrop + crisp 1px border
    for y in by..(by + box_h).min(h) {
        for x in bx..(bx + box_w).min(w) {
            let border = x == bx || x + 1 == bx + box_w || y == by || y + 1 == by + box_h;
            blend_px(
                x,
                y,
                if border {
                    [78, 92, 118, 255]
                } else {
                    [14, 18, 26, 224]
                },
            );
        }
    }

    // Smooth continuous colorbar matching `character.wgsl::fem_colormap_srgb`:
    // Top 22px = >32mm overflow magenta (242,41,199), next 192px = exact 32..0mm gradient!
    let bar_x = bx + 14;
    let bar_w = 22u32;
    let ov_top = by + 30;
    let ov_h = 20u32;
    let grad_top = ov_top + ov_h + 14;
    let grad_h = 192u32;

    for y in ov_top..(ov_top + ov_h) {
        for x in bar_x..(bar_x + bar_w) {
            blend_px(x, y, [242, 41, 199, 255]);
        }
    }
    // L-03: Exact floating-point colormap stops matching `character.wgsl::fem_colormap_srgb` bit-for-bit!
    let stops: [[f32; 3]; 5] = [
        [0.10, 0.24, 0.58], // 0 mm
        [0.07, 0.64, 0.78], // 8 mm
        [0.24, 0.80, 0.38], // 16 mm
        [0.96, 0.84, 0.16], // 24 mm
        [0.94, 0.22, 0.14], // 32 mm
    ];
    for dy in 0..grad_h {
        let u = 1.0 - (dy as f32 / (grad_h - 1) as f32); // 1.0 at top (32mm) -> 0.0 at bottom (0mm)
        let seg = (u * 4.0).clamp(0.0, 3.9999);
        let idx = seg as usize;
        let frac = seg - idx as f32;
        let r = ((stops[idx][0] + (stops[idx + 1][0] - stops[idx][0]) * frac) * 255.0).round() as u8;
        let g = ((stops[idx][1] + (stops[idx + 1][1] - stops[idx][1]) * frac) * 255.0).round() as u8;
        let b = ((stops[idx][2] + (stops[idx + 1][2] - stops[idx][2]) * frac) * 255.0).round() as u8;
        for x in bar_x..(bar_x + bar_w) {
            blend_px(x, grad_top + dy, [r, g, b, 255]);
        }
    }

    // Crisp 5x7 pixel bitmap text helper (digits, '>', 'm', 'M', 'D', 'I', 'S', 'P', ' ')
    let draw_str = |buf: &mut [u8], sx: u32, sy: u32, s: &str, col: [u8; 3]| {
        let mut cx = sx;
        for ch in s.chars() {
            let glyph: [u8; 7] = match ch {
                '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
                '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
                '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
                '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
                '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
                '6' => [0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110],
                '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
                '>' => [0b10000, 0b01000, 0b00100, 0b00010, 0b00100, 0b01000, 0b10000],
                'm' => [0b00000, 0b00000, 0b11010, 0b10101, 0b10101, 0b10101, 0b10101],
                'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
                'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
                'S' => [0b01111, 0b10000, 0b01110, 0b00001, 0b00001, 0b10001, 0b01110],
                'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
                '(' => [0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010],
                ')' => [0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000],
                _ => [0; 7],
            };
            for (row_i, bits) in glyph.iter().enumerate() {
                for col_i in 0..5 {
                    if (bits >> (4 - col_i)) & 1 == 1 {
                        for sy2 in 0..2 {
                            for sx2 in 0..2 {
                                let px = cx + col_i * 2 + sx2;
                                let py = sy + row_i as u32 * 2 + sy2;
                                if px < w && py < h {
                                    let idx = ((py * w + px) * 4) as usize;
                                    buf[idx] = col[0];
                                    buf[idx + 1] = col[1];
                                    buf[idx + 2] = col[2];
                                    buf[idx + 3] = 255;
                                }
                            }
                        }
                    }
                }
            }
            cx += 12;
        }
    };

    draw_str(rgba, bx + 14, by + 8, "DISP (mm)", [230, 236, 248]);
    draw_str(rgba, bar_x + bar_w + 10, ov_top + 4, ">32mm", [248, 128, 224]);
    let ticks = [
        (0.0f32, "32mm"),
        (0.25, "24mm"),
        (0.50, "16mm"),
        (0.75, "8mm"),
        (1.00, "0mm"),
    ];
    for (frac, label) in ticks {
        let ty = grad_top + (frac * (grad_h - 1) as f32).round() as u32;
        for tx in (bar_x + bar_w)..(bar_x + bar_w + 6) {
            if tx < w && ty < h {
                let idx = ((ty * w + tx) * 4) as usize;
                rgba[idx] = 200;
                rgba[idx + 1] = 212;
                rgba[idx + 2] = 230;
                rgba[idx + 3] = 255;
            }
        }
        draw_str(
            rgba,
            bar_x + bar_w + 10,
            ty.saturating_sub(6),
            label,
            [228, 235, 248],
        );
    }
}

/// Creates a standalone headless GPU `wgpu` Device & Queue (for `--proof` and `--mcp-stdio`).
pub fn create_headless_gpu() -> Result<(wgpu::Device, wgpu::Queue, String, String), RenderError> {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .map_err(|_| RenderError::NoAdapter)?;
        let info = adapter.get_info();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("forge_headless_device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
            })
            .await
            .map_err(|e| RenderError::Device(e.to_string()))?;
        Ok((device, queue, info.name, format!("{:?}", info.backend)))
    })
}

fn sample_actor_skin_linear(actor: &ForgeActor) -> [f32; 3] {
    let srgb_to_lin = |c: f32| -> f32 {
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    for pref_role in [forge_assets::SurfaceRole::Skin, forge_assets::SurfaceRole::Face] {
        for mat in &actor.materials {
            if mat.surface_role != pref_role {
                continue;
            }
            if let Some(tex) = &mat.albedo_tex {
                let mut sum = [0.0f64; 3];
                let mut cnt = 0u64;
                for px in tex.rgba8.chunks_exact(4).step_by(17) {
                    if px[3] < 200 {
                        continue;
                    }
                    let r = px[0] as f32 / 255.0;
                    let g = px[1] as f32 / 255.0;
                    let b = px[2] as f32 / 255.0;
                    let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                    if luma > 0.42 && r >= g * 0.98 && g >= b * 0.85 {
                        sum[0] += srgb_to_lin(r) as f64;
                        sum[1] += srgb_to_lin(g) as f64;
                        sum[2] += srgb_to_lin(b) as f64;
                        cnt += 1;
                    }
                }
                if cnt >= 32 {
                    return [
                        (sum[0] / cnt as f64) as f32,
                        (sum[1] / cnt as f64) as f32,
                        (sum[2] / cnt as f64) as f32,
                    ];
                }
            }
        }
    }
    [0.84, 0.62, 0.54]
}

fn build_expanded_vertices(
    actor_opt: Option<&ForgeActor>,
    sm: &SubMesh,
    positions: &[Vec3],
    normals: &[Vec3],
    l_leg_bones: &std::collections::HashSet<usize>,
    r_leg_bones: &std::collections::HashSet<usize>,
) -> (Vec<DynamicVertex>, Vec<StaticVertex>, Vec<u32>) {
    let barys = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut out_dyn = Vec::with_capacity(sm.indices.len());
    let mut out_static = Vec::with_capacity(sm.indices.len());
    let mut valid_indices = Vec::with_capacity(sm.indices.len());
    // H4-01 + L5-01: Strictly bounds-checked per-triangle expansion returning exact 1:1 filtered indices!
    for tri in sm.indices.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        let valid = |i: usize| {
            i < positions.len()
                && i < normals.len()
                && i < sm.base_tangents.len()
                && i < sm.uvs.len()
        };
        if !valid(i0) || !valid(i1) || !valid(i2) {
            continue;
        }
        let mut tri_lids = [0.0f32; 3];
        let mut tri_luvs = [[-1.0f32, -1.0]; 3];
        for (k, i) in [i0, i1, i2].into_iter().enumerate() {
            let lid = if i < sm.skin_joints.len() && i < sm.skin_weights.len() {
                vertex_leg_id(sm.skin_joints[i], sm.skin_weights[i], l_leg_bones, r_leg_bones)
            } else {
                0.0
            };
            tri_lids[k] = lid;
            if let Some(actor) = actor_opt
                && lid > 0.5
            {
                tri_luvs[k] = compute_rest_leg_uv(actor, lid, positions[i]);
            }
        }
        // Prevent cylindrical back-of-leg UV wrap seam interpolation across a single triangle
        if tri_luvs[0][1] >= 0.0 && tri_luvs[1][1] >= 0.0 && tri_luvs[2][1] >= 0.0 {
            let u_min = tri_luvs[0][0].min(tri_luvs[1][0]).min(tri_luvs[2][0]);
            let u_max = tri_luvs[0][0].max(tri_luvs[1][0]).max(tri_luvs[2][0]);
            if u_max - u_min > 0.25 {
                let is_right = tri_lids[0] > 1.5;
                let seam_edge = if is_right { 0.998 } else { 0.498 };
                let low_mid = if is_right { 0.75 } else { 0.25 };
                for uv in &mut tri_luvs {
                    if uv[0] < low_mid {
                        uv[0] = seam_edge;
                    }
                }
            }
        }
        for (k, i) in [i0, i1, i2].into_iter().enumerate() {
            let color = sm
                .base_colors
                .get(i)
                .copied()
                .unwrap_or([1.0, 1.0, 1.0, 1.0]);
            out_dyn.push(DynamicVertex {
                pos: positions[i].to_array(),
                normal: normals[i].to_array(),
                tangent: sm.base_tangents[i].to_array(),
            });
            out_static.push(StaticVertex {
                uv: sm.uvs[i].to_array(),
                bary: barys[k],
                color,
                leg_id: tri_lids[k],
                leg_uv: tri_luvs[k],
            });
            valid_indices.push(i as u32);
        }
    }
    (out_dyn, out_static, valid_indices)
}

fn build_dynamic_expanded_vertices(
    surf: &DynamicRenderSurface,
) -> (Vec<DynamicVertex>, Vec<StaticVertex>) {
    let barys = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut out_dyn = Vec::with_capacity(surf.indices.len());
    let mut out_static = Vec::with_capacity(surf.indices.len());
    for tri in surf.indices.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        let valid = |i: usize| {
            i < surf.positions.len()
                && i < surf.normals.len()
                && i < surf.tangents.len()
                && i < surf.uvs.len()
        };
        if !valid(i0) || !valid(i1) || !valid(i2) {
            continue;
        }
        for (k, i) in [i0, i1, i2].into_iter().enumerate() {
            out_dyn.push(DynamicVertex {
                pos: surf.positions[i].to_array(),
                normal: surf.normals[i].to_array(),
                tangent: surf.tangents[i].to_array(),
            });
            out_static.push(StaticVertex {
                uv: surf.uvs[i].to_array(),
                bary: barys[k],
                color: [1.0, 1.0, 1.0, 1.0],
                leg_id: surf.leg_id,
                leg_uv: [-1.0, -1.0],
            });
        }
    }
    (out_dyn, out_static)
}

fn create_1x1_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    rgba: [u8; 4],
    is_srgb: bool,
) -> wgpu::Texture {
    let format = if is_srgb {
        wgpu::TextureFormat::Rgba8UnormSrgb
    } else {
        wgpu::TextureFormat::Rgba8Unorm
    };
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("fallback_1x1"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    tex
}

fn upload_decoded_tex(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    t: &DecodedTexture,
) -> wgpu::Texture {
    let format = if t.is_srgb {
        wgpu::TextureFormat::Rgba8UnormSrgb
    } else {
        wgpu::TextureFormat::Rgba8Unorm
    };
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("actor_tex"),
        size: wgpu::Extent3d {
            width: t.width,
            height: t.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &t.rgba8,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(t.width * 4),
            rows_per_image: Some(t.height),
        },
        wgpu::Extent3d {
            width: t.width,
            height: t.height,
            depth_or_array_layers: 1,
        },
    );
    tex
}

#[allow(clippy::type_complexity)]
fn lighting_params(
    preset: LightingPreset,
    mode: ShadingMode,
) -> (
    [f32; 4],
    [f32; 4],
    [f32; 4],
    [f32; 4],
    [f32; 4],
    [f32; 4],
    [f32; 3],
    [f64; 3],
) {
    let bg = match mode {
        ShadingMode::FemHeatmap => [0.06, 0.08, 0.12],
        ShadingMode::Wireframe => [0.07, 0.08, 0.10],
        ShadingMode::SolidClay => [0.11, 0.12, 0.14],
        ShadingMode::EndfieldNpr => [0.14, 0.145, 0.16],
        ShadingMode::SilverPalace => [0.165, 0.18, 0.215],
        _ => [0.09, 0.105, 0.135],
    };
    match preset {
        LightingPreset::Studio3Point => (
            [0.45, 0.72, 0.55, 0.0],
            [1.0, 0.96, 0.92, 1.35],
            [-0.75, 0.35, 0.45, 0.0],
            [0.68, 0.80, 1.0, 0.48],
            [-0.35, 0.55, -0.78, 0.0],
            [1.0, 0.78, 0.58, 0.65],
            [0.24, 0.25, 0.29],
            bg,
        ),
        LightingPreset::RimDramatic => (
            [0.30, 0.62, 0.72, 0.0],
            [1.0, 0.90, 0.82, 1.45],
            [-0.80, 0.20, 0.30, 0.0],
            [0.42, 0.60, 0.95, 0.32],
            [-0.15, 0.50, -0.85, 0.0],
            [1.0, 0.65, 0.42, 1.20],
            [0.14, 0.15, 0.20],
            bg,
        ),
        LightingPreset::SoftDaylight => (
            [0.35, 0.85, 0.40, 0.0],
            [1.0, 0.99, 0.96, 1.25],
            [-0.55, 0.55, 0.55, 0.0],
            [0.82, 0.89, 1.0, 0.62],
            [0.10, 0.45, -0.88, 0.0],
            [0.92, 0.95, 1.0, 0.45],
            [0.34, 0.36, 0.40],
            bg,
        ),
        LightingPreset::LabNeutral => (
            [0.25, 0.75, 0.62, 0.0],
            [1.0, 1.0, 1.0, 1.20],
            [-0.60, 0.45, 0.55, 0.0],
            [0.95, 0.96, 1.0, 0.55],
            [0.0, 0.45, -0.90, 0.0],
            [0.95, 0.97, 1.0, 0.40],
            [0.30, 0.31, 0.33],
            bg,
        ),
    }
}

fn push_line(out: &mut Vec<LineVertex>, a: Vec3, b: Vec3, color: [f32; 4]) {
    out.push(LineVertex {
        pos: a.to_array(),
        color,
    });
    out.push(LineVertex {
        pos: b.to_array(),
        color,
    });
}

fn push_studio_grid(out: &mut Vec<LineVertex>) {
    let half = 4.0f32;
    let step = 0.25f32;
    let count = (half / step) as i32;
    for i in -count..=count {
        let p = i as f32 * step;
        let is_major = i % 4 == 0;
        let col_x = if i == 0 {
            [0.85, 0.24, 0.28, 0.85]
        } else if is_major {
            [0.34, 0.39, 0.46, 0.55]
        } else {
            [0.22, 0.25, 0.30, 0.28]
        };
        let col_z = if i == 0 {
            [0.24, 0.52, 0.90, 0.85]
        } else if is_major {
            [0.34, 0.39, 0.46, 0.55]
        } else {
            [0.22, 0.25, 0.30, 0.28]
        };
        push_line(out, Vec3::new(-half, 0.0, p), Vec3::new(half, 0.0, p), col_x);
        push_line(out, Vec3::new(p, 0.0, -half), Vec3::new(p, 0.0, half), col_z);
    }
}

fn push_skeleton_lines(out: &mut Vec<LineVertex>, sim: &SimulationEngine) {
    let col_bone = [0.95, 0.78, 0.28, 0.85];
    let col_soft = [0.98, 0.32, 0.58, 0.95];
    for (bi, b) in sim.actor.skeleton.bones.iter().enumerate() {
        if !b.is_skinned {
            continue;
        }
        if let Some(pi) = b.parent {
            let p0 = sim.pose.world_pos(pi);
            let p1 = sim.pose.world_pos(bi);
            if p0.distance(p1) > 0.002 && p0.distance(p1) < 0.85 {
                let is_soft = b.name.contains("Breast")
                    || b.name.starts_with("JIG_")
                    || b.name.contains("Fat");
                push_line(out, p0, p1, if is_soft { col_soft } else { col_bone });
            }
        }
    }
}

fn push_soft_node_markers(out: &mut Vec<LineVertex>, sim: &SimulationEngine) {
    let r = 0.018f32;
    for n in &sim.soft_tissue.nodes {
        let p = n.sim_pos;
        let hot = (n.current_disp_mm / 20.0).clamp(0.0, 1.0);
        let col = [0.2 + 0.8 * hot, 0.95 - 0.65 * hot, 0.35 * (1.0 - hot), 1.0];
        push_line(out, p - Vec3::X * r, p + Vec3::X * r, col);
        push_line(out, p - Vec3::Y * r, p + Vec3::Y * r, col);
        push_line(out, p - Vec3::Z * r, p + Vec3::Z * r, col);
        if n.sim_vel.length() > 0.05 {
            push_line(out, p, p + n.sim_vel * 0.06, [1.0, 0.35, 0.15, 0.95]);
        }
    }
}

fn push_com_fulcrum_overlay(out: &mut Vec<LineVertex>, sim: &SimulationEngine) {
    let bm = &sim.motion_ik.biomech;
    let com_col = if bm.com_in_support {
        [0.18, 0.96, 0.54, 1.0]
    } else {
        [0.98, 0.25, 0.25, 1.0]
    };
    let r = 0.045f32;
    // 3D CoM octahedron + vertical plumb line to ground
    push_line(out, bm.com_world - Vec3::X * r, bm.com_world + Vec3::X * r, com_col);
    push_line(out, bm.com_world - Vec3::Y * r, bm.com_world + Vec3::Y * r, com_col);
    push_line(out, bm.com_world - Vec3::Z * r, bm.com_world + Vec3::Z * r, com_col);
    push_line(out, bm.com_world, bm.com_ground, com_col);

    // Ground support polygon (Fulcrum)
    let n = bm.support_polygon.len();
    if n >= 3 {
        let poly_col = [0.22, 0.84, 1.0, 0.92];
        for i in 0..n {
            push_line(
                out,
                bm.support_polygon[i],
                bm.support_polygon[(i + 1) % n],
                poly_col,
            );
        }
    }
}

fn push_phase2_gizmos(out: &mut Vec<LineVertex>, doc: &ForgeDocument, sim: &SimulationEngine) {
    // 1. HairWind 3D arrow indicator when HairWind [T] tool is active
    if doc.viewport.active_tool == ViewportTool::HairWind && doc.hair.enabled {
        let dir = Vec3::from(doc.hair.wind_dir)
            .try_normalize()
            .unwrap_or(Vec3::X);
        let len = (0.18 + doc.hair.wind_strength * 0.12).clamp(0.18, 0.65);
        let origin = Vec3::new(-0.45, 1.48, 0.0);
        let tip = origin + dir * len;
        let col = [0.32, 0.86, 1.0, 0.95];
        push_line(out, origin, tip, col);
        let side = dir.cross(Vec3::Y).try_normalize().unwrap_or(Vec3::Z);
        push_line(out, tip, tip - dir * 0.06 + side * 0.035, col);
        push_line(out, tip, tip - dir * 0.06 - side * 0.035, col);
    }

    // 2. Active ClothPin [R] pull vector marker
    if let Some((cur_p, target_p)) = sim.silk_cloth.active_pin_world() {
        let col = [1.0, 0.78, 0.22, 0.95];
        let r = 0.018f32;
        push_line(out, cur_p, target_p, col);
        push_line(out, target_p - Vec3::X * r, target_p + Vec3::X * r, col);
        push_line(out, target_p - Vec3::Y * r, target_p + Vec3::Y * r, col);
        push_line(out, target_p - Vec3::Z * r, target_p + Vec3::Z * r, col);
    }

    // 3. Active SkinDent [E] contact ring
    let sd = &sim.nylon_snag.skin_dent;
    if sd.current_depth_m > 0.0005 && doc.viewport.active_tool == ViewportTool::SkinDent {
        let n = sd.normal.try_normalize().unwrap_or(Vec3::Z);
        let ref_v = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        let u = n.cross(ref_v).normalize_or_zero();
        let v = n.cross(u).normalize_or_zero();
        let segs = 16usize;
        let col = [1.0, 0.36, 0.62, 0.92];
        for i in 0..segs {
            let a0 = (i as f32 / segs as f32) * std::f32::consts::TAU;
            let a1 = ((i + 1) as f32 / segs as f32) * std::f32::consts::TAU;
            let p0 = sd.world_pos + (u * a0.cos() + v * a0.sin()) * sd.radius_m + n * 0.003;
            let p1 = sd.world_pos + (u * a1.cos() + v * a1.sin()) * sd.radius_m + n * 0.003;
            push_line(out, p0, p1, col);
        }
    }
}

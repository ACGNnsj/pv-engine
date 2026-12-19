use anyhow::Context;
use std::collections::HashMap;
use std::num::NonZeroU64;
use std::sync::mpsc;
use crate::spec;
use crate::uniforms::{frame_bytes, layer_bytes, FrameUniforms, LayerUniforms};

const INITIAL_LAYER_SLOTS: u32 = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlendMode {
    Normal,
    Add,
    Screen,
    Multiply,
    Replace, // 后处理 / Tonemap 直接覆写，不做混合
}

impl BlendMode {
    pub fn from_str(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "add" | "additive" => Self::Add,
            "screen" => Self::Screen,
            "multiply" | "mul" => Self::Multiply,
            "replace" => Self::Replace,
            _ => Self::Normal,
        }
    }

    fn to_wgpu(self) -> Option<wgpu::BlendState> {
        let alpha = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
            operation: wgpu::BlendOperation::Add,
        };
        match self {
            Self::Replace => None,
            Self::Normal => Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha,
            }),
            Self::Add => Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha,
            }),
            Self::Screen => Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::OneMinusSrc,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha,
            }),
            Self::Multiply => Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::Dst,
                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha,
            }),
        }
    }
}

pub struct ReadTicket {
    slot: usize,
    submission: Option<wgpu::SubmissionIndex>,
    rx: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
}

pub struct Engine {
    pub device: wgpu::Device, pub queue: wgpu::Queue,
    pub width: u32, pub height: u32,
    pub frame_buf: wgpu::Buffer, pub frame_layout: wgpu::BindGroupLayout,
    pub frame_bg: wgpu::BindGroup,
    pub layer_layout: wgpu::BindGroupLayout,
    pub layer_buf: wgpu::Buffer,
    pub layer_stride: u32,
    pub layer_capacity: u32,
    pub layer_staging: Vec<u8>,
    pub sampler: wgpu::Sampler,
    #[allow(dead_code)] pub blank_tex: wgpu::Texture, pub blank_view: wgpu::TextureView,
    #[allow(dead_code)] pub hdr_a: wgpu::Texture, #[allow(dead_code)] pub hdr_b: wgpu::Texture, pub out_tex: wgpu::Texture,
    pub hdr_a_view: wgpu::TextureView, pub hdr_b_view: wgpu::TextureView, pub out_view: wgpu::TextureView,
    pub blank_bg: wgpu::BindGroup, pub hdr_a_bg: wgpu::BindGroup, pub hdr_b_bg: wgpu::BindGroup,
    pub tex_bg_cache: HashMap<String, wgpu::BindGroup>,
    pub tonemap_pipeline: wgpu::RenderPipeline,
    pub pipeline_cache: HashMap<(String, BlendMode), wgpu::RenderPipeline>,
    pub common_prefix: String, pub shader_dir: String,
    pub read_bufs: [wgpu::Buffer; 2], pub padded_row: u32,
    pub particles: crate::particles::ParticleSystem,
}

pub fn make_buffer(device: &wgpu::Device, size: u64, uniform: bool) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pv-buffer"), size,
        usage: if uniform { wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST } else { wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC },
        mapped_at_creation: false })
}

fn make_tex(device: &wgpu::Device, w: u32, h: u32, format: wgpu::TextureFormat, usage: wgpu::TextureUsages) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("pv-tex"), size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format, usage, view_formats: &[], texture_binding_view_dimension: None })
}

pub fn upload_texture(device: &wgpu::Device, queue: &wgpu::Queue, path: &str) -> anyhow::Result<(wgpu::TextureView, f32)> {
    let img = image::open(path).with_context(|| format!("open image {path}"))?;
    let (w, h) = (img.width(), img.height());
    let rgba = img.to_rgba8();
    let tex = make_tex(device, w, h, wgpu::TextureFormat::Rgba8UnormSrgb, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
    queue.write_texture(wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All }, rgba.as_raw(), wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) }, wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 });
    Ok((tex.create_view(&wgpu::TextureViewDescriptor::default()), w as f32 / h.max(1) as f32))
}

fn make_layer_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    layer_buf: &wgpu::Buffer,
    stride: u32,
    view: &wgpu::TextureView,
    label: &str,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: layer_buf,
                    offset: 0,
                    size: NonZeroU64::new(stride as u64),
                }),
            },
        ],
    })
}

pub fn init(width: u32, height: u32, shader_dir: &str) -> anyhow::Result<Engine> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false, compatible_surface: None, apply_limit_buckets: false,
    })).context("request_adapter failed")?;
    let info = adapter.get_info();
    eprintln!("[pv-engine] adapter: {} ({:?})", info.name, info.backend);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("pv-device"), required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        default_queue: wgpu::QueueDescriptor { label: Some("pv-queue"), ..Default::default() },
        experimental_features: Default::default(), memory_hints: wgpu::MemoryHints::Performance, trace: wgpu::Trace::Off,
    })).context("request_device failed")?;
    let frame_buf = make_buffer(&device, 256, true);

    let uni = |binding: u32, vis: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
        binding, visibility: vis,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None };
    let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("pv-frame-layout"), entries: &[uni(0, wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE)] });
    let layer_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("pv-layer-layout"), entries: &[
            wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
            wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: None }, count: None } ] });
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor { label: Some("pv-sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge, address_mode_v: wgpu::AddressMode::ClampToEdge, address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, mipmap_filter: wgpu::MipmapFilterMode::Linear, ..Default::default() });
    let blank_tex = make_tex(&device, 1, 1, wgpu::TextureFormat::Rgba8UnormSrgb, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
    queue.write_texture(wgpu::TexelCopyTextureInfo { texture: &blank_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All }, &[0, 0, 0, 0], wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4), rows_per_image: Some(1) }, wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 });
    let blank_view = blank_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let hdr_usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
    let hdr_a = make_tex(&device, width, height, wgpu::TextureFormat::Rgba16Float, hdr_usage);
    let hdr_b = make_tex(&device, width, height, wgpu::TextureFormat::Rgba16Float, hdr_usage);
    let out_tex = make_tex(&device, width, height, wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC);
    let hdr_a_view = hdr_a.create_view(&wgpu::TextureViewDescriptor::default());
    let hdr_b_view = hdr_b.create_view(&wgpu::TextureViewDescriptor::default());
    let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let layer_stride = device.limits().min_uniform_buffer_offset_alignment.max(256);
    let layer_capacity = INITIAL_LAYER_SLOTS;
    let layer_buf = make_buffer(&device, layer_stride as u64 * layer_capacity as u64, true);
    let blank_bg = make_layer_bg(&device, &layer_layout, &sampler, &layer_buf, layer_stride, &blank_view, "pv-blank-bg");
    let hdr_a_bg = make_layer_bg(&device, &layer_layout, &sampler, &layer_buf, layer_stride, &hdr_a_view, "pv-hdra-bg");
    let hdr_b_bg = make_layer_bg(&device, &layer_layout, &sampler, &layer_buf, layer_stride, &hdr_b_view, "pv-hdrb-bg");

    let common_prefix = std::fs::read_to_string(format!("{shader_dir}/common.wgsl")).context("read common.wgsl")?;
    let tonemap_src = std::fs::read_to_string(format!("{shader_dir}/output_tonemap.wgsl")).context("read output_tonemap.wgsl")?;
    let tonemap_pipeline = build_pipeline(&device, &frame_layout, &layer_layout, &common_prefix, &tonemap_src, "tonemap", wgpu::TextureFormat::Rgba8Unorm, BlendMode::Replace)?;
    let frame_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("pv-frame-bg"), layout: &frame_layout,
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: frame_buf.as_entire_binding() }] });
    let particles = crate::particles::ParticleSystem::new(&device, &frame_layout, shader_dir)?;
    let unpadded = width * 4;
    let padded_row = unpadded.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let read_size = padded_row as u64 * height as u64;
    let make_read_buf = |label: &str| device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label), size: read_size, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
    let read_bufs = [make_read_buf("pv-read-0"), make_read_buf("pv-read-1")];
    Ok(Engine { device, queue, width, height, frame_buf, frame_layout, frame_bg, layer_layout, layer_buf, layer_stride, layer_capacity,
        layer_staging: Vec::new(), sampler, blank_tex, blank_view, hdr_a, hdr_b, out_tex, hdr_a_view, hdr_b_view, out_view,
        blank_bg, hdr_a_bg, hdr_b_bg, tex_bg_cache: HashMap::new(), tonemap_pipeline, pipeline_cache: HashMap::new(),
        common_prefix, shader_dir: shader_dir.to_string(), read_bufs, padded_row, particles })
}

pub fn compile_shader_safe(device: &wgpu::Device, label: &str, source: &str) -> Result<wgpu::ShaderModule, String> {
    let _guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(source.into()) });
    if let Some(err) = pollster::block_on(_guard.pop()) { return Err(format!("WGSL Error in {label}: {err}")); }
    Ok(module)
}

pub fn build_pipeline(device: &wgpu::Device, fl: &wgpu::BindGroupLayout, ll: &wgpu::BindGroupLayout, common: &str, body: &str, label: &str, format: wgpu::TextureFormat, blend_mode: BlendMode) -> anyhow::Result<wgpu::RenderPipeline> {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: &[Some(fl), Some(ll)], immediate_size: 0 });
    let module = compile_shader_safe(device, label, &format!("{common}\n{body}")).map_err(|e| anyhow::anyhow!(e))?;
    let blend = blend_mode.to_wgpu();
    Ok(device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label), layout: Some(&layout),
        vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_main"), buffers: &[], compilation_options: Default::default() },
        fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs_main"), targets: &[Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL })], compilation_options: Default::default() }),
        primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, ..Default::default() },
        depth_stencil: None, multisample: wgpu::MultisampleState { count: 1, mask: !0, alpha_to_coverage_enabled: false }, multiview_mask: None, cache: None }))
}

impl Engine {
    pub fn canvas_aspect(&self) -> f32 {
        self.width as f32 / self.height.max(1) as f32
    }

    pub fn get_pipeline_with_blend(&mut self, shader_path: &str, blend: BlendMode) -> anyhow::Result<wgpu::RenderPipeline> {
        let key = (shader_path.to_string(), blend);
        if let Some(p) = self.pipeline_cache.get(&key) { return Ok(p.clone()); }
        let body = std::fs::read_to_string(format!("{}/{}", self.shader_dir, shader_path)).with_context(|| format!("read shader {shader_path}"))?;
        let p = build_pipeline(&self.device, &self.frame_layout, &self.layer_layout, &self.common_prefix, &body, shader_path, wgpu::TextureFormat::Rgba16Float, blend)?;
        self.pipeline_cache.insert(key, p.clone());
        Ok(p)
    }

    pub fn get_pipeline(&mut self, shader_path: &str) -> anyhow::Result<wgpu::RenderPipeline> {
        self.get_pipeline_with_blend(shader_path, BlendMode::Normal)
    }

    fn ensure_layer_capacity(&mut self, needed_slots: u32) {
        if needed_slots <= self.layer_capacity {
            return;
        }
        self.layer_capacity = needed_slots.next_power_of_two();
        self.layer_buf = make_buffer(&self.device, self.layer_stride as u64 * self.layer_capacity as u64, true);
        let blank_bg = make_layer_bg(&self.device, &self.layer_layout, &self.sampler, &self.layer_buf, self.layer_stride, &self.blank_view, "pv-blank-bg");
        let hdr_a_bg = make_layer_bg(&self.device, &self.layer_layout, &self.sampler, &self.layer_buf, self.layer_stride, &self.hdr_a_view, "pv-hdra-bg");
        let hdr_b_bg = make_layer_bg(&self.device, &self.layer_layout, &self.sampler, &self.layer_buf, self.layer_stride, &self.hdr_b_view, "pv-hdrb-bg");
        self.blank_bg = blank_bg;
        self.hdr_a_bg = hdr_a_bg;
        self.hdr_b_bg = hdr_b_bg;
        self.tex_bg_cache.clear();
    }

    fn push_layer_uniform(&mut self, lu: &LayerUniforms) -> u32 {
        let offset = self.layer_staging.len() as u32;
        let raw = layer_bytes(lu);
        self.layer_staging.extend_from_slice(&raw);
        let pad = self.layer_stride as usize - raw.len();
        self.layer_staging.resize(self.layer_staging.len() + pad, 0);
        offset
    }

    fn get_or_create_tex_bg(
        &mut self,
        tp: &str,
        tex_cache: &mut HashMap<String, (wgpu::TextureView, f32)>,
    ) -> anyhow::Result<f32> {
        if !tex_cache.contains_key(tp) {
            let (v, a) = upload_texture(&self.device, &self.queue, tp)?;
            tex_cache.insert(tp.to_string(), (v, a));
        }
        let (view, aspect) = tex_cache.get(tp).unwrap();
        let aspect = *aspect;
        if !self.tex_bg_cache.contains_key(tp) {
            let bg = make_layer_bg(&self.device, &self.layer_layout, &self.sampler, &self.layer_buf, self.layer_stride, view, "pv-tex-bg");
            self.tex_bg_cache.insert(tp.to_string(), bg);
        }
        Ok(aspect)
    }

    /// 编码并提交整帧渲染，将结果拷贝到 `read_bufs[slot]` 并立即挂起异步 map
    pub fn submit_shot(
        &mut self,
        shot: &spec::Shot,
        fu: &FrameUniforms,
        tex_cache: &mut HashMap<String, (wgpu::TextureView, f32)>,
        slot: usize,
    ) -> anyhow::Result<ReadTicket> {
        let active_fx = shot.post_effects.iter().filter(|fx| fx.enabled).count();
        let total_slots = (shot.layers.len() + active_fx + 1) as u32;
        self.ensure_layer_capacity(total_slots);
        self.layer_staging.clear();

        self.queue.write_buffer(&self.frame_buf, 0, &frame_bytes(fu));
        let canvas_aspect = self.canvas_aspect();

        // 1. 准备图层绘制列表 + 写入 staging
        let mut layer_draws: Vec<(wgpu::RenderPipeline, Option<String>, u32)> = Vec::with_capacity(shot.layers.len());
        for layer in &shot.layers {
            let shader = layer.shader.as_deref().unwrap_or("layer_blend.wgsl");
            let blend = BlendMode::from_str(&layer.blend);
            let pipeline = self.get_pipeline_with_blend(shader, blend)?;
            let (tex_key, aspect) = if let Some(tp) = &layer.texture {
                let a = self.get_or_create_tex_bg(tp, tex_cache)?;
                (Some(tp.clone()), a)
            } else {
                (None, canvas_aspect)
            };
            let lu = LayerUniforms::from_parts(
                layer.eval_pos(fu.shot_time),
                layer.eval_scale(fu.shot_time),
                layer.eval_rotation(fu.shot_time),
                layer.eval_opacity(fu.shot_time),
                layer.parallax,
                aspect,
                layer.eval_params(fu.shot_time),
            );
            let dyn_off = self.push_layer_uniform(&lu);
            layer_draws.push((pipeline, tex_key, dyn_off));
        }

        // 2. 准备后处理列表 + 写入 staging
        let mut fx_draws: Vec<(wgpu::RenderPipeline, u32)> = Vec::with_capacity(active_fx);
        for fx in &shot.post_effects {
            if !fx.enabled { continue; }
            let pipeline = self.get_pipeline_with_blend(&fx.shader, BlendMode::Replace)?;
            let lu = LayerUniforms::from_parts([0.0, 0.0], [1.0, 1.0], 0.0, 1.0, 1.0, canvas_aspect, fx.eval_params(fu.shot_time));
            let dyn_off = self.push_layer_uniform(&lu);
            fx_draws.push((pipeline, dyn_off));
        }

        // 3. Tonemap uniform
        let tonemap_off = self.push_layer_uniform(&LayerUniforms::from_parts(
            [0.0, 0.0], [1.0, 1.0], 0.0, 1.0, 1.0, canvas_aspect, [0.0; 4],
        ));

        // 整帧 LayerUniforms 一次性上传到 GPU
        self.queue.write_buffer(&self.layer_buf, 0, &self.layer_staging);

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pv-enc") });

        // Pass 1: 合并图层渲染
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pv-layers"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.hdr_a_view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            for (pipeline, tex_key, dyn_off) in &layer_draws {
                let bg = match tex_key {
                    Some(k) => self.tex_bg_cache.get(k).unwrap(),
                    None => &self.blank_bg,
                };
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &self.frame_bg, &[]);
                pass.set_bind_group(1, bg, &[*dyn_off]);
                pass.draw(0..6, 0..1);
            }
        }

        // Pass 2: GPU 粒子
        if let Some(p_cfg) = &shot.particles {
            let Engine { particles, device, queue, frame_bg, hdr_a_view, .. } = self;
            particles.step_and_draw(device, queue, &mut enc, frame_bg, hdr_a_view, &shot.id, p_cfg, fu.shot_time, fu.dt);
        }

        // Pass 3: 后处理乒乓（复用预建 hdr_a_bg / hdr_b_bg，零 BindGroup 分配）
        let mut src_is_a = true;
        for (pipeline, dyn_off) in &fx_draws {
            let (src_bg, dst_view) = if src_is_a {
                (&self.hdr_a_bg, &self.hdr_b_view)
            } else {
                (&self.hdr_b_bg, &self.hdr_a_view)
            };
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pv-fx"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: dst_view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &self.frame_bg, &[]);
            pass.set_bind_group(1, src_bg, &[*dyn_off]);
            pass.draw(0..3, 0..1);
            drop(pass);
            src_is_a = !src_is_a;
        }

        // Pass 4: Tonemap
        let final_bg = if src_is_a { &self.hdr_a_bg } else { &self.hdr_b_bg };
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pv-tonemap"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.out_view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.tonemap_pipeline);
            pass.set_bind_group(0, &self.frame_bg, &[]);
            pass.set_bind_group(1, final_bg, &[tonemap_off]);
            pass.draw(0..3, 0..1);
        }

        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &self.out_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.read_bufs[slot],
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(self.padded_row), rows_per_image: Some(self.height) },
            },
            wgpu::Extent3d { width: self.width, height: self.height, depth_or_array_layers: 1 },
        );
        let submission = self.queue.submit(Some(enc.finish()));

        // 提交后立刻发起异步 map，不阻塞 CPU
        let (tx, rx) = mpsc::channel();
        self.read_bufs[slot].slice(..).map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        Ok(ReadTicket { slot, submission, rx })
    }

    /// 回收已完成的回读槽位并写入可复用的 `dst` 缓冲
    pub fn collect_readback(&self, ticket: ReadTicket, dst: &mut Vec<u8>) -> anyhow::Result<()> {
        match ticket.submission {
            Some(idx) => { self.device.poll(wgpu::PollType::Wait { submission_index: Some(idx), timeout: None })?; }
            None => { self.device.poll(wgpu::PollType::wait_indefinitely())?; }
        }
        ticket.rx.recv().map_err(|_| anyhow::anyhow!("map channel closed"))??;
        let slice = self.read_bufs[ticket.slot].slice(..);
        {
            let data = slice.get_mapped_range()?;
            copy_unpadded_frame(&data[..], self.width, self.height, self.padded_row, dst);
        }
        self.read_bufs[ticket.slot].unmap();
        Ok(())
    }

    /// 单帧抽帧（--frame）使用的同步封装
    pub fn render_shot_sync(
        &mut self,
        shot: &spec::Shot,
        fu: &FrameUniforms,
        tex_cache: &mut HashMap<String, (wgpu::TextureView, f32)>,
        dst: &mut Vec<u8>,
    ) -> anyhow::Result<()> {
        let ticket = self.submit_shot(shot, fu, tex_cache, 0)?;
        self.collect_readback(ticket, dst)
    }
}
pub fn calc_padded_bytes_per_row(width: u32) -> (u32, u32) {
    let unpadded = width * 4; let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    (unpadded, unpadded.div_ceil(align) * align) }
pub fn copy_unpadded_frame(mapped: &[u8], width: u32, height: u32, padded: u32, dst: &mut Vec<u8>) {
    let unpadded = width * 4; dst.clear(); dst.reserve((unpadded * height) as usize);
    for row in 0..height as usize { let s = row * padded as usize; dst.extend_from_slice(&mapped[s..s + unpadded as usize]); } }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn padded_row_is_256_aligned() {
        assert_eq!(calc_padded_bytes_per_row(33), (132, 256));
        assert_eq!(calc_padded_bytes_per_row(64), (256, 256));
        assert_eq!(calc_padded_bytes_per_row(65), (260, 512));
    }

    #[test]
    fn copy_unpadded_strips_row_padding() {
        let (w, h, padded) = (33u32, 3u32, 256u32);
        let unpadded = (w * 4) as usize;
        let mut mapped = vec![0u8; padded as usize * h as usize];
        for row in 0..h as usize {
            for i in 0..unpadded {
                mapped[row * padded as usize + i] = ((row * 37 + i) % 251) as u8;
            }
            // 填充区写垃圾，必须被丢弃
            for i in unpadded..padded as usize {
                mapped[row * padded as usize + i] = 0xEE;
            }
        }
        let mut dst = Vec::new();
        copy_unpadded_frame(&mapped, w, h, padded, &mut dst);
        assert_eq!(dst.len(), unpadded * h as usize);
        for row in 0..h as usize {
            for i in 0..unpadded {
                assert_eq!(dst[row * unpadded + i], ((row * 37 + i) % 251) as u8);
            }
        }
    }
}

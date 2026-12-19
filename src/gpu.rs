use anyhow::Context;
use std::collections::HashMap;
use crate::spec;
use crate::uniforms::{frame_bytes, layer_bytes, FrameUniforms, LayerUniforms};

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

pub struct Engine {
    pub device: wgpu::Device, pub queue: wgpu::Queue,
    pub width: u32, pub height: u32,
    pub frame_buf: wgpu::Buffer, pub frame_layout: wgpu::BindGroupLayout,
    pub frame_bg: wgpu::BindGroup,
    pub layer_layout: wgpu::BindGroupLayout,
    pub sampler: wgpu::Sampler,
    pub blank_tex: wgpu::Texture, pub blank_view: wgpu::TextureView,
    pub hdr_a: wgpu::Texture, pub hdr_b: wgpu::Texture, pub out_tex: wgpu::Texture,
    pub hdr_a_view: wgpu::TextureView, pub hdr_b_view: wgpu::TextureView, pub out_view: wgpu::TextureView,
    pub tonemap_pipeline: wgpu::RenderPipeline,
    pub pipeline_cache: HashMap<(String, BlendMode), wgpu::RenderPipeline>,
    pub common_prefix: String, pub shader_dir: String,
    pub read_buf: wgpu::Buffer, pub padded_row: u32,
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
            uni(2, wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT) ] });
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
    let common_prefix = std::fs::read_to_string(format!("{shader_dir}/common.wgsl")).context("read common.wgsl")?;
    let tonemap_src = std::fs::read_to_string(format!("{shader_dir}/output_tonemap.wgsl")).context("read output_tonemap.wgsl")?;
    let tonemap_pipeline = build_pipeline(&device, &frame_layout, &layer_layout, &common_prefix, &tonemap_src, "tonemap", wgpu::TextureFormat::Rgba8Unorm, BlendMode::Replace)?;
    let frame_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("pv-frame-bg"), layout: &frame_layout,
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: frame_buf.as_entire_binding() }] });
    let particles = crate::particles::ParticleSystem::new(&device, &frame_layout, shader_dir)?;
    let unpadded = width * 4;
    let padded_row = unpadded.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let read_buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("pv-read"), size: padded_row as u64 * height as u64, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
    Ok(Engine { device, queue, width, height, frame_buf, frame_layout, frame_bg, layer_layout, sampler, blank_tex, blank_view,
        hdr_a, hdr_b, out_tex, hdr_a_view, hdr_b_view, out_view, tonemap_pipeline, pipeline_cache: HashMap::new(),
        common_prefix, shader_dir: shader_dir.to_string(), read_buf, padded_row, particles })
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

    fn layer_buffer(&self, bytes: &[u8]) -> wgpu::Buffer {
        let b = make_buffer(&self.device, 256, true);
        self.queue.write_buffer(&b, 0, bytes);
        b
    }

    pub fn render_shot(&mut self, shot: &spec::Shot, fu: &FrameUniforms, tex_cache: &mut HashMap<String, (wgpu::TextureView, f32)>) -> anyhow::Result<()> {
        self.queue.write_buffer(&self.frame_buf, 0, &frame_bytes(fu));
        let canvas_aspect = self.canvas_aspect();

        // 1. 预先准备所有图层的管线与 BindGroup，便于合并到单个 RenderPass
        let mut layer_draws: Vec<(wgpu::RenderPipeline, wgpu::BindGroup)> = Vec::with_capacity(shot.layers.len());
        for layer in &shot.layers {
            let shader = layer.shader.as_deref().unwrap_or("layer_blend.wgsl");
            let blend = BlendMode::from_str(&layer.blend);
            let pipeline = self.get_pipeline_with_blend(shader, blend)?;
            let mut aspect = canvas_aspect;
            let view = if let Some(tp) = &layer.texture {
                if !tex_cache.contains_key(tp.as_str()) {
                    let (v, a) = upload_texture(&self.device, &self.queue, tp)?;
                    tex_cache.insert(tp.clone(), (v, a));
                }
                let entry = tex_cache.get(tp.as_str()).unwrap();
                aspect = entry.1;
                &entry.0
            } else {
                &self.blank_view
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
            let lbuf = self.layer_buffer(&layer_bytes(&lu));
            let lbg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("pv-layer-bg"),
                layout: &self.layer_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                    wgpu::BindGroupEntry { binding: 2, resource: lbuf.as_entire_binding() },
                ],
            });
            layer_draws.push((pipeline, lbg));
        }

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pv-enc") });

        // 2. 单个 RenderPass 完成清屏 + 全部图层绘制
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
            for (pipeline, lbg) in &layer_draws {
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &self.frame_bg, &[]);
                pass.set_bind_group(1, lbg, &[]);
                pass.draw(0..6, 0..1);
            }
        }

        // 2b. GPU 粒子：Compute 模拟 + Instanced 绘制到 hdr_a
        if let Some(p_cfg) = &shot.particles {
            let Engine { particles, device, queue, frame_bg, hdr_a_view, .. } = self;
            particles.step_and_draw(device, queue, &mut enc, frame_bg, hdr_a_view, &shot.id, p_cfg, fu.shot_time, fu.dt);
        }

        // 3. 后处理乒乓：使用 BlendMode::Replace + LoadOp::Clear，彻底杜绝残留混合
        let mut src_is_a = true;
        for fx in &shot.post_effects {
            if !fx.enabled { continue; }
            let pipeline = self.get_pipeline_with_blend(&fx.shader, BlendMode::Replace)?;
            let lu = LayerUniforms::from_parts([0.0, 0.0], [1.0, 1.0], 0.0, 1.0, 1.0, canvas_aspect, fx.eval_params(fu.shot_time));
            let lbuf = self.layer_buffer(&layer_bytes(&lu));
            let (src_view, dst_view) = if src_is_a {
                (&self.hdr_a_view, &self.hdr_b_view)
            } else {
                (&self.hdr_b_view, &self.hdr_a_view)
            };
            let lbg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("pv-fx-bg"),
                layout: &self.layer_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(src_view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                    wgpu::BindGroupEntry { binding: 2, resource: lbuf.as_entire_binding() },
                ],
            });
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
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &self.frame_bg, &[]);
            pass.set_bind_group(1, &lbg, &[]);
            pass.draw(0..3, 0..1);
            drop(pass);
            src_is_a = !src_is_a;
        }

        // 4. Tonemap 输出到 out_view
        let final_view = if src_is_a { &self.hdr_a_view } else { &self.hdr_b_view };
        let tbuf = self.layer_buffer(&layer_bytes(&LayerUniforms::from_parts([0.0, 0.0], [1.0, 1.0], 0.0, 1.0, 1.0, canvas_aspect, [0.0; 4])));
        let tbg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pv-tonemap-bg"),
            layout: &self.layer_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(final_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                wgpu::BindGroupEntry { binding: 2, resource: tbuf.as_entire_binding() },
            ],
        });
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
            pass.set_bind_group(1, &tbg, &[]);
            pass.draw(0..3, 0..1);
        }

        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &self.out_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo { buffer: &self.read_buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(self.padded_row), rows_per_image: Some(self.height) } },
            wgpu::Extent3d { width: self.width, height: self.height, depth_or_array_layers: 1 },
        );
        self.queue.submit(Some(enc.finish()));
        Ok(())
    }

    pub fn readback(&self) -> anyhow::Result<Vec<u8>> {
        let slice = self.read_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| { let _ = tx.send(res); });
        self.device.poll(wgpu::PollType::wait_indefinitely())?;
        rx.recv().map_err(|_| anyhow::anyhow!("map channel closed"))??;
        let data = slice.get_mapped_range()?;
        let mut out = Vec::with_capacity((self.width * 4 * self.height) as usize);
        copy_unpadded_frame(&data[..], self.width, self.height, self.padded_row, &mut out);
        drop(data); self.read_buf.unmap(); Ok(out) }
}
pub fn calc_padded_bytes_per_row(width: u32) -> (u32, u32) {
    let unpadded = width * 4; let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    (unpadded, unpadded.div_ceil(align) * align) }
pub fn copy_unpadded_frame(mapped: &[u8], width: u32, height: u32, padded: u32, dst: &mut Vec<u8>) {
    let unpadded = width * 4; dst.clear(); dst.reserve((unpadded * height) as usize);
    for row in 0..height as usize { let s = row * padded as usize; dst.extend_from_slice(&mapped[s..s + unpadded as usize]); } }

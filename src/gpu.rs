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
    MultiplyCoverage,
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
                // 保留原目标 alpha，供紧接的 coverage pass 使用。
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::Zero,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
            }),
            Self::MultiplyCoverage => Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::OneMinusDstAlpha,
                    dst_factor: wgpu::BlendFactor::One,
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

enum FxStep {
    Shader(wgpu::RenderPipeline, u32),
    Bloom(u32),
}

pub struct BloomMip {
    _tex: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub bg: wgpu::BindGroup,
}

struct CanvasResources {
    hdr_a: wgpu::Texture,
    hdr_b: wgpu::Texture,
    out_tex: wgpu::Texture,
    hdr_a_view: wgpu::TextureView,
    hdr_b_view: wgpu::TextureView,
    out_view: wgpu::TextureView,
    trans_prev: wgpu::Texture,
    trans_prev_view: wgpu::TextureView,
    bloom_mips: Vec<BloomMip>,
    hdr_a_bg: wgpu::BindGroup,
    hdr_b_bg: wgpu::BindGroup,
    transition_from_a_bg: wgpu::BindGroup,
    transition_from_b_bg: wgpu::BindGroup,
    bloom_combine_a_bg: wgpu::BindGroup,
    bloom_combine_b_bg: wgpu::BindGroup,
    read_bufs: [wgpu::Buffer; 2],
    padded_row: u32,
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
    audio_features: Vec<crate::audio::FrameFeat>,
    pub transition_layout: wgpu::BindGroupLayout,
    pub transition_pipeline: wgpu::RenderPipeline,
    pub transition_from_a_bg: wgpu::BindGroup,
    pub transition_from_b_bg: wgpu::BindGroup,
    pub trans_prev: wgpu::Texture,
    pub trans_prev_view: wgpu::TextureView,
    pub trans_prev_valid: bool,
    pub bloom_prefilter: wgpu::RenderPipeline,
    pub bloom_down: wgpu::RenderPipeline,
    pub bloom_up: wgpu::RenderPipeline,
    pub bloom_combine: wgpu::RenderPipeline,
    pub bloom_mips: Vec<BloomMip>,
    pub bloom_combine_a_bg: wgpu::BindGroup,
    pub bloom_combine_b_bg: wgpu::BindGroup,
}

pub fn make_buffer(device: &wgpu::Device, size: u64, uniform: bool) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pv-buffer"), size,
        usage: if uniform { wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST } else { wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC },
        mapped_at_creation: false })
}

fn make_tex_mips(
    device: &wgpu::Device,
    w: u32,
    h: u32,
    mip_level_count: u32,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("pv-tex"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: mip_level_count.max(1),
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

fn make_tex(device: &wgpu::Device, w: u32, h: u32, format: wgpu::TextureFormat, usage: wgpu::TextureUsages) -> wgpu::Texture {
    make_tex_mips(device, w, h, 1, format, usage)
}

struct DecodedTexture {
    mips: Vec<(u32, u32, Vec<u8>)>,
    aspect: f32,
}

fn srgb_to_linear(value: u8) -> f32 {
    let value = value as f32 / 255.0;
    if value <= 0.04045 { value / 12.92 } else { ((value + 0.055) / 1.055).powf(2.4) }
}

fn linear_to_srgb(value: f32) -> u8 {
    let value = value.clamp(0.0, 1.0);
    let encoded = if value <= 0.0031308 { value * 12.92 } else { 1.055 * value.powf(1.0 / 2.4) - 0.055 };
    (encoded * 255.0).round() as u8
}

fn downsample_srgb_alpha_premultiplied(src: &image::RgbaImage, width: u32, height: u32) -> image::RgbaImage {
    let (src_width, src_height) = src.dimensions();
    let mut dst = image::RgbaImage::new(width, height);
    for y in 0..height {
        let y0 = y as f32 * src_height as f32 / height as f32;
        let y1 = (y + 1) as f32 * src_height as f32 / height as f32;
        for x in 0..width {
            let x0 = x as f32 * src_width as f32 / width as f32;
            let x1 = (x + 1) as f32 * src_width as f32 / width as f32;
            let mut premul_rgb = [0.0f32; 3];
            let mut alpha_sum = 0.0;
            let mut weight_sum = 0.0;
            for sy in y0.floor() as u32..(y1.ceil() as u32).min(src_height) {
                let wy = (y1.min(sy as f32 + 1.0) - y0.max(sy as f32)).max(0.0);
                for sx in x0.floor() as u32..(x1.ceil() as u32).min(src_width) {
                    let wx = (x1.min(sx as f32 + 1.0) - x0.max(sx as f32)).max(0.0);
                    let weight = wx * wy;
                    let pixel = src.get_pixel(sx, sy).0;
                    let alpha = pixel[3] as f32 / 255.0;
                    for channel in 0..3 {
                        premul_rgb[channel] += srgb_to_linear(pixel[channel]) * alpha * weight;
                    }
                    alpha_sum += alpha * weight;
                    weight_sum += weight;
                }
            }
            let alpha = alpha_sum / weight_sum;
            let rgb = if alpha_sum > 0.0 {
                premul_rgb.map(|channel| linear_to_srgb(channel / alpha_sum))
            } else {
                [0; 3]
            };
            dst.put_pixel(x, y, image::Rgba([rgb[0], rgb[1], rgb[2], (alpha * 255.0).round() as u8]));
        }
    }
    dst
}

fn decode_texture_with_mips(path: &str) -> anyhow::Result<DecodedTexture> {
    let img = image::open(path).with_context(|| format!("open image {path}"))?;
    let mut cur = img.to_rgba8();
    let (w, h) = (cur.width(), cur.height());
    let aspect = w as f32 / h.max(1) as f32;
    let max_levels = (w.max(h).max(1).ilog2() + 1).min(6);
    let mut mips = Vec::with_capacity(max_levels as usize);
    mips.push((w, h, cur.as_raw().clone()));
    let (mut cw, mut ch) = (w, h);
    for _ in 1..max_levels {
        if cw == 1 && ch == 1 { break; }
        cw = (cw / 2).max(1);
        ch = (ch / 2).max(1);
        cur = downsample_srgb_alpha_premultiplied(&cur, cw, ch);
        mips.push((cw, ch, cur.as_raw().clone()));
    }
    Ok(DecodedTexture { mips, aspect })
}

fn upload_decoded_texture(device: &wgpu::Device, queue: &wgpu::Queue, dec: &DecodedTexture) -> (wgpu::TextureView, f32) {
    let (w, h, _) = dec.mips[0];
    let tex = make_tex_mips(
        device,
        w,
        h,
        dec.mips.len() as u32,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
    );
    for (level, (mw, mh, raw)) in dec.mips.iter().enumerate() {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: level as u32,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            raw,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(mw * 4),
                rows_per_image: Some(*mh),
            },
            wgpu::Extent3d { width: *mw, height: *mh, depth_or_array_layers: 1 },
        );
    }
    (tex.create_view(&wgpu::TextureViewDescriptor::default()), dec.aspect)
}

pub fn upload_texture(device: &wgpu::Device, queue: &wgpu::Queue, path: &str) -> anyhow::Result<(wgpu::TextureView, f32)> {
    let dec = decode_texture_with_mips(path)?;
    Ok(upload_decoded_texture(device, queue, &dec))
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

fn make_transition_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    layer_buf: &wgpu::Buffer,
    stride: u32,
    prev_view: &wgpu::TextureView,
    cur_view: &wgpu::TextureView,
    label: &str,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(prev_view) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(cur_view) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(sampler) },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: layer_buf,
                    offset: 0,
                    size: NonZeroU64::new(stride as u64),
                }),
            },
        ],
    })
}

impl CanvasResources {
    fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        layer_layout: &wgpu::BindGroupLayout,
        transition_layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        layer_buf: &wgpu::Buffer,
        layer_stride: u32,
    ) -> Self {
        let hdr_usage = wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC;
        let hdr_a = make_tex(device, width, height, wgpu::TextureFormat::Rgba16Float, hdr_usage);
        let hdr_b = make_tex(device, width, height, wgpu::TextureFormat::Rgba16Float, hdr_usage);
        let out_tex = make_tex(
            device,
            width,
            height,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        );
        let hdr_a_view = hdr_a.create_view(&wgpu::TextureViewDescriptor::default());
        let hdr_b_view = hdr_b.create_view(&wgpu::TextureViewDescriptor::default());
        let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let trans_prev = make_tex(
            device,
            width,
            height,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        let trans_prev_view = trans_prev.create_view(&wgpu::TextureViewDescriptor::default());

        let mut bloom_mips = Vec::new();
        for i in 0..4u32 {
            let mw = (width >> (i + 1)).max(1);
            let mh = (height >> (i + 1)).max(1);
            let tex = make_tex(
                device,
                mw,
                mh,
                wgpu::TextureFormat::Rgba16Float,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            );
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            let bg = make_layer_bg(device, layer_layout, sampler, layer_buf, layer_stride, &view, "pv-bloom-bg");
            bloom_mips.push(BloomMip { _tex: tex, view, bg });
        }
        let hdr_a_bg = make_layer_bg(device, layer_layout, sampler, layer_buf, layer_stride, &hdr_a_view, "pv-hdra-bg");
        let hdr_b_bg = make_layer_bg(device, layer_layout, sampler, layer_buf, layer_stride, &hdr_b_view, "pv-hdrb-bg");
        let transition_from_a_bg = make_transition_bg(
            device, transition_layout, sampler, layer_buf, layer_stride, &trans_prev_view, &hdr_a_view, "pv-trans-a-bg",
        );
        let transition_from_b_bg = make_transition_bg(
            device, transition_layout, sampler, layer_buf, layer_stride, &trans_prev_view, &hdr_b_view, "pv-trans-b-bg",
        );
        let bloom_combine_a_bg = make_transition_bg(
            device, transition_layout, sampler, layer_buf, layer_stride, &hdr_a_view, &bloom_mips[0].view, "pv-bloom-combine-a-bg",
        );
        let bloom_combine_b_bg = make_transition_bg(
            device, transition_layout, sampler, layer_buf, layer_stride, &hdr_b_view, &bloom_mips[0].view, "pv-bloom-combine-b-bg",
        );

        let unpadded = width * 4;
        let padded_row = unpadded.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let read_size = padded_row as u64 * height as u64;
        let make_read_buf = |label: &str| device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: read_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let read_bufs = [make_read_buf("pv-read-0"), make_read_buf("pv-read-1")];

        Self {
            hdr_a,
            hdr_b,
            out_tex,
            hdr_a_view,
            hdr_b_view,
            out_view,
            trans_prev,
            trans_prev_view,
            bloom_mips,
            hdr_a_bg,
            hdr_b_bg,
            transition_from_a_bg,
            transition_from_b_bg,
            bloom_combine_a_bg,
            bloom_combine_b_bg,
            read_bufs,
            padded_row,
        }
    }
}

pub fn init(width: u32, height: u32, shader_dir: &str) -> anyhow::Result<Engine> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false, compatible_surface: None, apply_limit_buckets: false,
    })).context("request_adapter failed")?;
    init_from_adapter(&adapter, width, height, shader_dir)
}

fn init_from_adapter(adapter: &wgpu::Adapter, width: u32, height: u32, shader_dir: &str) -> anyhow::Result<Engine> {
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
    let layer_stride = device.limits().min_uniform_buffer_offset_alignment.max(256);
    let layer_capacity = INITIAL_LAYER_SLOTS;
    let layer_buf = make_buffer(&device, layer_stride as u64 * layer_capacity as u64, true);
    let blank_bg = make_layer_bg(&device, &layer_layout, &sampler, &layer_buf, layer_stride, &blank_view, "pv-blank-bg");

    let transition_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("pv-transition-layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
            wgpu::BindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: None }, count: None },
        ],
    });
    let CanvasResources {
        hdr_a,
        hdr_b,
        out_tex,
        hdr_a_view,
        hdr_b_view,
        out_view,
        trans_prev,
        trans_prev_view,
        bloom_mips,
        hdr_a_bg,
        hdr_b_bg,
        transition_from_a_bg,
        transition_from_b_bg,
        bloom_combine_a_bg,
        bloom_combine_b_bg,
        read_bufs,
        padded_row,
    } = CanvasResources::new(
        &device,
        width,
        height,
        &layer_layout,
        &transition_layout,
        &sampler,
        &layer_buf,
        layer_stride,
    );
    let transition_src = std::fs::read_to_string(format!("{shader_dir}/transition.wgsl")).context("read transition.wgsl")?;
    let transition_pipeline = build_pipeline_source(&device, &frame_layout, &transition_layout, &transition_src, "transition", wgpu::TextureFormat::Rgba16Float, BlendMode::Replace)?;

    let bloom_src = std::fs::read_to_string(format!("{shader_dir}/bloom.wgsl")).context("read bloom.wgsl")?;
    let bloom_combine_src = std::fs::read_to_string(format!("{shader_dir}/bloom_combine.wgsl")).context("read bloom_combine.wgsl")?;
    let bloom_prefilter = build_pipeline_entry(&device, &frame_layout, &layer_layout, &bloom_src, "bloom-prefilter", wgpu::TextureFormat::Rgba16Float, BlendMode::Replace, "vs_main", "fs_prefilter")?;
    let bloom_down = build_pipeline_entry(&device, &frame_layout, &layer_layout, &bloom_src, "bloom-down", wgpu::TextureFormat::Rgba16Float, BlendMode::Replace, "vs_main", "fs_down")?;
    let bloom_up = build_pipeline_entry(&device, &frame_layout, &layer_layout, &bloom_src, "bloom-up", wgpu::TextureFormat::Rgba16Float, BlendMode::Add, "vs_main", "fs_up")?;
    let bloom_combine = build_pipeline_entry(&device, &frame_layout, &transition_layout, &bloom_combine_src, "bloom-combine", wgpu::TextureFormat::Rgba16Float, BlendMode::Replace, "vs_main", "fs_main")?;

    let common_prefix = std::fs::read_to_string(format!("{shader_dir}/common.wgsl")).context("read common.wgsl")?;
    let tonemap_src = std::fs::read_to_string(format!("{shader_dir}/output_tonemap.wgsl")).context("read output_tonemap.wgsl")?;
    let tonemap_pipeline = build_pipeline(&device, &frame_layout, &layer_layout, &common_prefix, &tonemap_src, "tonemap", wgpu::TextureFormat::Rgba8Unorm, BlendMode::Replace)?;
    let frame_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("pv-frame-bg"), layout: &frame_layout,
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: frame_buf.as_entire_binding() }] });
    let particles = crate::particles::ParticleSystem::new(&device, &frame_layout, shader_dir)?;
    Ok(Engine { device, queue, width, height, frame_buf, frame_layout, frame_bg, layer_layout, layer_buf, layer_stride, layer_capacity,
        layer_staging: Vec::new(), sampler, blank_tex, blank_view, hdr_a, hdr_b, out_tex, hdr_a_view, hdr_b_view, out_view,
        blank_bg, hdr_a_bg, hdr_b_bg, tex_bg_cache: HashMap::new(), tonemap_pipeline, pipeline_cache: HashMap::new(),
        common_prefix, shader_dir: shader_dir.to_string(), read_bufs, padded_row, particles,
        audio_features: Vec::new(),
        transition_layout, transition_pipeline, transition_from_a_bg, transition_from_b_bg,
        trans_prev, trans_prev_view, trans_prev_valid: false,
        bloom_prefilter, bloom_down, bloom_up, bloom_combine, bloom_mips,
        bloom_combine_a_bg, bloom_combine_b_bg })
}

pub fn with_validation_scope<T>(
    device: &wgpu::Device,
    context: &str,
    create: impl FnOnce() -> T,
) -> anyhow::Result<T> {
    let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let value = create();
    if let Some(err) = pollster::block_on(guard.pop()) {
        anyhow::bail!("{context}: {err}");
    }
    Ok(value)
}

pub fn compile_shader_safe(device: &wgpu::Device, label: &str, source: &str) -> Result<wgpu::ShaderModule, String> {
    with_validation_scope(device, &format!("WGSL Error in {label}"), || {
        device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        })
    })
    .map_err(|e| e.to_string())
}

pub fn build_pipeline(device: &wgpu::Device, fl: &wgpu::BindGroupLayout, ll: &wgpu::BindGroupLayout, common: &str, body: &str, label: &str, format: wgpu::TextureFormat, blend_mode: BlendMode) -> anyhow::Result<wgpu::RenderPipeline> {
    build_pipeline_source(device, fl, ll, &format!("{common}\n{body}"), label, format, blend_mode)
}

pub fn build_pipeline_source(device: &wgpu::Device, fl: &wgpu::BindGroupLayout, ll: &wgpu::BindGroupLayout, source: &str, label: &str, format: wgpu::TextureFormat, blend_mode: BlendMode) -> anyhow::Result<wgpu::RenderPipeline> {
    build_pipeline_entry(device, fl, ll, source, label, format, blend_mode, "vs_main", "fs_main")
}

pub fn build_pipeline_entry(device: &wgpu::Device, fl: &wgpu::BindGroupLayout, ll: &wgpu::BindGroupLayout, source: &str, label: &str, format: wgpu::TextureFormat, blend_mode: BlendMode, vs_entry: &str, fs_entry: &str) -> anyhow::Result<wgpu::RenderPipeline> {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: &[Some(fl), Some(ll)], immediate_size: 0 });
    let module = compile_shader_safe(device, label, source).map_err(|e| anyhow::anyhow!(e))?;
    let blend = blend_mode.to_wgpu();
    with_validation_scope(device, &format!("pipeline error in {label}"), || {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label), layout: Some(&layout),
            vertex: wgpu::VertexState { module: &module, entry_point: Some(vs_entry), buffers: &[], compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some(fs_entry), targets: &[Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL })], compilation_options: Default::default() }),
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, ..Default::default() },
            depth_stencil: None, multisample: wgpu::MultisampleState { count: 1, mask: !0, alpha_to_coverage_enabled: false }, multiview_mask: None, cache: None })
    })
}

impl Engine {
    pub fn set_audio_features(&mut self, feats: &[crate::audio::FrameFeat]) {
        self.audio_features = feats.to_vec();
        self.particles.set_audio_features(&self.device, &self.queue, feats);
    }

    pub fn canvas_aspect(&self) -> f32 {
        self.width as f32 / self.height.max(1) as f32
    }

    /// 只重建依赖画布尺寸的离屏资源，复用 Device 与 Surface（同窗口建第二个 Surface 在 Vulkan/DX12 会失败）
    pub fn resize_canvas(&mut self, width: u32, height: u32) {
        if width == self.width && height == self.height {
            return;
        }
        let CanvasResources {
            hdr_a,
            hdr_b,
            out_tex,
            hdr_a_view,
            hdr_b_view,
            out_view,
            trans_prev,
            trans_prev_view,
            bloom_mips,
            hdr_a_bg,
            hdr_b_bg,
            transition_from_a_bg,
            transition_from_b_bg,
            bloom_combine_a_bg,
            bloom_combine_b_bg,
            read_bufs,
            padded_row,
        } = CanvasResources::new(
            &self.device,
            width,
            height,
            &self.layer_layout,
            &self.transition_layout,
            &self.sampler,
            &self.layer_buf,
            self.layer_stride,
        );

        self.width = width;
        self.height = height;
        self.hdr_a = hdr_a;
        self.hdr_b = hdr_b;
        self.out_tex = out_tex;
        self.hdr_a_view = hdr_a_view;
        self.hdr_b_view = hdr_b_view;
        self.out_view = out_view;
        self.trans_prev = trans_prev;
        self.trans_prev_view = trans_prev_view;
        self.bloom_mips = bloom_mips;
        self.hdr_a_bg = hdr_a_bg;
        self.hdr_b_bg = hdr_b_bg;
        self.transition_from_a_bg = transition_from_a_bg;
        self.transition_from_b_bg = transition_from_b_bg;
        self.bloom_combine_a_bg = bloom_combine_a_bg;
        self.bloom_combine_b_bg = bloom_combine_b_bg;
        self.read_bufs = read_bufs;
        self.padded_row = padded_row;
        self.trans_prev_valid = false;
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
        let trans_a = make_transition_bg(&self.device, &self.transition_layout, &self.sampler, &self.layer_buf, self.layer_stride, &self.trans_prev_view, &self.hdr_a_view, "pv-trans-a-bg");
        let trans_b = make_transition_bg(&self.device, &self.transition_layout, &self.sampler, &self.layer_buf, self.layer_stride, &self.trans_prev_view, &self.hdr_b_view, "pv-trans-b-bg");
        self.blank_bg = blank_bg;
        self.hdr_a_bg = hdr_a_bg;
        self.hdr_b_bg = hdr_b_bg;
        self.transition_from_a_bg = trans_a;
        self.transition_from_b_bg = trans_b;
        for m in self.bloom_mips.iter_mut() {
            let bg = make_layer_bg(&self.device, &self.layer_layout, &self.sampler, &self.layer_buf, self.layer_stride, &m.view, "pv-bloom-bg");
            m.bg = bg;
        }
        let bloom_a = make_transition_bg(&self.device, &self.transition_layout, &self.sampler, &self.layer_buf, self.layer_stride, &self.hdr_a_view, &self.bloom_mips[0].view, "pv-bloom-combine-a-bg");
        let bloom_b = make_transition_bg(&self.device, &self.transition_layout, &self.sampler, &self.layer_buf, self.layer_stride, &self.hdr_b_view, &self.bloom_mips[0].view, "pv-bloom-combine-b-bg");
        self.bloom_combine_a_bg = bloom_a;
        self.bloom_combine_b_bg = bloom_b;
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

    /// 多线程并行解码未缓存纹理并批量上传 GPU（避免播到新镜头时掉帧）
    pub fn preload_textures(
        &mut self,
        paths: &[String],
        tex_cache: &mut HashMap<String, (wgpu::TextureView, f32)>,
    ) -> anyhow::Result<()> {
        let mut todo: Vec<&str> = Vec::new();
        for p in paths {
            if !tex_cache.contains_key(p) && !todo.contains(&p.as_str()) {
                todo.push(p.as_str());
            }
        }
        if todo.is_empty() {
            return Ok(());
        }
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(todo.len())
            .min(4);
        for batch in todo.chunks(workers) {
            let decoded: Vec<anyhow::Result<(String, DecodedTexture)>> = std::thread::scope(|s| {
                let handles: Vec<_> = batch
                    .iter()
                    .map(|&p| s.spawn(move || decode_texture_with_mips(p).map(|d| (p.to_string(), d))))
                    .collect();
                handles.into_iter().map(|h| h.join().expect("texture decode thread panicked")).collect()
            });
            for item in decoded {
                let (path, dec) = item?;
                let (view, aspect) = upload_decoded_texture(&self.device, &self.queue, &dec);
                let bg = make_layer_bg(&self.device, &self.layer_layout, &self.sampler, &self.layer_buf, self.layer_stride, &view, "pv-tex-bg");
                tex_cache.insert(path.clone(), (view, aspect));
                self.tex_bg_cache.insert(path, bg);
            }
        }
        Ok(())
    }

    /// 编码 HDR 链（图层 → 粒子 → 后处理乒乓），返回最终源缓冲是否在 A 以及 tonemap uniform 偏移
    fn encode_hdr_passes(
        &mut self,
        shot: &spec::Shot,
        fu: &FrameUniforms,
        tex_cache: &mut HashMap<String, (wgpu::TextureView, f32)>,
        enc: &mut wgpu::CommandEncoder,
        transition: Option<(&str, f32)>,
        capture_tail: bool,
    ) -> anyhow::Result<(bool, u32)> {
        // 没有可用的上一镜头尾帧时不混合，直接输出当前镜头
        let transition = transition.filter(|_| self.trans_prev_valid);
        let active_fx = shot.post_effects.iter().filter(|fx| fx.enabled).count();
        let total_slots = (shot.layers.len() + active_fx + 1 + usize::from(transition.is_some())) as u32;
        self.ensure_layer_capacity(total_slots);
        self.layer_staging.clear();

        self.queue.write_buffer(&self.frame_buf, 0, &frame_bytes(fu));
        let canvas_aspect = self.canvas_aspect();

        // 1. 准备图层绘制列表 + 写入 staging
        let mut layer_draws: Vec<(wgpu::RenderPipeline, Option<wgpu::RenderPipeline>, Option<String>, u32, Option<[u32; 4]>)> =
            Vec::with_capacity(shot.layers.len());
        for layer in &shot.layers {
            let scissor = if let Some(c) = layer.eval_clip(fu.shot_time) {
                let x0 = (c[0].clamp(0.0, 1.0) * self.width as f32).round().min(self.width as f32) as u32;
                let y0 = (c[1].clamp(0.0, 1.0) * self.height as f32).round().min(self.height as f32) as u32;
                let x1 = (c[2].clamp(0.0, 1.0) * self.width as f32).round().min(self.width as f32) as u32;
                let y1 = (c[3].clamp(0.0, 1.0) * self.height as f32).round().min(self.height as f32) as u32;
                let w = x1.saturating_sub(x0);
                let h = y1.saturating_sub(y0);
                if w == 0 || h == 0 {
                    continue;
                }
                Some([x0, y0, w, h])
            } else {
                None
            };
            let shader = layer.shader.as_deref().unwrap_or("layer_blend.wgsl");
            let blend = BlendMode::from_str(&layer.blend);
            let pipeline = self.get_pipeline_with_blend(shader, blend)?;
            let coverage_pipeline = if blend == BlendMode::Multiply {
                Some(self.get_pipeline_with_blend(shader, BlendMode::MultiplyCoverage)?)
            } else {
                None
            };
            let tex_path: Option<String> = layer.sequence.as_ref().map(|s| s.frame_path(fu.shot_time)).or_else(|| layer.texture.clone());
            let (tex_key, aspect) = if let Some(tp) = &tex_path {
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
            layer_draws.push((pipeline, coverage_pipeline, tex_key, dyn_off, scissor));
        }

        // 2. 准备后处理列表 + 写入 staging（bloom 走专用多级链）
        let mut fx_draws: Vec<FxStep> = Vec::with_capacity(active_fx);
        for fx in &shot.post_effects {
            if !fx.enabled { continue; }
            let lu = LayerUniforms::from_parts([0.0, 0.0], [1.0, 1.0], 0.0, 1.0, 1.0, canvas_aspect, fx.eval_params(fu.shot_time));
            let dyn_off = self.push_layer_uniform(&lu);
            if matches!(fx.shader.as_str(), "bloom" | "bloom.wgsl") {
                fx_draws.push(FxStep::Bloom(dyn_off));
            } else {
                let pipeline = self.get_pipeline_with_blend(&fx.shader, BlendMode::Replace)?;
                fx_draws.push(FxStep::Shader(pipeline, dyn_off));
            }
        }

        // 2b. 转场 uniform（可选）
        let transition_off = if let Some((kind, u)) = transition {
            let mode = transition_mode(kind);
            Some(self.push_layer_uniform(&LayerUniforms::from_parts(
                [0.0, 0.0], [1.0, 1.0], 0.0, 1.0, 1.0, canvas_aspect, [u, mode, 1.0, 1.0],
            )))
        } else { None };

        // 3. Tonemap uniform
        let tonemap_off = self.push_layer_uniform(&LayerUniforms::from_parts(
            [0.0, 0.0], [1.0, 1.0], 0.0, 1.0, 1.0, canvas_aspect, [0.0; 4],
        ));

        // 整帧 LayerUniforms 一次性上传到 GPU
        self.queue.write_buffer(&self.layer_buf, 0, &self.layer_staging);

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
            for (pipeline, coverage_pipeline, tex_key, dyn_off, scissor) in &layer_draws {
                let bg = match tex_key {
                    Some(k) => self.tex_bg_cache.get(k).unwrap(),
                    None => &self.blank_bg,
                };
                match scissor {
                    Some([x, y, w, h]) => pass.set_scissor_rect(*x, *y, *w, *h),
                    None => pass.set_scissor_rect(0, 0, self.width, self.height),
                }
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &self.frame_bg, &[]);
                pass.set_bind_group(1, bg, &[*dyn_off]);
                pass.draw(0..6, 0..1);
                if let Some(coverage_pipeline) = coverage_pipeline {
                    pass.set_pipeline(coverage_pipeline);
                    pass.set_bind_group(0, &self.frame_bg, &[]);
                    pass.set_bind_group(1, bg, &[*dyn_off]);
                    pass.draw(0..6, 0..1);
                }
            }
        }

        // Pass 2: GPU 粒子
        if let Some(p_cfg) = &shot.particles {
            let Engine { particles, device, queue, frame_bg, hdr_a_view, .. } = self;
            particles.step_and_draw(device, queue, &mut *enc, frame_bg, hdr_a_view, &shot.id, p_cfg, fu.shot_time, fu.dt, fu.frame);
        }

        // Pass 3: 后处理乒乓（复用预建 hdr_a_bg / hdr_b_bg，零 BindGroup 分配）
        let mut src_is_a = true;
        for step in &fx_draws {
            match step {
                FxStep::Bloom(dyn_off) => {
                    self.encode_bloom(enc, src_is_a, *dyn_off);
                    src_is_a = !src_is_a;
                }
                FxStep::Shader(pipeline, dyn_off) => {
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
            }
        }

        // Pass 3b: HDR 转场（上一镜头尾帧 × 当前镜头）
        if let Some(off) = transition_off {
            let (src_bg, dst_view) = if src_is_a {
                (&self.transition_from_a_bg, &self.hdr_b_view)
            } else {
                (&self.transition_from_b_bg, &self.hdr_a_view)
            };
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pv-transition"),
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
            pass.set_pipeline(&self.transition_pipeline);
            pass.set_bind_group(0, &self.frame_bg, &[]);
            pass.set_bind_group(1, src_bg, &[off]);
            pass.draw(0..3, 0..1);
            drop(pass);
            src_is_a = !src_is_a;
        }

        // Pass 3c: 缓存本镜头尾帧 HDR，供下一镜头转场使用
        if capture_tail {
            let src_tex = if src_is_a { &self.hdr_a } else { &self.hdr_b };
            enc.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo { texture: src_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                wgpu::TexelCopyTextureInfo { texture: &self.trans_prev, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                wgpu::Extent3d { width: self.width, height: self.height, depth_or_array_layers: 1 },
            );
            self.trans_prev_valid = true;
        }
        Ok((src_is_a, tonemap_off))
    }

    /// Dual Kawase bloom：prefilter → 4 级 down → 逐级 up（Add）→ combine 回 HDR
    fn encode_bloom(&self, enc: &mut wgpu::CommandEncoder, src_is_a: bool, off: u32) {
        let (src_bg, other_view) = if src_is_a {
            (&self.hdr_a_bg, &self.hdr_b_view)
        } else {
            (&self.hdr_b_bg, &self.hdr_a_view)
        };

        // prefilter: HDR → mip0
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pv-bloom-prefilter"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.bloom_mips[0].view, resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None, timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            });
            pass.set_pipeline(&self.bloom_prefilter);
            pass.set_bind_group(0, &self.frame_bg, &[]);
            pass.set_bind_group(1, src_bg, &[off]);
            pass.draw(0..3, 0..1);
        }
        // down: mip0 → mip1 → mip2 → mip3
        for i in 0..self.bloom_mips.len() - 1 {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pv-bloom-down"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.bloom_mips[i + 1].view, resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None, timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            });
            pass.set_pipeline(&self.bloom_down);
            pass.set_bind_group(0, &self.frame_bg, &[]);
            pass.set_bind_group(1, &self.bloom_mips[i].bg, &[off]);
            pass.draw(0..3, 0..1);
        }
        // up: mip3 → mip2 → mip1 → mip0（叠加）
        for i in (1..self.bloom_mips.len()).rev() {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pv-bloom-up"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.bloom_mips[i - 1].view, resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None, timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            });
            pass.set_pipeline(&self.bloom_up);
            pass.set_bind_group(0, &self.frame_bg, &[]);
            pass.set_bind_group(1, &self.bloom_mips[i].bg, &[off]);
            pass.draw(0..3, 0..1);
        }
        // combine: HDR + mip0 → 另一个 HDR
        let combine_bg = if src_is_a { &self.bloom_combine_a_bg } else { &self.bloom_combine_b_bg };
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pv-bloom-combine"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: other_view, resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None, timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            });
            pass.set_pipeline(&self.bloom_combine);
            pass.set_bind_group(0, &self.frame_bg, &[]);
            pass.set_bind_group(1, combine_bg, &[off]);
            pass.draw(0..3, 0..1);
        }
    }

    /// 编码并提交整帧渲染，将结果拷贝到 `read_bufs[slot]` 并立即挂起异步 map
    pub fn submit_shot(
        &mut self,
        shot: &spec::Shot,
        fu: &FrameUniforms,
        tex_cache: &mut HashMap<String, (wgpu::TextureView, f32)>,
        slot: usize,
        transition: Option<(&str, f32)>,
        capture_tail: bool,
    ) -> anyhow::Result<ReadTicket> {
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pv-enc") });
        let (src_is_a, tonemap_off) = self.encode_hdr_passes(shot, fu, tex_cache, &mut enc, transition, capture_tail)?;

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
        let ticket = self.submit_shot(shot, fu, tex_cache, 0, None, false)?;
        self.collect_readback(ticket, dst)
    }

    /// 单帧抽帧的转场版本：先把上一镜头尾帧留在 HDR 缓冲，再做 GPU 转场
    pub fn render_shot_sync_transition(
        &mut self,
        shot: &spec::Shot,
        fu: &FrameUniforms,
        tex_cache: &mut HashMap<String, (wgpu::TextureView, f32)>,
        dst: &mut Vec<u8>,
        kind: &str,
        u: f32,
    ) -> anyhow::Result<()> {
        let ticket = self.submit_shot(shot, fu, tex_cache, 0, Some((kind, u)), false)?;
        self.collect_readback(ticket, dst)
    }

    /// 只渲染 HDR 链并把尾帧缓存到 `trans_prev`，不做 Tonemap/回读
    pub fn capture_shot_hdr(
        &mut self,
        shot: &spec::Shot,
        fu: &FrameUniforms,
        tex_cache: &mut HashMap<String, (wgpu::TextureView, f32)>,
    ) -> anyhow::Result<()> {
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pv-capture-enc") });
        let _ = self.encode_hdr_passes(shot, fu, tex_cache, &mut enc, None, true)?;
        self.queue.submit(Some(enc.finish()));
        Ok(())
    }

    /// 供预览窗使用的 Tonemap 呈现管线（目标格式匹配窗口 Surface）
    #[cfg(feature = "preview")]
    pub fn build_present_pipeline(&self, format: wgpu::TextureFormat) -> anyhow::Result<wgpu::RenderPipeline> {
        let tonemap_src = std::fs::read_to_string(format!("{}/output_tonemap.wgsl", self.shader_dir))
            .context("read output_tonemap.wgsl")?;
        build_pipeline(&self.device, &self.frame_layout, &self.layer_layout, &self.common_prefix, &tonemap_src, "present-tonemap", format, BlendMode::Replace)
    }

    /// 热重载全部着色器：先校验再替换，编译失败时保留旧管线不崩溃
    #[cfg(feature = "preview")]
    pub fn reload_shaders(&mut self, surface_format: wgpu::TextureFormat) -> anyhow::Result<wgpu::RenderPipeline> {
        let new_common = std::fs::read_to_string(format!("{}/common.wgsl", self.shader_dir))
            .context("read common.wgsl")?;
        let tonemap_src = std::fs::read_to_string(format!("{}/output_tonemap.wgsl", self.shader_dir))
            .context("read output_tonemap.wgsl")?;

        let new_tonemap = build_pipeline(
            &self.device, &self.frame_layout, &self.layer_layout,
            &new_common, &tonemap_src, "tonemap", wgpu::TextureFormat::Rgba8Unorm, BlendMode::Replace,
        )?;
        let new_present = build_pipeline(
            &self.device, &self.frame_layout, &self.layer_layout,
            &new_common, &tonemap_src, "present-tonemap", surface_format, BlendMode::Replace,
        )?;
        let mut new_particles = crate::particles::ParticleSystem::new(
            &self.device, &self.frame_layout, &self.shader_dir,
        )?;
        new_particles.set_audio_features(&self.device, &self.queue, &self.audio_features);
        let transition_src = std::fs::read_to_string(format!("{}/transition.wgsl", self.shader_dir))
            .context("read transition.wgsl")?;
        let new_transition = build_pipeline_source(
            &self.device, &self.frame_layout, &self.transition_layout,
            &transition_src, "transition", wgpu::TextureFormat::Rgba16Float, BlendMode::Replace,
        )?;
        let bloom_src = std::fs::read_to_string(format!("{}/bloom.wgsl", self.shader_dir))
            .context("read bloom.wgsl")?;
        let bloom_combine_src = std::fs::read_to_string(format!("{}/bloom_combine.wgsl", self.shader_dir))
            .context("read bloom_combine.wgsl")?;
        let new_bloom_prefilter = build_pipeline_entry(&self.device, &self.frame_layout, &self.layer_layout, &bloom_src, "bloom-prefilter", wgpu::TextureFormat::Rgba16Float, BlendMode::Replace, "vs_main", "fs_prefilter")?;
        let new_bloom_down = build_pipeline_entry(&self.device, &self.frame_layout, &self.layer_layout, &bloom_src, "bloom-down", wgpu::TextureFormat::Rgba16Float, BlendMode::Replace, "vs_main", "fs_down")?;
        let new_bloom_up = build_pipeline_entry(&self.device, &self.frame_layout, &self.layer_layout, &bloom_src, "bloom-up", wgpu::TextureFormat::Rgba16Float, BlendMode::Add, "vs_main", "fs_up")?;
        let new_bloom_combine = build_pipeline_entry(&self.device, &self.frame_layout, &self.transition_layout, &bloom_combine_src, "bloom-combine", wgpu::TextureFormat::Rgba16Float, BlendMode::Replace, "vs_main", "fs_main")?;
        let mut new_pipeline_cache = HashMap::with_capacity(self.pipeline_cache.len());
        for ((shader_path, blend), _) in &self.pipeline_cache {
            let rebuilt = std::fs::read_to_string(format!("{}/{}", self.shader_dir, shader_path))
                .with_context(|| format!("read shader {shader_path}"))
                .and_then(|body| build_pipeline(
                    &self.device,
                    &self.frame_layout,
                    &self.layer_layout,
                    &new_common,
                    &body,
                    shader_path,
                    wgpu::TextureFormat::Rgba16Float,
                    *blend,
                ));
            match rebuilt {
                Ok(pipeline) => { new_pipeline_cache.insert((shader_path.clone(), *blend), pipeline); }
                // 坏掉的旧条目丢掉即可，需要时按需重新编译
                Err(e) => eprintln!("[pv-engine] dropping cached shader {shader_path} on reload: {e:#}"),
            }
        }

        self.common_prefix = new_common;
        self.tonemap_pipeline = new_tonemap;
        self.particles = new_particles;
        self.transition_pipeline = new_transition;
        self.bloom_prefilter = new_bloom_prefilter;
        self.bloom_down = new_bloom_down;
        self.bloom_up = new_bloom_up;
        self.bloom_combine = new_bloom_combine;
        self.pipeline_cache = new_pipeline_cache;
        Ok(new_present)
    }

    /// 预览直出：渲染 HDR 链后直接 Tonemap 到窗口 Surface（带等比黑边居中）
    #[cfg(feature = "preview")]
    pub fn render_to_view(
        &mut self,
        shot: &spec::Shot,
        fu: &FrameUniforms,
        tex_cache: &mut HashMap<String, (wgpu::TextureView, f32)>,
        target_view: &wgpu::TextureView,
        win_w: u32,
        win_h: u32,
        present_pipeline: &wgpu::RenderPipeline,
        transition: Option<(&str, f32)>,
    ) -> anyhow::Result<()> {
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pv-preview-enc") });
        let (src_is_a, tonemap_off) = self.encode_hdr_passes(shot, fu, tex_cache, &mut enc, transition, false)?;
        let final_bg = if src_is_a { &self.hdr_a_bg } else { &self.hdr_b_bg };

        // 等比居中视口（Letterbox / Pillarbox）
        let (ww, wh) = (win_w.max(1) as f32, win_h.max(1) as f32);
        let canvas_asp = self.canvas_aspect();
        let win_asp = ww / wh;
        let (vx, vy, vw, vh) = if win_asp > canvas_asp {
            let vw = wh * canvas_asp;
            ((ww - vw) * 0.5, 0.0, vw, wh)
        } else {
            let vh = ww / canvas_asp;
            (0.0, (wh - vh) * 0.5, ww, vh)
        };

        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pv-present"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.05, g: 0.05, b: 0.06, a: 1.0 }),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_viewport(vx, vy, vw, vh, 0.0, 1.0);
            pass.set_pipeline(present_pipeline);
            pass.set_bind_group(0, &self.frame_bg, &[]);
            pass.set_bind_group(1, final_bg, &[tonemap_off]);
            pass.draw(0..3, 0..1);
        }

        self.queue.submit(Some(enc.finish()));
        Ok(())
    }
}

/// 带窗口 Surface 的初始化（与 init 共享 init_from_adapter）
#[cfg(feature = "preview")]
pub fn init_with_surface(
    width: u32,
    height: u32,
    shader_dir: &str,
    window: std::sync::Arc<winit::window::Window>,
) -> anyhow::Result<(Engine, wgpu::Surface<'static>, wgpu::SurfaceConfiguration, wgpu::RenderPipeline)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle_from_env(Box::new(window.clone())));
    let surface = instance.create_surface(window.clone()).context("create_surface failed")?;
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: Some(&surface),
        apply_limit_buckets: false,
    })).context("request_adapter failed")?;

    let eng = init_from_adapter(&adapter, width, height, shader_dir)?;

    let size = window.inner_size();
    let caps = surface.get_capabilities(&adapter);
    anyhow::ensure!(!caps.formats.is_empty(), "surface reports no texture formats");
    // output_tonemap.wgsl 已内置 lin2srgb，优先非 sRGB Surface 格式避免双重 Gamma
    let format = caps.formats.iter().copied()
        .find(|f| matches!(f, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm))
        .unwrap_or(caps.formats[0]);
    let config = wgpu::SurfaceConfiguration {
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        format,
        color_space: wgpu::SurfaceColorSpace::Auto,
        width: size.width.max(1),
        height: size.height.max(1),
        present_mode: wgpu::PresentMode::AutoVsync,
        alpha_mode: caps.alpha_modes[0],
        view_formats: vec![],
        desired_maximum_frame_latency: 2,
    };
    surface.configure(&eng.device, &config);

    let present_pipeline = eng.build_present_pipeline(format)?;
    Ok((eng, surface, config, present_pipeline))
}
fn transition_mode(kind: &str) -> f32 {
    match kind.to_ascii_lowercase().as_str() {
        "" | "flash" => 0.0,
        "cross" | "dissolve" => 1.0,
        "wipe" => 2.0,
        "slide" => 3.0,
        "radial" | "radial_blur" | "radial_flash" => 4.0,
        "chroma" | "chroma_push" | "dispersion" => 5.0,
        _ => 0.0,
    }
}
pub fn calc_padded_bytes_per_row(width: u32) -> (u32, u32) {
    let unpadded = width * 4; let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    (unpadded, unpadded.div_ceil(align) * align) }
pub fn copy_unpadded_frame(mapped: &[u8], width: u32, height: u32, padded: u32, dst: &mut Vec<u8>) {
    let unpadded = width * 4;
    let total = (unpadded * height) as usize;
    dst.clear();
    dst.reserve(total);
    if padded == unpadded {
        dst.extend_from_slice(&mapped[..total]);
        return;
    }
    for row in 0..height as usize {
        let s = row * padded as usize;
        dst.extend_from_slice(&mapped[s..s + unpadded as usize]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mipmaps_downsample_in_linear_premultiplied_space() {
        let src = image::RgbaImage::from_raw(2, 1, vec![255, 0, 0, 0, 0, 0, 255, 255]).unwrap();
        let dst = downsample_srgb_alpha_premultiplied(&src, 1, 1);
        assert_eq!(dst.get_pixel(0, 0).0, [0, 0, 255, 128]);

        let src = image::RgbaImage::from_raw(2, 1, vec![0, 0, 0, 255, 255, 255, 255, 255]).unwrap();
        let dst = downsample_srgb_alpha_premultiplied(&src, 1, 1);
        assert_eq!(dst.get_pixel(0, 0).0, [188, 188, 188, 255]);
    }

    #[test]
    fn mip_downsample_handles_odd_widths() {
        // x1.ceil() 会越过源宽度（如 5795 → 2897），采样循环必须钳制
        let src = image::RgbaImage::from_pixel(5795, 1, image::Rgba([10, 20, 30, 255]));
        let dst = downsample_srgb_alpha_premultiplied(&src, 2897, 1);
        assert_eq!(dst.dimensions(), (2897, 1));
    }

    #[test]
    fn transition_kind_mapping() {
        assert_eq!(transition_mode(""), 0.0);
        assert_eq!(transition_mode("flash"), 0.0);
        assert_eq!(transition_mode("WIPE"), 2.0);
        assert_eq!(transition_mode("radial_blur"), 4.0);
        assert_eq!(transition_mode("chroma_push"), 5.0);
        assert_eq!(transition_mode("unknown-kind"), 0.0);
    }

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

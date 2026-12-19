use anyhow::Context;
use clap::{Parser, Subcommand};
use std::collections::HashMap;
use std::time::Instant;
mod audio; mod export; mod gpu; mod particles; mod spec; mod uniforms;
#[cfg(feature = "preview")] mod preview;
use uniforms::FrameUniforms;

#[derive(Parser)] #[command(name = "pv-engine", version)]
struct Cli { #[command(subcommand)] cmd: Cmd }
#[derive(Subcommand)]
enum Cmd {
    Render {#[arg(long, default_value = "scene.json")] scene: String, #[arg(long)] frame: Option<u32>, #[arg(long)] out: Option<String>, #[arg(long)] transparent: bool, #[arg(long, default_value = "renders")] out_dir: String, #[arg(long)] assets_dir: Option<String> },
    CheckShaders {#[arg(long, default_value = "shaders")] dir: String },
    #[cfg(feature = "preview")]
    Preview { #[arg(long, default_value = "scene.json")] scene: String, #[arg(long, default_value_t = 0)] frame: u32, #[arg(long)] transparent: bool, #[arg(long, default_value = "renders")] out_dir: String, #[arg(long)] assets_dir: Option<String> },
}
fn main() -> anyhow::Result<()> { let cli = Cli::parse(); match cli.cmd { Cmd::CheckShaders { dir } => check_shaders(&dir), Cmd::Render { scene, frame, out, transparent, out_dir, assets_dir } => render(&scene, frame, out, transparent, &out_dir, assets_dir.as_deref()), #[cfg(feature = "preview")] Cmd::Preview { scene, frame, transparent, out_dir, assets_dir } => preview::run(&scene, frame, transparent, &out_dir, assets_dir.as_deref()) } }

fn check_shaders(dir: &str) -> anyhow::Result<()> {
    let (w, h) = (64u32, 64u32);
    let mut eng = gpu::init(w, h, dir)?;
    let mut paths: Vec<String> = Vec::new();
    for e in std::fs::read_dir(dir)? { let e = e?; let n = e.file_name().to_string_lossy().to_string(); if n.ends_with(".wgsl") && n != "common.wgsl" && n != "output_tonemap.wgsl" && n != "snow_sim.wgsl" && n != "snow_draw.wgsl" && n != "transition.wgsl" { paths.push(n); } }
    paths.sort();
    for p in &paths { let _ = eng.get_pipeline(p)?; println!("OK {p}"); }
    // gpu::init 已编译校验这三个，只是不经过 get_pipeline
    for p in ["output_tonemap.wgsl", "snow_sim.wgsl", "snow_draw.wgsl", "transition.wgsl"] { println!("OK {p} (via gpu::init)"); }
    println!("{} shaders compiled", paths.len() + 4);
    Ok(()) }
pub(crate) fn resolve(base: &str, p: &str) -> String { if base.is_empty() { return p.to_string(); } if std::path::Path::new(p).is_absolute() { p.to_string() } else { format!("{base}/{p}") } }

/// 着色器目录：优先场景旁的 shaders/，其次当前目录，最后 assets-dir 下的 shaders/
pub(crate) fn find_shader_dir(base: &str, assets_dir: Option<&str>) -> String {
    let mut cands = vec![resolve(base, "shaders"), "shaders".to_string()];
    if let Some(a) = assets_dir { cands.push(resolve(a, "shaders")); }
    cands.into_iter().find(|p| std::path::Path::new(p).is_dir()).unwrap_or_else(|| resolve(base, "shaders"))
}


pub(crate) fn build_frame_uniforms(
    scene: &spec::Scene,
    shot: &spec::Shot,
    t: f32,
    shot_t: f32,
    feats: &[audio::FrameFeat],
    frame: usize,
    transparent: bool,
) -> FrameUniforms {
    let (coff, cz) = match &shot.camera {
        Some(c) => (c.eval_offset(shot_t), c.eval_zoom(shot_t)),
        None => ([0.0, 0.0], 1.0),
    };
    let f = feats.get(frame).copied().unwrap_or_default();
    FrameUniforms {
        res_x: scene.canvas.width as f32,
        res_y: scene.canvas.height as f32,
        time: t,
        shot_time: shot_t,
        dt: 1.0 / scene.canvas.fps,
        frame: frame as u32,
        audio_bass: f.bass,
        audio_mid: f.mid,
        audio_high: f.high,
        beat_pulse: f.pulse,
        cam_x: coff[0],
        cam_y: coff[1],
        camera_zoom: cz,
        transparent_out: if transparent { 1 } else { 0 },
    }
}

fn render(scene_path: &str, only_frame: Option<u32>, out_arg: Option<String>, transparent_flag: bool, out_dir: &str, assets_dir: Option<&str>) -> anyhow::Result<()> {
    let scene = spec::load_scene(scene_path)?;
    let base = std::path::Path::new(scene_path).parent().map(|p| p.to_string_lossy().to_string()).unwrap_or_default();
    // 资产根目录：--assets-dir 优先，否则沿用场景文件所在目录
    let asset_base = assets_dir.map(|s| s.to_string()).unwrap_or_else(|| base.clone());
    let fps = scene.canvas.fps; let total = (scene.canvas.duration * fps).round() as usize;
    let feats = match &scene.audio { Some(ac) => { let p = resolve(&asset_base, &ac.path); audio::analyze(Some(&p), fps, ac.fft_size, ac.smoothing, ac.start_offset, total) }, None => vec![audio::FrameFeat::default(); total] };
    let shader_dir = find_shader_dir(&base, assets_dir);
    let transparent = scene.canvas.transparent_output || transparent_flag;
    let mut eng = gpu::init(scene.canvas.width, scene.canvas.height, &shader_dir)?;
    let mut tex_cache: HashMap<String, (wgpu::TextureView, f32)> = HashMap::new();

    if let Some(f) = only_frame {
        let bytes = render_one(&mut eng, &scene, &asset_base, f as usize, &feats, transparent, &mut tex_cache)?;
        let out = out_arg.unwrap_or_else(|| format!("{out_dir}/check_{f}.png"));
        if let Some(parent) = std::path::Path::new(&out).parent() { if !parent.as_os_str().is_empty() { std::fs::create_dir_all(parent)?; } }
        let img = image::RgbaImage::from_raw(scene.canvas.width, scene.canvas.height, bytes).context("frame size mismatch")?;
        img.save(&out)?; println!("wrote {out}"); return Ok(()); }

    std::fs::create_dir_all(out_dir)?;
    let mut sink = if transparent {
        export::FfmpegSink::start(&export::prores_args(scene.canvas.width, scene.canvas.height, fps, &format!("{out_dir}/preview_fx.mov")))?
    } else {
        let audio_arg = scene.audio.as_ref().map(|ac| (resolve(&asset_base, &ac.path), ac.start_offset));
        export::FfmpegSink::start(&export::mp4_args(
            scene.canvas.width,
            scene.canvas.height,
            fps,
            audio_arg.as_ref().map(|(p, off)| (p.as_str(), *off)),
            scene.canvas.duration,
            &format!("{out_dir}/preview.mp4"),
        ))?
    };

    // 预先把所有图层的纹理路径解析好，避免每帧 shot.clone()
    let mut resolved_shots = scene.shots.clone();
    for s in &mut resolved_shots {
        for l in &mut s.layers {
            if let Some(tp) = &l.texture {
                l.texture = Some(resolve(&asset_base, tp));
            }
        }
    }

    let mut frame_buf: Vec<u8> = Vec::with_capacity(scene.canvas.width as usize * scene.canvas.height as usize * 4);
    let mut pending: Option<gpu::ReadTicket> = None;

    let t0 = Instant::now();
    for f in 0..total {
        let t = f as f32 / fps;
        let idx = resolved_shots
            .iter()
            .position(|s| t >= s.start && t < s.end)
            .unwrap_or(resolved_shots.len() - 1);
        let shot = &resolved_shots[idx];
        let shot_t = (t - shot.start).max(0.0);
        let fu = build_frame_uniforms(&scene, shot, t, shot_t, &feats, f, transparent);

        let transition = shot.transition.as_ref()
            .filter(|tr| tr.dur > 0.0 && shot_t < tr.dur && idx > 0)
            .map(|tr| (tr.kind.as_str(), (shot_t / tr.dur).clamp(0.0, 1.0)));

        // 下一帧若进入带转场的新镜头，本帧是尾帧：缓存 HDR 供转场
        let capture_tail = if f + 1 < total {
            let nt = (f + 1) as f32 / fps;
            let nidx = resolved_shots.iter().position(|s| nt >= s.start && nt < s.end).unwrap_or(resolved_shots.len() - 1);
            nidx != idx && resolved_shots[nidx].transition.as_ref().is_some_and(|tr| tr.dur > 0.0)
        } else { false };

        // 提交第 f 帧到 slot = f % 2（GPU 立刻开始干活）
        let ticket = eng.submit_shot(shot, &fu, &mut tex_cache, f % 2, transition, capture_tail)?;

        // GPU 算第 f 帧的同时，CPU 回收并写第 f - 1 帧到 FFmpeg
        if let Some(prev_ticket) = pending.replace(ticket) {
            eng.collect_readback(prev_ticket, &mut frame_buf)?;
            sink.write_frame(&frame_buf)?;
        }
        if f % 48 == 0 {
            eprintln!("[pv-engine] frame {f}/{total} {:.1}s", t0.elapsed().as_secs_f32());
        }
    }
    // 冲刷最后一帧
    if let Some(last_ticket) = pending.take() {
        eng.collect_readback(last_ticket, &mut frame_buf)?;
        sink.write_frame(&frame_buf)?;
    }
    sink.finish()?;
    eprintln!("[pv-engine] done {} frames in {:.1}s", total, t0.elapsed().as_secs_f32());
    Ok(())
}

fn render_shot_bytes(eng: &mut gpu::Engine, scene: &spec::Scene, base: &str, shot: &spec::Shot, t: f32, shot_t: f32, feats: &[audio::FrameFeat], frame: usize, transparent: bool, tex_cache: &mut HashMap<String, (wgpu::TextureView, f32)>, transition: Option<(&str, f32)>) -> anyhow::Result<Vec<u8>> {
    let fu = build_frame_uniforms(scene, shot, t, shot_t, feats, frame, transparent);
    let mut s2 = shot.clone();
    for l in s2.layers.iter_mut() { if let Some(tp) = &l.texture { l.texture = Some(resolve(base, tp)); } }
    let mut buf = Vec::new();
    match transition {
        Some((kind, u)) => eng.render_shot_sync_transition(&s2, &fu, tex_cache, &mut buf, kind, u)?,
        None => eng.render_shot_sync(&s2, &fu, tex_cache, &mut buf)?,
    }
    Ok(buf) }

fn render_one(eng: &mut gpu::Engine, scene: &spec::Scene, base: &str, frame: usize, feats: &[audio::FrameFeat], transparent: bool, tex_cache: &mut HashMap<String, (wgpu::TextureView, f32)>) -> anyhow::Result<Vec<u8>> {
    let t = frame as f32 / scene.canvas.fps;
    let idx = scene.shots.iter().position(|s| t >= s.start && t < s.end).unwrap_or(scene.shots.len() - 1);
    let shot = &scene.shots[idx];
    let shot_t = (t - shot.start).max(0.0);
    // 转场：先把上一镜头尾帧留在 HDR 缓冲，再由 GPU 转场 Pass 混合
    if let Some(tr) = shot.transition.as_ref().filter(|tr| tr.dur > 0.0 && shot_t < tr.dur && idx > 0) {
        let prev = &scene.shots[idx - 1];
        let p_end = (prev.end - 1.0 / scene.canvas.fps).max(prev.start);
        let p_frame = (p_end * scene.canvas.fps).round() as usize;
        let pfu = build_frame_uniforms(scene, prev, p_end, p_end - prev.start, feats, p_frame, transparent);
        let mut p2 = prev.clone();
        for l in p2.layers.iter_mut() { if let Some(tp) = &l.texture { l.texture = Some(resolve(base, tp)); } }
        eng.capture_shot_hdr(&p2, &pfu, tex_cache)?;
        let u = (shot_t / tr.dur).clamp(0.0, 1.0);
        let kind = if tr.kind.is_empty() { "flash" } else { tr.kind.as_str() };
        return render_shot_bytes(eng, scene, base, shot, t, shot_t, feats, frame, transparent, tex_cache, Some((kind, u)));
    }
    render_shot_bytes(eng, scene, base, shot, t, shot_t, feats, frame, transparent, tex_cache, None)
}

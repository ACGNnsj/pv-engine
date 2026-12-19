use anyhow::Context;
use clap::{Parser, Subcommand};
use std::collections::HashMap;
use std::time::Instant;
mod audio; mod export; mod gpu; mod particles; mod spec; mod uniforms;
use uniforms::FrameUniforms;

#[derive(Parser)] #[command(name = "pv-engine", version)]
struct Cli { #[command(subcommand)] cmd: Cmd }
#[derive(Subcommand)]
enum Cmd {
    Render {#[arg(long, default_value = "scene.json")] scene: String, #[arg(long)] frame: Option<u32>, #[arg(long)] out: Option<String>, #[arg(long)] transparent: bool, #[arg(long, default_value = "renders")] out_dir: String },
    CheckShaders {#[arg(long, default_value = "shaders")] dir: String },
}
fn main() -> anyhow::Result<()> { let cli = Cli::parse(); match cli.cmd { Cmd::CheckShaders { dir } => check_shaders(&dir), Cmd::Render { scene, frame, out, transparent, out_dir } => render(&scene, frame, out, transparent, &out_dir) } }

fn check_shaders(dir: &str) -> anyhow::Result<()> {
    let (w, h) = (64u32, 64u32);
    let mut eng = gpu::init(w, h, dir)?;
    let mut paths: Vec<String> = Vec::new();
    for e in std::fs::read_dir(dir)? { let e = e?; let n = e.file_name().to_string_lossy().to_string(); if n.ends_with(".wgsl") && n != "common.wgsl" && n != "output_tonemap.wgsl" && n != "snow_sim.wgsl" && n != "snow_draw.wgsl" { paths.push(n); } }
    paths.sort();
    for p in &paths { let _ = eng.get_pipeline(p)?; println!("OK {p}"); }
    println!("{} shaders compiled", paths.len());
    Ok(()) }
fn resolve(base: &str, p: &str) -> String { if base.is_empty() { return p.to_string(); } if std::path::Path::new(p).is_absolute() { p.to_string() } else { format!("{base}/{p}") } }
fn render(scene_path: &str, only_frame: Option<u32>, out_arg: Option<String>, transparent_flag: bool, out_dir: &str) -> anyhow::Result<()> {
    let scene = spec::load_scene(scene_path)?;
    let base = std::path::Path::new(scene_path).parent().map(|p| p.to_string_lossy().to_string()).unwrap_or_default();
    let fps = scene.canvas.fps; let total = (scene.canvas.duration * fps).round() as usize;
    let feats = match &scene.audio { Some(ac) => { let p = resolve(&base, &ac.path); audio::analyze(Some(&p), fps, ac.fft_size, ac.smoothing, ac.start_offset, total) }, None => vec![audio::FrameFeat::default(); total] };
    let shader_dir = resolve(&base, "shaders");
    let transparent = scene.canvas.transparent_output || transparent_flag;
    let mut eng = gpu::init(scene.canvas.width, scene.canvas.height, &shader_dir)?;
    let mut tex_cache: HashMap<String, (wgpu::TextureView, f32)> = HashMap::new();

    let mut prev_tail_cache: Option<(usize, Vec<u8>)> = None;

    if let Some(f) = only_frame {
        let bytes = render_one(&mut eng, &scene, &base, f as usize, &feats, transparent, &mut tex_cache, &mut prev_tail_cache)?;
        let out = out_arg.unwrap_or_else(|| format!("{out_dir}/check_{f}.png"));
        if let Some(parent) = std::path::Path::new(&out).parent() { if !parent.as_os_str().is_empty() { std::fs::create_dir_all(parent)?; } }
        let img = image::RgbaImage::from_raw(scene.canvas.width, scene.canvas.height, bytes).context("frame size mismatch")?;
        img.save(&out)?; println!("wrote {out}"); return Ok(()); }

    std::fs::create_dir_all(out_dir)?;
    let mut sink = if transparent {
        export::FfmpegSink::start(&export::prores_args(scene.canvas.width, scene.canvas.height, fps, &format!("{out_dir}/preview_fx.mov")))?
    } else {
        let audio_arg = scene.audio.as_ref().map(|ac| (resolve(&base, &ac.path), ac.start_offset));
        export::FfmpegSink::start(&export::mp4_args(
            scene.canvas.width,
            scene.canvas.height,
            fps,
            audio_arg.as_ref().map(|(p, off)| (p.as_str(), *off)),
            scene.canvas.duration,
            &format!("{out_dir}/preview.mp4"),
        ))?
    };
    let t0 = Instant::now();
    for f in 0..total {
        let bytes = render_one(&mut eng, &scene, &base, f, &feats, transparent, &mut tex_cache, &mut prev_tail_cache)?;
        sink.write_frame(&bytes)?;
        if f % 48 == 0 { eprintln!("[pv-engine] frame {f}/{total} {:.1}s", t0.elapsed().as_secs_f32()); }
    }
    sink.finish()?;
    eprintln!("[pv-engine] done {} frames in {:.1}s", total, t0.elapsed().as_secs_f32());
    Ok(()) }

fn render_shot_bytes(eng: &mut gpu::Engine, scene: &spec::Scene, base: &str, shot: &spec::Shot, t: f32, shot_t: f32, feats: &[audio::FrameFeat], frame: usize, transparent: bool, tex_cache: &mut HashMap<String, (wgpu::TextureView, f32)>) -> anyhow::Result<Vec<u8>> {
    let (coff, cz) = match &shot.camera { Some(c) => (c.eval_offset(shot_t), c.eval_zoom(shot_t)), None => ([0.0, 0.0], 1.0) };
    let f = feats.get(frame).copied().unwrap_or_default();
    let fu = FrameUniforms { res_x: scene.canvas.width as f32, res_y: scene.canvas.height as f32, time: t, shot_time: shot_t, dt: 1.0 / scene.canvas.fps, frame: frame as u32, audio_bass: f.bass, audio_mid: f.mid, audio_high: f.high, beat_pulse: f.pulse, cam_x: coff[0], cam_y: coff[1], camera_zoom: cz, transparent_out: if transparent { 1 } else { 0 } };
    let mut s2 = shot.clone();
    for l in s2.layers.iter_mut() { if let Some(tp) = &l.texture { l.texture = Some(resolve(base, tp)); } }
    eng.render_shot(&s2, &fu, tex_cache)?;
    eng.readback() }

fn blend_frames(prev: &[u8], cur: &[u8], kind: &str, u: f32, w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![0u8; w * h * 4];
    let lerp = |a: u8, b: u8, k: f32| -> u8 { (a as f32 + (b as f32 - a as f32) * k).clamp(0.0, 255.0) as u8 };
    match kind {
        "slide" => { let off = (u * w as f32) as i32;
            for y in 0..h { for x in 0..w {
                let i = (y * w + x) * 4;
                let xp = x as i32 - off;
                let xc = x as i32 + w as i32 - off;
                if xp >= 0 { let j = (y * w + xp as usize) * 4; out[i..i + 4].copy_from_slice(&prev[j..j + 4]); }
                else if xc < w as i32 { let j = (y * w + xc as usize) * 4; out[i..i + 4].copy_from_slice(&cur[j..j + 4]); } } } }
        "wipe" => { let edge = (u * w as f32) as i32; let soft = ((w / 24).max(2)) as f32;
            for y in 0..h { for x in 0..w {
                let i = (y * w + x) * 4;
                let k = (((x as i32 - edge) as f32) / soft).clamp(0.0, 1.0);
                for c in 0..4 { out[i + c] = lerp(prev[i + c], cur[i + c], k); } } } }
        "cross" => { for i in 0..out.len() { out[i] = lerp(prev[i], cur[i], u); } }
        _ => {
            for px in (0..out.len()).step_by(4) {
                for c in 0..3 {
                    out[px + c] = if u < 0.5 {
                        lerp(prev[px + c], 255, u * 2.0)
                    } else {
                        lerp(255, cur[px + c], (u - 0.5) * 2.0)
                    };
                }
                // Alpha 通道按原透明度插值，不向 255 闪白
                out[px + 3] = lerp(prev[px + 3], cur[px + 3], u);
            }
        }
    }
    out }

fn render_one(eng: &mut gpu::Engine, scene: &spec::Scene, base: &str, frame: usize, feats: &[audio::FrameFeat], transparent: bool, tex_cache: &mut HashMap<String, (wgpu::TextureView, f32)>, prev_tail_cache: &mut Option<(usize, Vec<u8>)>) -> anyhow::Result<Vec<u8>> {
    let t = frame as f32 / scene.canvas.fps;
    let idx = scene.shots.iter().position(|s| t >= s.start && t < s.end).unwrap_or(scene.shots.len() - 1);
    let shot = &scene.shots[idx];
    let shot_t = (t - shot.start).max(0.0);
    let mut bytes = render_shot_bytes(eng, scene, base, shot, t, shot_t, feats, frame, transparent, tex_cache)?;
    if let Some(tr) = &shot.transition {
        let dur = if tr.dur > 0.0 { tr.dur } else { 0.0 };
        if dur > 0.0 && shot_t < dur && idx > 0 {
            let prev_idx = idx - 1;
            let need_render = !matches!(prev_tail_cache.as_ref(), Some((cached_idx, _)) if *cached_idx == prev_idx);
            if need_render {
                let prev = &scene.shots[prev_idx];
                let p_end = (prev.end - 1.0 / scene.canvas.fps).max(prev.start);
                let p_frame = (p_end * scene.canvas.fps).round() as usize;
                let rendered = render_shot_bytes(eng, scene, base, prev, p_end, p_end - prev.start, feats, p_frame, transparent, tex_cache)?;
                *prev_tail_cache = Some((prev_idx, rendered));
            }
            let pb = prev_tail_cache.as_ref().unwrap().1.as_slice();
            let u = (shot_t / dur).clamp(0.0, 1.0);
            let kind = if tr.kind.is_empty() { "flash" } else { tr.kind.as_str() };
            bytes = blend_frames(pb, &bytes, kind, u, scene.canvas.width as usize, scene.canvas.height as usize);
        } }
    Ok(bytes) }

use anyhow::Context;
use notify::{Event, RecursiveMode, Watcher};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, KeyEvent, Modifiers, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

use crate::{audio, build_frame_uniforms, gpu, resolve, spec};

struct ReloadEvent {
    is_shader: bool,
    is_scene: bool,
    is_texture: bool,
}

struct PreviewAudio {
    _stream: rodio::MixerDeviceSink,
    player: rodio::Player,
}

struct PreviewState {
    window: Arc<Window>,
    eng: gpu::Engine,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    present_pipeline: wgpu::RenderPipeline,
    tex_cache: HashMap<String, (wgpu::TextureView, f32)>,
    cached_trans_prev: Option<usize>,
}

struct App {
    scene_path: String,
    asset_base: String,
    shader_dir: String,
    out_dir: String,
    transparent: bool,
    scene: spec::Scene,
    resolved_shots: Vec<spec::Shot>,
    feats: Vec<audio::FrameFeat>,
    total: usize,

    playing: bool,
    cur_frame: usize,
    play_anchor_time: Instant,
    play_anchor_frame: usize,
    modifiers: Modifiers,
    needs_redraw: bool,
    audio_path: Option<String>,
    audio_player: Option<PreviewAudio>,
    scale: f32,
    muted: bool,
    loop_in: Option<usize>,
    loop_out: Option<usize>,

    rx_fs: mpsc::Receiver<ReloadEvent>,
    _watcher: notify::RecommendedWatcher,
    watched_tex_dirs: Vec<PathBuf>,
    pending_reload: Option<(Instant, bool, bool, bool)>,

    state: Option<PreviewState>,
}

impl App {
    fn resolve_shots(scene: &spec::Scene, base: &str) -> Vec<spec::Shot> {
        let mut shots = scene.shots.clone();
        for s in &mut shots {
            for l in &mut s.layers {
                if let Some(tp) = &l.texture {
                    l.texture = Some(resolve(base, tp));
                }
                if let Some(seq) = &mut l.sequence {
                    seq.pattern = resolve(base, &seq.pattern);
                }
            }
        }
        shots
    }

    fn render_size(scene: &spec::Scene, scale: f32) -> (u32, u32) {
        let width = ((scene.canvas.width as f32 * scale).round() as u32).max(64);
        let height = ((scene.canvas.height as f32 * scale).round() as u32).max(64);
        (width, height)
    }

    fn reanchor_playback(&mut self) {
        self.play_anchor_time = Instant::now();
        self.play_anchor_frame = self.cur_frame;
        self.seek_audio(self.cur_frame);
        self.sync_audio_playback();
    }

    fn sync_texture_watches(&mut self) {
        let mut dirs = Vec::new();
        for path in self.texture_paths() {
            if let Some(dir) = Path::new(&path).parent().map(Path::to_path_buf) {
                if !dirs.contains(&dir) {
                    dirs.push(dir);
                }
            }
        }
        for dir in dirs {
            if !self.watched_tex_dirs.contains(&dir) {
                match self._watcher.watch(&dir, RecursiveMode::NonRecursive) {
                    Ok(()) => self.watched_tex_dirs.push(dir),
                    Err(e) => eprintln!("[preview] texture watch failed for {}: {e}", dir.display()),
                }
            }
        }
    }

    fn reload_scene(&mut self) {
        if let Some(ap) = &self.audio_player {
            ap.player.pause();
        }
        self.play_anchor_time = Instant::now();
        self.play_anchor_frame = self.cur_frame;

        match spec::load_scene(&self.scene_path) {
            Ok(new_scene) => {
                let fps = new_scene.canvas.fps;
                let total = (new_scene.canvas.duration * fps).round().max(1.0) as usize;
                let feats = match &new_scene.audio {
                    Some(ac) => {
                        let p = resolve(&self.asset_base, &ac.path);
                        audio::analyze(Some(&p), fps, ac.fft_size, ac.smoothing, ac.start_offset, total)
                    }
                    None => vec![audio::FrameFeat::default(); total],
                };
                let resolved_shots = Self::resolve_shots(&new_scene, &self.asset_base);
                let (width, height) = Self::render_size(&new_scene, self.scale);
                let rebuild_state = self.state.as_ref().is_some_and(|st| {
                    st.eng.width != width || st.eng.height != height
                });
                let rebuilt_state = if rebuild_state {
                    let Some(window) = self.state.as_ref().map(|st| st.window.clone()) else {
                        self.reanchor_playback();
                        return;
                    };
                    match gpu::init_with_surface(width, height, &self.shader_dir, window) {
                        Ok(rebuilt) => Some(rebuilt),
                        Err(e) => {
                            eprintln!("[preview] canvas resize failed (keeping previous): {e:#}");
                            self.reanchor_playback();
                            return;
                        }
                    }
                } else {
                    None
                };

                self.resolved_shots = resolved_shots;
                self.scene = new_scene;
                self.feats = feats;
                self.total = total;
                self.cur_frame = self.cur_frame.min(self.total.saturating_sub(1));
                if let Some((eng, surface, config, present_pipeline)) = rebuilt_state {
                    if let Some(st) = &mut self.state {
                        st.eng = eng;
                        st.surface = surface;
                        st.config = config;
                        st.present_pipeline = present_pipeline;
                        st.tex_cache.clear();
                        st.eng.tex_bg_cache.clear();
                        st.cached_trans_prev = None;
                    }
                }
                if let Some(st) = &mut self.state {
                    st.cached_trans_prev = None;
                    st.eng.set_audio_features(&self.feats);
                }
                let new_audio = self.scene.audio.as_ref().map(|ac| resolve(&self.asset_base, &ac.path));
                if new_audio != self.audio_path {
                    self.audio_path = new_audio;
                    self.audio_player = None;
                    self.ensure_audio();
                }
                self.sync_texture_watches();
                self.preload_textures();
                self.reanchor_playback();
                self.needs_redraw = true;
                eprintln!("[preview] reloaded scene: {}", self.scene_path);
            }
            Err(e) => {
                eprintln!("[preview] scene reload error (keeping previous): {e:#}");
                self.reanchor_playback();
            }
        }
    }

    fn reload_shaders(&mut self) {
        if let Some(st) = &mut self.state {
            match st.eng.reload_shaders(st.config.format) {
                Ok(new_present) => {
                    st.present_pipeline = new_present;
                    st.cached_trans_prev = None;
                    self.needs_redraw = true;
                    eprintln!("[preview] reloaded shaders");
                }
                Err(e) => eprintln!("[preview] shader reload error (keeping previous): {e:#}"),
            }
        }
    }

    fn jump_to(&mut self, frame: usize) {
        self.cur_frame = frame.min(self.total.saturating_sub(1));
        self.play_anchor_time = Instant::now();
        self.play_anchor_frame = self.cur_frame;
        self.needs_redraw = true;
        self.seek_audio(self.cur_frame);
        self.sync_audio_playback();
    }

    /// 打开音频输出并挂载当前场景的音轨（无音频设备时只告警）
    fn ensure_audio(&mut self) {
        if self.audio_player.is_some() { return; }
        let Some(path) = self.audio_path.clone() else { return };
        match rodio::DeviceSinkBuilder::open_default_sink() {
            Ok(stream) => {
                let player = rodio::Player::connect_new(stream.mixer());
                match std::fs::File::open(&path) {
                    Ok(file) => match rodio::Decoder::new(file) {
                        Ok(dec) => {
                            player.append(dec);
                            player.pause();
                            player.set_volume(if self.muted { 0.0 } else { 1.0 });
                            self.audio_player = Some(PreviewAudio { _stream: stream, player });
                            self.sync_audio_playback();
                        }
                        Err(e) => eprintln!("[preview] audio decode failed: {e}"),
                    },
                    Err(e) => eprintln!("[preview] audio open failed: {e}"),
                }
            }
            Err(e) => eprintln!("[preview] audio output unavailable: {e}"),
        }
    }

    fn seek_audio(&self, frame: usize) {
        let Some(ap) = &self.audio_player else { return };
        if ap.player.empty() {
            let Some(path) = &self.audio_path else { return };
            match std::fs::File::open(path) {
                Ok(file) => match rodio::Decoder::new(file) {
                    Ok(decoder) => {
                        ap.player.append(decoder);
                        ap.player.set_volume(if self.muted { 0.0 } else { 1.0 });
                        if self.playing { ap.player.play(); } else { ap.player.pause(); }
                    }
                    Err(e) => {
                        eprintln!("[preview] audio decode failed: {e}");
                        return;
                    }
                },
                Err(e) => {
                    eprintln!("[preview] audio open failed: {e}");
                    return;
                }
            }
        }
        // 音频文件从 start_offset 处对应画面第 0 帧（与音频分析一致）
        let offset = self.scene.audio.as_ref().map_or(0.0, |a| a.start_offset.max(0.0)) as f64;
        let secs = offset + frame as f64 / self.scene.canvas.fps.max(1.0) as f64;
        if let Err(e) = ap.player.try_seek(Duration::from_secs_f64(secs)) {
            eprintln!("[preview] audio seek failed: {e}");
        }
    }

    fn sync_audio_playback(&self) {
        let Some(ap) = &self.audio_player else { return };
        if self.playing { ap.player.play(); } else { ap.player.pause(); }
    }

    /// [ / ]：跳到上一/下一镜头起点
    fn jump_to_shot_boundary(&mut self, forward: bool) {
        let fps = self.scene.canvas.fps;
        let t = self.cur_frame as f32 / fps;
        let idx = self.resolved_shots.iter().position(|s| t >= s.start && t < s.end).unwrap_or(0);
        let target_sec = if forward {
            self.resolved_shots.get(idx + 1).map(|s| s.start).unwrap_or(t)
        } else if t - self.resolved_shots[idx].start > 0.25 {
            self.resolved_shots[idx].start
        } else if idx > 0 {
            self.resolved_shots[idx - 1].start
        } else {
            t
        };
        self.jump_to((target_sec * fps).round() as usize);
    }

    fn save_snapshot(&mut self) {
        let Some(st) = &mut self.state else { return };
        let fps = self.scene.canvas.fps;
        let t = self.cur_frame as f32 / fps;
        let idx = self.resolved_shots.iter().position(|s| t >= s.start && t < s.end).unwrap_or(self.resolved_shots.len() - 1);
        let shot = &self.resolved_shots[idx];
        let shot_t = (t - shot.start).max(0.0);
        let mut fu = build_frame_uniforms(&self.scene, shot, t, shot_t, &self.feats, self.cur_frame, self.transparent);
        fu.res_x = st.eng.width as f32;
        fu.res_y = st.eng.height as f32;
        let transition = prepare_transition(st, &self.scene, &self.resolved_shots, &self.feats, idx, shot_t, self.transparent);
        let mut buf = Vec::new();
        let res = match transition {
            Some((kind, u)) => st.eng.render_shot_sync_transition(shot, &fu, &mut st.tex_cache, &mut buf, kind, u),
            None => st.eng.render_shot_sync(shot, &fu, &mut st.tex_cache, &mut buf),
        };
        if let Err(e) = res {
            eprintln!("[preview] snapshot render failed: {e:#}");
            return;
        }
        let _ = std::fs::create_dir_all(&self.out_dir);
        let out = format!("{}/snap_{:04}.png", self.out_dir, self.cur_frame);
        match image::RgbaImage::from_raw(st.eng.width, st.eng.height, buf) {
            Some(img) => {
                if let Err(e) = img.save(&out) {
                    eprintln!("[preview] snapshot save failed: {e:#}");
                } else {
                    eprintln!("[preview] saved {out}");
                }
            }
            None => eprintln!("[preview] snapshot buffer size mismatch"),
        }
    }

    fn texture_paths(&self) -> Vec<String> {
        self.resolved_shots
            .iter()
            .flat_map(|s| s.layers.iter().flat_map(|l| {
                let mut v: Vec<String> = l.texture.iter().cloned().collect();
                if let Some(seq) = &l.sequence { v.extend(seq.all_paths()); }
                v
            }))
            .collect()
    }

    fn preload_textures(&mut self) {
        let paths = self.texture_paths();
        if let Some(st) = &mut self.state {
            if let Err(e) = st.eng.preload_textures(&paths, &mut st.tex_cache) {
                eprintln!("[preview] texture preload failed: {e:#}");
            }
        }
    }

    fn poll_fs_events(&mut self) {
        while let Ok(ev) = self.rx_fs.try_recv() {
            let entry = self.pending_reload.get_or_insert((Instant::now(), false, false, false));
            entry.0 = Instant::now();
            entry.1 |= ev.is_shader;
            entry.2 |= ev.is_scene;
            entry.3 |= ev.is_texture;
        }
        // 80ms 防抖：避免编辑器连续写入触发多次重载
        if let Some((ts, do_shader, do_scene, do_texture)) = self.pending_reload {
            if ts.elapsed() >= Duration::from_millis(80) {
                self.pending_reload = None;
                if do_scene { self.reload_scene(); }
                if do_shader { self.reload_shaders(); }
                if do_texture {
                    if let Some(st) = &mut self.state {
                        st.tex_cache.clear();
                        st.eng.tex_bg_cache.clear();
                        st.cached_trans_prev = None;
                    }
                    self.preload_textures();
                    self.needs_redraw = true;
                }
            }
        }
    }

    fn draw_current(&mut self) {
        let Some(st) = &mut self.state else { return };
        let fps = self.scene.canvas.fps;
        let t = self.cur_frame as f32 / fps;
        let idx = self.resolved_shots.iter().position(|s| t >= s.start && t < s.end).unwrap_or(self.resolved_shots.len() - 1);
        let shot = &self.resolved_shots[idx];
        let shot_t = (t - shot.start).max(0.0);
        let mut fu = build_frame_uniforms(&self.scene, shot, t, shot_t, &self.feats, self.cur_frame, self.transparent);
        fu.res_x = st.eng.width as f32;
        fu.res_y = st.eng.height as f32;
        let transition = prepare_transition(st, &self.scene, &self.resolved_shots, &self.feats, idx, shot_t, self.transparent);

        let frame = match st.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f) | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                st.surface.configure(&st.eng.device, &st.config);
                return;
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => return,
            wgpu::CurrentSurfaceTexture::Validation => {
                eprintln!("[preview] surface validation error");
                return;
            }
        };
        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
        if let Err(e) = st.eng.render_to_view(
            shot, &fu, &mut st.tex_cache, &view, st.config.width, st.config.height, &st.present_pipeline, transition,
        ) {
            eprintln!("[preview] render error (fix shader & save): {e:#}");
            return;
        }
        st.eng.queue.present(frame);

        let tag = if self.playing { "PLAY" } else { "PAUSE" };
        let mute = if self.muted { " [MUTE]" } else { "" };
        let ab = match (self.loop_in, self.loop_out) {
            (Some(a), Some(b)) => format!(" [AB {a}..{b}]"),
            (Some(a), None) => format!(" [A {a}]"),
            (None, Some(b)) => format!(" [B {b}]"),
            _ => String::new(),
        };
        st.window.set_title(&format!(
            "pv-engine | [{tag}]{mute}{ab} frame {}/{} ({:.2}s/{:.2}s) | shot {}",
            self.cur_frame, self.total, t, self.scene.canvas.duration, shot.id
        ));
    }
}

/// 预览用转场：需要时先捕获上一镜头尾帧 HDR，返回 (kind, progress)
fn prepare_transition<'a>(
    st: &mut PreviewState,
    scene: &spec::Scene,
    shots: &'a [spec::Shot],
    feats: &[audio::FrameFeat],
    idx: usize,
    shot_t: f32,
    transparent: bool,
) -> Option<(&'a str, f32)> {
    let tr = shots[idx].transition.as_ref()?;
    if tr.dur <= 0.0 || shot_t >= tr.dur || idx == 0 {
        return None;
    }
    let prev_idx = idx - 1;
    if st.cached_trans_prev != Some(prev_idx) {
        let prev = &shots[prev_idx];
        let fps = scene.canvas.fps;
        let p_end = (prev.end - 1.0 / fps).max(prev.start);
        let p_frame = (p_end * fps).round() as usize;
        let mut pfu = build_frame_uniforms(scene, prev, p_end, p_end - prev.start, feats, p_frame, transparent);
        pfu.res_x = st.eng.width as f32;
        pfu.res_y = st.eng.height as f32;
        if let Err(e) = st.eng.capture_shot_hdr(prev, &pfu, &mut st.tex_cache) {
            eprintln!("[preview] transition tail capture failed: {e:#}");
            return None;
        }
        st.cached_trans_prev = Some(prev_idx);
    }
    let u = (shot_t / tr.dur).clamp(0.0, 1.0);
    let kind = if tr.kind.is_empty() { "flash" } else { tr.kind.as_str() };
    Some((kind, u))
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() { return; }
        let (rw, rh) = App::render_size(&self.scene, self.scale);
        let attrs = Window::default_attributes()
            .with_title("pv-engine preview")
            .with_inner_size(LogicalSize::new(rw.min(1280), rh.min(720)));
        let window = Arc::new(event_loop.create_window(attrs).expect("create window"));
        let (mut eng, surface, config, present_pipeline) = gpu::init_with_surface(
            rw,
            rh,
            &self.shader_dir,
            window.clone(),
        )
        .expect("gpu init_with_surface");
        eng.set_audio_features(&self.feats);
        self.state = Some(PreviewState {
            window,
            eng,
            surface,
            config,
            present_pipeline,
            tex_cache: HashMap::new(),
            cached_trans_prev: None,
        });
        self.needs_redraw = true;
        self.ensure_audio();
        self.preload_textures();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::ModifiersChanged(m) => self.modifiers = m,
            WindowEvent::Resized(size) => {
                if let Some(st) = &mut self.state {
                    st.config.width = size.width.max(1);
                    st.config.height = size.height.max(1);
                    st.surface.configure(&st.eng.device, &st.config);
                    self.needs_redraw = true;
                }
            }
            WindowEvent::KeyboardInput {
                event: KeyEvent { physical_key: PhysicalKey::Code(code), state: ElementState::Pressed, .. },
                ..
            } => {
                let step = if self.modifiers.state().shift_key() {
                    self.scene.canvas.fps.round().max(1.0) as usize
                } else {
                    1
                };
                match code {
                    KeyCode::Escape | KeyCode::KeyQ => event_loop.exit(),
                    KeyCode::Space => {
                        self.playing = !self.playing;
                        // 从 A-B 区间外开始播放时，画面会被拉回区间起点，音频也要跟到同一帧
                        if self.playing {
                            if let Some(lo) = self.loop_in {
                                if self.cur_frame < lo || self.loop_out.is_some_and(|hi| self.cur_frame > hi) {
                                    self.cur_frame = lo;
                                }
                            }
                        }
                        self.play_anchor_time = Instant::now();
                        self.play_anchor_frame = self.cur_frame;
                        self.seek_audio(self.cur_frame);
                        self.sync_audio_playback();
                        self.needs_redraw = true;
                    }
                    KeyCode::ArrowRight => {
                        self.playing = false;
                        self.jump_to(self.cur_frame.saturating_add(step));
                    }
                    KeyCode::ArrowLeft => {
                        self.playing = false;
                        self.jump_to(self.cur_frame.saturating_sub(step));
                    }
                    KeyCode::Home | KeyCode::Digit0 => self.jump_to(0),
                    KeyCode::KeyR => {
                        if let Some(st) = &mut self.state {
                            st.tex_cache.clear();
                            st.eng.tex_bg_cache.clear();
                        }
                        self.reload_scene();
                        self.reload_shaders();
                        self.seek_audio(self.cur_frame);
                    }
                    KeyCode::BracketLeft => {
                        self.playing = false;
                        self.jump_to_shot_boundary(false);
                    }
                    KeyCode::BracketRight => {
                        self.playing = false;
                        self.jump_to_shot_boundary(true);
                    }
                    KeyCode::KeyI => {
                        self.loop_in = Some(self.cur_frame);
                        if self.loop_out.is_some_and(|o| o < self.cur_frame) { self.loop_out = None; }
                        self.reanchor_playback();
                        self.needs_redraw = true;
                    }
                    KeyCode::KeyO => {
                        self.loop_out = Some(self.cur_frame);
                        if self.loop_in.is_some_and(|i| i > self.cur_frame) { self.loop_in = None; }
                        self.reanchor_playback();
                        self.needs_redraw = true;
                    }
                    KeyCode::KeyC => {
                        self.loop_in = None;
                        self.loop_out = None;
                        self.reanchor_playback();
                        self.needs_redraw = true;
                    }
                    KeyCode::KeyM => {
                        self.muted = !self.muted;
                        if let Some(ap) = &self.audio_player {
                            ap.player.set_volume(if self.muted { 0.0 } else { 1.0 });
                        }
                        self.needs_redraw = true;
                    }
                    KeyCode::KeyS => self.save_snapshot(),
                    _ => {}
                }
            }
            WindowEvent::RedrawRequested => {
                self.draw_current();
                self.needs_redraw = false;
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        self.poll_fs_events();
        if self.playing {
            // A-B 循环区间（I/O 设定，C 清除）
            let lo = self.loop_in.unwrap_or(0).min(self.total.saturating_sub(1));
            let hi = self.loop_out
                .map(|o| (o + 1).min(self.total))
                .unwrap_or(self.total)
                .max(lo + 1);
            let span = hi - lo;
            let elapsed = self.play_anchor_time.elapsed().as_secs_f32();
            let base_off = self.play_anchor_frame.saturating_sub(lo) % span;
            let target = lo + (base_off + (elapsed * self.scene.canvas.fps).floor() as usize) % span;
            if target != self.cur_frame {
                if target < self.cur_frame {
                    self.seek_audio(lo);
                }
                self.cur_frame = target;
                self.needs_redraw = true;
            }
            event_loop.set_control_flow(ControlFlow::WaitUntil(Instant::now() + Duration::from_millis(8)));
        } else {
            event_loop.set_control_flow(ControlFlow::WaitUntil(Instant::now() + Duration::from_millis(50)));
        }
        if self.needs_redraw {
            if let Some(st) = &self.state {
                st.window.request_redraw();
            }
        }
    }
}

pub fn run(scene_path: &str, start_frame: u32, transparent_flag: bool, out_dir: &str, assets_dir: Option<&str>, scale: f32) -> anyhow::Result<()> {
    let scene = spec::load_scene(scene_path)?;
    let base = Path::new(scene_path).parent().map(|p| p.to_string_lossy().to_string()).unwrap_or_default();
    let asset_base = assets_dir.map(str::to_string).unwrap_or_else(|| base.clone());
    let shader_dir = crate::find_shader_dir(&base, assets_dir);
    let fps = scene.canvas.fps;
    let total = (scene.canvas.duration * fps).round().max(1.0) as usize;
    let feats = match &scene.audio {
        Some(ac) => {
            let p = resolve(&asset_base, &ac.path);
            audio::analyze(Some(&p), fps, ac.fft_size, ac.smoothing, ac.start_offset, total)
        }
        None => vec![audio::FrameFeat::default(); total],
    };

    let resolved_shots = App::resolve_shots(&scene, &asset_base);
    let audio_path = scene.audio.as_ref().map(|ac| resolve(&asset_base, &ac.path));
    let mut tex_dirs: Vec<std::path::PathBuf> = Vec::new();
    for s in &resolved_shots {
        for l in &s.layers {
            let mut paths: Vec<String> = l.texture.iter().cloned().collect();
            if let Some(seq) = &l.sequence { paths.extend(seq.all_paths()); }
            for tp in &paths {
                if let Some(dir) = Path::new(tp).parent() {
                    if !tex_dirs.iter().any(|d| d == dir) { tex_dirs.push(dir.to_path_buf()); }
                }
            }
        }
    }

    let (tx, rx_fs) = mpsc::channel();
    let scene_file_name = Path::new(scene_path).file_name().map(|s| s.to_os_string());
    let mut watcher = notify::recommended_watcher(move |res: notify::Result<Event>| {
        let Ok(ev) = res else { return };
        let mut is_shader = false;
        let mut is_scene = false;
        let mut is_texture = false;
        for p in &ev.paths {
            if p.extension().is_some_and(|e| e == "wgsl") {
                is_shader = true;
            }
            if matches!(p.extension().and_then(|e| e.to_str()), Some("png" | "jpg" | "jpeg" | "webp")) {
                is_texture = true;
            }
            if scene_file_name.as_ref().is_some_and(|n| p.file_name() == Some(n.as_os_str())) {
                is_scene = true;
            }
        }
        if is_shader || is_scene || is_texture {
            let _ = tx.send(ReloadEvent { is_shader, is_scene, is_texture });
        }
    })?;

    // 监听 shaders 目录与 scene 所在目录（兼容 vim/VSCode 原子重命名保存）
    watcher.watch(Path::new(&shader_dir), RecursiveMode::NonRecursive)?;
    let scene_parent = Path::new(scene_path).parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    watcher.watch(scene_parent, RecursiveMode::NonRecursive)?;
    let mut watched_tex_dirs = Vec::new();
    for dir in &tex_dirs {
        if watcher.watch(dir, RecursiveMode::NonRecursive).is_ok() {
            watched_tex_dirs.push(dir.clone());
        }
    }

    let mut app = App {
        scene_path: scene_path.to_string(),
        asset_base,
        shader_dir,
        out_dir: out_dir.to_string(),
        transparent: scene.canvas.transparent_output || transparent_flag,
        scene,
        resolved_shots,
        feats,
        total,
        playing: false,
        cur_frame: (start_frame as usize).min(total.saturating_sub(1)),
        play_anchor_time: Instant::now(),
        play_anchor_frame: start_frame as usize,
        modifiers: Modifiers::default(),
        needs_redraw: true,
        audio_path,
        audio_player: None,
        scale: scale.max(0.1),
        muted: false,
        loop_in: None,
        loop_out: None,
        rx_fs,
        _watcher: watcher,
        watched_tex_dirs,
        pending_reload: None,
        state: None,
    };

    eprintln!("[preview] shortcuts: Space 播放/暂停 | ←/→ 逐帧 | Shift+←/→ ±1s | R 重载 | S 截图 | Esc 退出");
    let event_loop = EventLoop::new().context("create event loop")?;
    event_loop.run_app(&mut app).context("run event loop")?;
    Ok(())
}

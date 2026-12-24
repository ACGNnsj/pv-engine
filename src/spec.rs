use serde::Deserialize;

#[derive(Deserialize, Clone, Debug)]
pub struct Scene { pub canvas: Canvas, pub audio: Option<AudioCfg>, pub shots: Vec<Shot> }

#[derive(Deserialize, Clone, Debug)]
pub struct Canvas {
    pub width: u32, pub height: u32, pub fps: f32, pub duration: f32,
    #[serde(default)] pub transparent_output: bool,
}

fn d_fft() -> usize { 2048 }
fn d_smooth() -> f32 { 0.75 }
fn d_true() -> bool { true }

#[derive(Deserialize, Clone, Debug)]
pub struct AudioCfg {
    pub path: String,
    #[serde(default = "d_fft")] pub fft_size: usize,
    #[serde(default = "d_smooth")] pub smoothing: f32,
    #[serde(default)] pub start_offset: f32,
}

#[derive(Deserialize, Clone, Debug)]
pub struct Shot {
    pub id: String, pub start: f32, pub end: f32,
    pub camera: Option<Camera>,
    #[serde(default)] pub layers: Vec<Layer>,
    pub particles: Option<Particles>,
    #[serde(default)] pub transition: Option<Transition>,
    #[serde(default)] pub post_effects: Vec<PostFx>,
}

#[derive(Deserialize, Clone, Debug)]
pub struct Key<T> {
    pub t: f32,
    pub v: T,
    #[serde(default)]
    pub ease: Option<String>,
    #[serde(default)]
    pub ctrl: Option<[f32; 4]>,
}

#[derive(Deserialize, Clone, Debug)]
#[serde(untagged)]
pub enum AnimScalar {
    Const(f32),
    Keys(Vec<Key<f32>>),
}

#[derive(Clone, Debug)]
pub struct Arr<const N: usize>(pub [f32; N]);

impl<'de, const N: usize> Deserialize<'de> for Arr<N> {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let v = Vec::<f32>::deserialize(deserializer)?;
        if v.len() != N {
            return Err(serde::de::Error::custom(format!("expected {N} numbers, got {}", v.len())));
        }
        let mut out = [0.0; N];
        out.copy_from_slice(&v);
        Ok(Arr(out))
    }
}

#[derive(Deserialize, Clone, Debug)]
#[serde(untagged)]
pub enum AnimVec<const N: usize> {
    Const(Arr<N>),
    Keys(Vec<Key<Arr<N>>>),
}

impl AnimScalar {
    pub fn eval(&self, t: f32, default: f32) -> f32 {
        match self {
            Self::Const(v) => *v,
            Self::Keys(keys) => eval_keys_scalar(keys, t, default),
        }
    }
}

impl<const N: usize> AnimVec<N> {
    pub fn eval(&self, t: f32, default: [f32; N]) -> [f32; N] {
        match self {
            Self::Const(v) => v.0,
            Self::Keys(keys) => eval_keys_vec(keys, t, default),
        }
    }
}

fn eval_keys_scalar(keys: &[Key<f32>], t: f32, default: f32) -> f32 {
    let Some(first) = keys.first() else { return default; };
    let last = keys.last().unwrap();
    if t <= first.t { return first.v; }
    if t >= last.t { return last.v; }
    for w in keys.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        if t >= a.t && t < b.t {
            let span = (b.t - a.t).max(1e-6);
            let u = ((t - a.t) / span).clamp(0.0, 1.0);
            let e = ease_apply(a.ease.as_deref().unwrap_or("linear"), u, a.ctrl);
            return a.v + (b.v - a.v) * e;
        }
    }
    last.v
}

fn eval_keys_vec<const N: usize>(keys: &[Key<Arr<N>>], t: f32, default: [f32; N]) -> [f32; N] {
    let Some(first) = keys.first() else { return default; };
    let last = keys.last().unwrap();
    if t <= first.t { return first.v.0; }
    if t >= last.t { return last.v.0; }
    for w in keys.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        if t >= a.t && t < b.t {
            let span = (b.t - a.t).max(1e-6);
            let u = ((t - a.t) / span).clamp(0.0, 1.0);
            let e = ease_apply(a.ease.as_deref().unwrap_or("linear"), u, a.ctrl);
            let mut out = a.v.0;
            for i in 0..N {
                out[i] = a.v.0[i] + (b.v.0[i] - a.v.0[i]) * e;
            }
            return out;
        }
    }
    last.v.0
}

#[derive(Deserialize, Clone, Debug)]
pub struct Camera {
    pub offset: Option<AnimVec<2>>,
    pub zoom: Option<AnimScalar>,
    pub rotation: Option<AnimScalar>,
    pub shake: Option<AnimScalar>,
}

impl Camera {
    pub fn eval_offset(&self, t: f32) -> [f32; 2] {
        self.offset.as_ref().map_or([0.0, 0.0], |v| v.eval(t, [0.0, 0.0]))
    }
    pub fn eval_zoom(&self, t: f32) -> f32 {
        self.zoom.as_ref().map_or(1.0, |v| v.eval(t, 1.0))
    }
    pub fn eval_rotation(&self, t: f32) -> f32 {
        self.rotation.as_ref().map_or(0.0, |v| v.eval(t, 0.0))
    }
    pub fn eval_shake(&self, t: f32) -> f32 {
        self.shake.as_ref().map_or(0.0, |v| v.eval(t, 0.0))
    }
}

fn d_seq_fps() -> f32 { 12.0 }

#[derive(Deserialize, Clone, Debug)]
pub struct SequenceCfg {
    pub pattern: String,
    #[serde(default)] pub start: u32,
    pub count: u32,
    #[serde(default = "d_seq_fps")] pub fps: f32,
    #[serde(default = "d_true")] pub loop_seq: bool,
}

impl SequenceCfg {
    pub fn format_index(&self, idx: u32) -> String {
        if let Some(pos) = self.pattern.find("%0") {
            if let Some(d_off) = self.pattern[pos + 2..].find('d') {
                if let Ok(width) = self.pattern[pos + 2..pos + 2 + d_off].parse::<usize>() {
                    let mut out = String::with_capacity(self.pattern.len() + width);
                    out.push_str(&self.pattern[..pos]);
                    out.push_str(&format!("{idx:0width$}"));
                    out.push_str(&self.pattern[pos + 3 + d_off..]);
                    return out;
                }
            }
        }
        self.pattern.replace("{}", &idx.to_string())
    }

    pub fn frame_path(&self, shot_t: f32) -> String {
        let n = self.count.max(1);
        let raw = (shot_t.max(0.0) * self.fps.max(0.1)).floor() as u32;
        let off = if self.loop_seq { raw % n } else { raw.min(n - 1) };
        self.format_index(self.start + off)
    }

    pub fn all_paths(&self) -> Vec<String> {
        (0..self.count).map(|i| self.format_index(self.start + i)).collect()
    }
}

fn d_tr_dur() -> f32 { 0.18 }

#[derive(Deserialize, Clone, Debug)]
pub struct Transition { #[serde(default)] pub kind: String, #[serde(default = "d_tr_dur")] pub dur: f32 }

#[derive(Deserialize, Clone, Debug)]
pub struct Layer {
    pub id: String,
    pub texture: Option<String>,
    pub shader: Option<String>,
    #[serde(default)]
    pub parallax: f32,
    pub pos: Option<AnimVec<2>>,
    #[serde(default)]
    pub clip: Option<AnimVec<4>>,
    pub scale: Option<AnimVec<2>>,
    pub rotation: Option<AnimScalar>,
    pub opacity: Option<AnimScalar>,
    #[serde(default)]
    pub blend: String,
    pub params: Option<AnimVec<4>>,
    #[serde(default)]
    pub sequence: Option<SequenceCfg>,
}

impl Layer {
    pub fn eval_pos(&self, t: f32) -> [f32; 2] { self.pos.as_ref().map_or([0.0, 0.0], |v| v.eval(t, [0.0, 0.0])) }
    pub fn eval_clip(&self, t: f32) -> Option<[f32; 4]> {
        self.clip.as_ref().map(|v| v.eval(t, [0.0, 0.0, 1.0, 1.0]))
    }
    pub fn eval_scale(&self, t: f32) -> [f32; 2] { self.scale.as_ref().map_or([1.0, 1.0], |v| v.eval(t, [1.0, 1.0])) }
    pub fn eval_rotation(&self, t: f32) -> f32 { self.rotation.as_ref().map_or(0.0, |v| v.eval(t, 0.0)) }
    pub fn eval_opacity(&self, t: f32) -> f32 { self.opacity.as_ref().map_or(1.0, |v| v.eval(t, 1.0)) }
    pub fn eval_params(&self, t: f32) -> [f32; 4] {
        if matches!(self.shader.as_deref(), Some("layer_circle_mask" | "layer_circle_mask.wgsl")) {
            let default = [-1.0, -1.0, 0.0, 0.0];
            return self.params.as_ref().map_or(default, |v| v.eval(t, default));
        }
        self.params.as_ref().map_or([0.0; 4], |v| v.eval(t, [0.0; 4]))
    }
}

fn d_wind() -> [f32; 2] { [0.0, 0.0] }
fn d_size() -> [f32; 2] { [1.5, 4.5] }
fn d_tint() -> [f32; 4] { [1.0, 1.0, 1.0, 1.0] }

#[derive(Deserialize, Clone, Debug)]
pub struct Particles {
    #[serde(default)] pub enabled: bool,
    #[serde(default)] pub count: u32,
    pub shader: Option<String>,
    #[serde(default = "d_wind")] pub wind: [f32; 2],
    #[serde(default = "d_size")] pub size_range: [f32; 2],
    #[serde(default = "d_tint")] pub tint: [f32; 4],
}

#[derive(Deserialize, Clone, Debug)]
pub struct PostFx {
    pub shader: String,
    #[serde(default = "d_true")] pub enabled: bool,
    pub params: Option<AnimVec<4>>,
}

impl PostFx {
    pub fn eval_params(&self, t: f32) -> [f32; 4] {
        self.params.as_ref().map_or([0.0; 4], |v| v.eval(t, [0.0; 4]))
    }
}

fn ease_apply(name: &str, u: f32, ctrl: Option<[f32; 4]>) -> f32 {
    match name {
        "ease_in" => u * u,
        "ease_out" => 1.0 - (1.0 - u) * (1.0 - u),
        "ease_in_out" => u * u * (3.0 - 2.0 * u),
        "step" => if u >= 1.0 { 1.0 } else { 0.0 },
        "cubic_bezier" => {
            let c = ctrl.unwrap_or([0.25, 0.1, 0.25, 1.0]);
            cubic_bezier_y(c[0], c[1], c[2], c[3], u.clamp(0.0, 1.0))
        }
        _ => u,
    }
}

fn cubic_bezier_y(x1: f32, y1: f32, x2: f32, y2: f32, x: f32) -> f32 {
    let sample = |a: f32, b: f32, t: f32| -> f32 {
        let mt = 1.0 - t;
        3.0 * mt * mt * t * a + 3.0 * mt * t * t * b + t * t * t
    };
    let mut t = x;
    for _ in 0..8 {
        let err = sample(x1, x2, t) - x;
        if err.abs() < 1e-6 { break; }
        let d = 3.0 * (1.0 - t) * (1.0 - t) * x1 + 6.0 * (1.0 - t) * t * (x2 - x1) + 3.0 * t * t * (1.0 - x2);
        if d.abs() < 1e-6 { break; }
        t = (t - err / d).clamp(0.0, 1.0);
    }
    sample(y1, y2, t)
}

pub fn load_scene(path: &str) -> anyhow::Result<Scene> {
    let text = std::fs::read_to_string(path)?;
    let scene: Scene = serde_json::from_str(&text)?;
    anyhow::ensure!(!scene.shots.is_empty(), "scene has no shots");
    Ok(scene)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bezier_endpoints_and_monotonic() {
        let ctrl = Some([0.25, 0.1, 0.25, 1.0]);
        assert!((ease_apply("cubic_bezier", 0.0, ctrl) - 0.0).abs() < 1e-4);
        assert!((ease_apply("cubic_bezier", 1.0, ctrl) - 1.0).abs() < 1e-4);
        let mut prev = -1.0;
        for i in 0..=20 {
            let y = ease_apply("cubic_bezier", i as f32 / 20.0, ctrl);
            assert!(y >= prev - 1e-6, "bezier not monotonic at {i}: {y} < {prev}");
            prev = y;
        }
    }

    #[test]
    fn scalar_eases_clamp_and_interpolate() {
        let keys = AnimScalar::Keys(vec![
            Key { t: 0.0, v: 0.0, ease: Some("ease_in".into()), ctrl: None },
            Key { t: 1.0, v: 10.0, ease: None, ctrl: None },
            Key { t: 2.0, v: 20.0, ease: None, ctrl: None },
        ]);
        assert_eq!(keys.eval(-1.0, 99.0), 0.0);
        assert_eq!(keys.eval(3.0, 99.0), 20.0);
        assert!((keys.eval(0.5, 99.0) - 2.5).abs() < 1e-5);
        assert!((keys.eval(1.5, 99.0) - 15.0).abs() < 1e-5);
    }

    #[test]
    fn vec_keys_and_constants() {
        let v: AnimVec<2> = serde_json::from_str("[1.5, -2.0]").unwrap();
        assert_eq!(v.eval(0.0, [0.0; 2]), [1.5, -2.0]);
        let k: AnimVec<2> = serde_json::from_str(r#"[{"t":0,"v":[0,0]},{"t":2,"v":[4,8]}]"#).unwrap();
        assert_eq!(k.eval(1.0, [9.0; 2]), [2.0, 4.0]);
        assert_eq!(k.eval(-1.0, [9.0; 2]), [0.0, 0.0]);
        assert_eq!(k.eval(5.0, [9.0; 2]), [4.0, 8.0]);
        assert!(serde_json::from_str::<AnimVec<2>>("[1,2,3]").is_err());
    }

    #[test]
    fn empty_shot_list_is_rejected() {
        let path = std::env::temp_dir().join("pv_spec_empty_scene.json");
        std::fs::write(&path, r#"{"canvas":{"width":64,"height":64,"fps":24,"duration":1.0},"shots":[]}"#).unwrap();
        let res = load_scene(path.to_str().unwrap());
        let _ = std::fs::remove_file(&path);
        assert!(res.is_err());
    }

    #[test]
    fn step_easing_holds_until_end() {
        assert_eq!(ease_apply("step", 0.0, None), 0.0);
        assert_eq!(ease_apply("step", 0.99, None), 0.0);
        assert_eq!(ease_apply("step", 1.0, None), 1.0);
    }

    #[test]
    fn sequence_frame_selection() {
        let s: SequenceCfg = serde_json::from_str(r#"{"pattern":"frames/walk_%04d.png","count":4,"fps":12}"#).unwrap();
        assert_eq!(s.format_index(7), "frames/walk_0007.png");
        assert_eq!(s.frame_path(0.0), "frames/walk_0000.png");
        assert_eq!(s.frame_path(0.2), "frames/walk_0002.png");
        assert_eq!(s.all_paths().len(), 4);
        let once: SequenceCfg = serde_json::from_str(r#"{"pattern":"f/{}.png","count":3,"fps":10,"loop_seq":false,"start":5}"#).unwrap();
        assert_eq!(once.format_index(5), "f/5.png");
        assert_eq!(once.frame_path(10.0), "f/7.png");
    }

    #[test]
    fn layer_clip_evaluates_constant_and_keys() {
        let layer: Layer = serde_json::from_str(r#"{"id":"split","clip":[0,0,0.495,1]}"#).unwrap();
        assert_eq!(layer.eval_clip(10.0), Some([0.0, 0.0, 0.495, 1.0]));

        let animated: Layer = serde_json::from_str(
            r#"{"id":"curtain","clip":[{"t":0,"v":[0.5,0,0.5,1]},{"t":2,"v":[0,0,1,1]}]}"#,
        )
        .unwrap();
        assert_eq!(animated.eval_clip(1.0), Some([0.25, 0.0, 0.75, 1.0]));

        let unclipped: Layer = serde_json::from_str(r#"{"id":"full"}"#).unwrap();
        assert_eq!(unclipped.eval_clip(1.0), None);
    }

    #[test]
    fn circle_mask_default_params_use_negative_center_sentinel() {
        let omitted: Layer = serde_json::from_str(r#"{"id":"moon","shader":"layer_circle_mask.wgsl"}"#).unwrap();
        assert_eq!(omitted.eval_params(0.0), [-1.0, -1.0, 0.0, 0.0]);

        let edge_center: Layer = serde_json::from_str(
            r#"{"id":"edge","shader":"layer_circle_mask.wgsl","params":[0,0,0.25,0.01]}"#,
        )
        .unwrap();
        assert_eq!(edge_center.eval_params(0.0), [0.0, 0.0, 0.25, 0.01]);

        let other: Layer = serde_json::from_str(r#"{"id":"plain","shader":"layer_blend.wgsl"}"#).unwrap();
        assert_eq!(other.eval_params(0.0), [0.0; 4]);
    }

    #[test]
    fn nested_pos_array_is_rejected() {
        // 旧版 unwrap_or_default 会静默吞掉这种笔误（scene_v12/v13 的 b_bg.pos）
        let bad = r#"[[{"t":0,"v":[0,0]}]]"#;
        assert!(serde_json::from_str::<AnimVec<2>>(bad).is_err());
    }
}

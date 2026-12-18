use serde::Deserialize;
use serde_json::Value;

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
pub struct Camera { pub offset: Option<Value>, pub zoom: Option<Value> }

fn d_tr_dur() -> f32 { 0.18 }

#[derive(Deserialize, Clone, Debug)]
pub struct Transition { #[serde(default)] pub kind: String, #[serde(default = "d_tr_dur")] pub dur: f32 }

impl Camera {
    pub fn eval_offset(&self, t: f32) -> [f32; 2] {
        let v = eval_vec(self.offset.as_ref(), t, 2, &[0.0, 0.0]); [v[0], v[1]] }
    pub fn eval_zoom(&self, t: f32) -> f32 { eval_scalar(self.zoom.as_ref(), t, 1.0) }
}

#[derive(Deserialize, Clone, Debug)]
pub struct Layer {
    pub id: String, pub texture: Option<String>, pub shader: Option<String>,
    #[serde(default)] pub parallax: f32,
    pub pos: Option<Value>, pub scale: Option<Value>, pub rotation: Option<Value>,
    pub opacity: Option<Value>,
    #[serde(default)] pub blend: String,
    pub params: Option<Value>,
}

impl Layer {
    pub fn eval_pos(&self, t: f32) -> [f32; 2] { let v = eval_vec(self.pos.as_ref(), t, 2, &[0.0, 0.0]); [v[0], v[1]] }
    pub fn eval_scale(&self, t: f32) -> [f32; 2] { let v = eval_vec(self.scale.as_ref(), t, 2, &[1.0, 1.0]); [v[0], v[1]] }
    pub fn eval_rotation(&self, t: f32) -> f32 { eval_scalar(self.rotation.as_ref(), t, 0.0) }
    pub fn eval_opacity(&self, t: f32) -> f32 { eval_scalar(self.opacity.as_ref(), t, 1.0) }
    pub fn eval_params(&self, t: f32) -> [f32; 4] { let v = eval_vec(self.params.as_ref(), t, 4, &[0.0; 4]); [v[0], v[1], v[2], v[3]] }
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
    pub params: Option<Value>,
}

impl PostFx {
    pub fn eval_params(&self, t: f32) -> [f32; 4] {
        let v = eval_vec(self.params.as_ref(), t, 4, &[0.0; 4]); [v[0], v[1], v[2], v[3]] }
}

#[derive(Deserialize, Clone, Debug)]
struct Key { t: f32, v: Value, ease: Option<String>, ctrl: Option<[f32; 4]> }

fn num_vec(v: &Value) -> Vec<f32> {
    match v {
        Value::Number(n) => vec![n.as_f64().unwrap_or(0.0) as f32],
        Value::Array(a) => a.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect(),
        _ => Vec::new(),
    }
}

fn ease_apply(name: &str, u: f32, ctrl: Option<[f32; 4]>) -> f32 {
    match name {
        "ease_in" => u * u,
        "ease_out" => 1.0 - (1.0 - u) * (1.0 - u),
        "ease_in_out" => u * u * (3.0 - 2.0 * u),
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

pub fn eval_vec(v: Option<&Value>, t: f32, n: usize, default: &[f32]) -> Vec<f32> {
    let mut out = default.to_vec();
    out.resize(n, 0.0);
    let Some(v) = v else { return out };
    match v {
        Value::Array(a) if a.iter().all(|x| x.is_number()) => {
            for (i, x) in a.iter().enumerate().take(n) { out[i] = x.as_f64().unwrap_or(0.0) as f32; }
            out
        }
        Value::Array(_) => {
            let keys: Vec<Key> = serde_json::from_value(v.clone()).unwrap_or_default();
            if keys.is_empty() { return out; }
            eval_keys(&keys, t, &mut out);
            out
        }
        _ => out,
    }
}

pub fn eval_scalar(v: Option<&Value>, t: f32, default: f32) -> f32 {
    match v {
        Some(Value::Number(x)) => x.as_f64().unwrap_or(default as f64) as f32,
        Some(Value::Array(_)) => eval_vec(v, t, 1, &[default])[0],
        _ => default,
    }
}

fn eval_keys(keys: &[Key], t: f32, out: &mut [f32]) {
    let first = &keys[0];
    let last = &keys[keys.len() - 1];
    let apply = |kv: &Value, out: &mut [f32]| {
        for (i, x) in num_vec(kv).iter().enumerate().take(out.len()) { out[i] = *x; }
    };
    if t <= first.t { apply(&first.v, out); return; }
    if t >= last.t { apply(&last.v, out); return; }
    for w in keys.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        if t >= a.t && t < b.t {
            let span = (b.t - a.t).max(1e-6);
            let u = ((t - a.t) / span).clamp(0.0, 1.0);
            let e = ease_apply(a.ease.as_deref().unwrap_or("linear"), u, a.ctrl);
            let va = num_vec(&a.v);
            let vb = num_vec(&b.v);
            for i in 0..out.len() {
                let xa = va.get(i).copied().unwrap_or(out[i]);
                let xb = vb.get(i).copied().unwrap_or(xa);
                out[i] = xa + (xb - xa) * e;
            }
            return;
        }
    }
}

pub fn load_scene(path: &str) -> anyhow::Result<Scene> {
    let text = std::fs::read_to_string(path)?;
    Ok(serde_json::from_str(&text)?)
}

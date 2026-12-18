use anyhow::Context;

#[derive(Clone, Copy, Debug, Default)]
pub struct FrameFeat { pub bass: f32, pub mid: f32, pub high: f32, pub pulse: f32 }

fn read_mono(path: &str) -> anyhow::Result<(Vec<f32>, u32)> {
    let mut reader = hound::WavReader::open(path).with_context(|| format!("open wav {path}"))?;
    let spec = reader.spec();
    let channels = spec.channels.max(1) as usize;
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().map(|s| s.unwrap_or(0.0)).collect(),
        hound::SampleFormat::Int => {
            let max = (1u32 << (spec.bits_per_sample.saturating_sub(1).max(1))) as f32;
            reader.samples::<i32>().map(|s| s.unwrap_or(0) as f32 / max).collect()
        }
    };
    let mut mono = Vec::with_capacity(samples.len() / channels + 1);
    for chunk in samples.chunks(channels) {
        mono.push(chunk.iter().sum::<f32>() / chunk.len() as f32);
    }
    Ok((mono, spec.sample_rate))
}

fn percentile98(v: &[f32]) -> f32 {
    if v.is_empty() { return 1.0; }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = ((s.len() as f32) * 0.98) as usize;
    s[idx.min(s.len() - 1)].max(1e-6)
}

pub fn analyze(path: Option<&str>, fps: f32, fft_size: usize, smoothing: f32, start_offset: f32, n_frames: usize) -> Vec<FrameFeat> {
    let zero = vec![FrameFeat::default(); n_frames];
    let Some(path) = path else { return zero };
    let Ok((samples, sr)) = read_mono(path) else {
        eprintln!("[pv-engine] audio read failed, features zeroed: {path}");
        return zero;
    };
    let sr = sr as f64;
    let n = fft_size.max(64);
    let mut planner = rustfft::FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(n);
    let hann: Vec<f32> = (0..n).map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / n as f32).cos()).collect();
    let band_idx = |hz: f64| -> usize { ((hz / sr) * n as f64).round() as usize };
    let (b0, b1, m1, h1) = (band_idx(20.0), band_idx(250.0), band_idx(2000.0), band_idx(10000.0).min(n / 2));
    let mut raw: Vec<[f32; 3]> = Vec::with_capacity(n_frames);
    let mut buf = vec![rustfft::num_complex::Complex::new(0.0f32, 0.0f32); n];
    for f in 0..n_frames {
        let t = start_offset as f64 + f as f64 / fps as f64;
        let center = (t * sr) as i64 - (n as i64) / 2;
        for i in 0..n {
            let idx = center + i as i64;
            let s = if idx >= 0 && (idx as usize) < samples.len() { samples[idx as usize] } else { 0.0 };
            buf[i] = rustfft::num_complex::Complex::new(s * hann[i], 0.0);
        }
        fft.process(&mut buf);
        let rms = |lo: usize, hi: usize| -> f32 {
            if hi <= lo { return 0.0; }
            let mut acc = 0.0f32;
            for k in lo..hi.min(n / 2) { acc += buf[k].norm_sqr(); }
            (acc / (hi - lo) as f32).sqrt()
        };
        raw.push([rms(b0, b1), rms(b1, m1), rms(m1, h1)]);
    }
    let scales = [
        percentile98(&raw.iter().map(|r| r[0]).collect::<Vec<_>>()),
        percentile98(&raw.iter().map(|r| r[1]).collect::<Vec<_>>()),
        percentile98(&raw.iter().map(|r| r[2]).collect::<Vec<_>>()),
    ];
    let mut out = Vec::with_capacity(n_frames);
    let mut ema = [0.0f32; 3];
    let mut bass_hist: Vec<f32> = Vec::new();
    for r in &raw {
        for i in 0..3 {
            let norm = (r[i] / scales[i]).clamp(0.0, 1.0);
            ema[i] = smoothing * ema[i] + (1.0 - smoothing) * norm;
        }
        let prev_mean = if bass_hist.is_empty() { ema[0] } else { bass_hist.iter().sum::<f32>() / bass_hist.len() as f32 };
        let pulse = (ema[0] - prev_mean).max(0.0).clamp(0.0, 1.0);
        bass_hist.push(ema[0]);
        if bass_hist.len() > 3 { bass_hist.remove(0); }
        out.push(FrameFeat { bass: ema[0], mid: ema[1], high: ema[2], pulse });
    }
    out
}

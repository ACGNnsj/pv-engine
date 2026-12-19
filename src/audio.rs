use anyhow::Context;
use std::fs::File;
use std::path::Path;
use symphonia::core::audio::sample::Sample;
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::errors::Error as SymphError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

#[derive(Clone, Copy, Debug, Default)]
pub struct FrameFeat {
    pub bass: f32,
    pub mid: f32,
    pub high: f32,
    pub pulse: f32,
}

fn read_mono(path: &str) -> anyhow::Result<(Vec<f32>, u32)> {
    let p = Path::new(path);
    let file = Box::new(File::open(p).with_context(|| format!("open audio {path}"))?);
    let mss = MediaSourceStream::new(file, Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let mut format = symphonia::default::get_probe()
        .probe(&hint, mss, FormatOptions::default(), MetadataOptions::default())
        .with_context(|| format!("probe audio {path}"))?;

    let track = format
        .default_track(TrackType::Audio)
        .context("no default audio track")?;
    let audio_params = track
        .codec_params
        .as_ref()
        .and_then(|cp| cp.audio())
        .context("missing audio codec parameters")?;
    let mut sample_rate = audio_params.sample_rate.unwrap_or(44100);
    let track_id = track.id;

    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(audio_params, &AudioDecoderOptions::default())
        .context("create audio decoder")?;

    let mut mono: Vec<f32> = Vec::new();
    let mut interleaved: Vec<f32> = Vec::new();

    while let Some(packet) = format.next_packet()? {
        if packet.track_id != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(audio_buf) => {
                let total = audio_buf.samples_interleaved();
                if total == 0 {
                    continue;
                }
                let frames = audio_buf.frames().max(1);
                let channels = (total / frames).max(1);
                if audio_buf.spec().rate() > 0 {
                    sample_rate = audio_buf.spec().rate();
                }
                interleaved.resize(total, f32::MID);
                audio_buf.copy_to_slice_interleaved(&mut interleaved);
                mono.reserve(frames);
                for ch in interleaved.chunks_exact(channels) {
                    mono.push(ch.iter().sum::<f32>() / channels as f32);
                }
            }
            Err(SymphError::DecodeError(_)) => continue,
            Err(_) => break,
        }
    }
    anyhow::ensure!(!mono.is_empty(), "decoded 0 audio samples from {path}");
    Ok((mono, sample_rate))
}

fn percentile98(v: &[f32]) -> f32 {
    if v.is_empty() {
        return 1.0;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = ((s.len() as f32) * 0.98) as usize;
    s[idx.min(s.len() - 1)].max(1e-6)
}

pub fn analyze(
    path: Option<&str>,
    fps: f32,
    fft_size: usize,
    smoothing: f32,
    start_offset: f32,
    n_frames: usize,
) -> Vec<FrameFeat> {
    // smoothing >= 1.0 会让 EMA 永远锁死在 0（或负值），外部 JSON 误填时钳制
    let smoothing = smoothing.clamp(0.0, 0.999);
    let zero = vec![FrameFeat::default(); n_frames];
    let Some(path) = path else { return zero };
    let Ok((samples, sr)) = read_mono(path) else {
        eprintln!("[pv-engine] audio read failed, features zeroed: {path}");
        return zero;
    };

    let sr = sr as f64;
    // realfft 要求长度为偶数
    let n = (fft_size.max(64) + 1) & !1;
    let mut planner = realfft::RealFftPlanner::<f32>::new();
    let r2c = planner.plan_fft_forward(n);
    let mut input = r2c.make_input_vec();
    let mut spectrum = r2c.make_output_vec();
    let mut scratch = r2c.make_scratch_vec();
    let bins = spectrum.len(); // n / 2 + 1

    let hann: Vec<f32> = (0..n)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / n as f32).cos())
        .collect();

    let band_idx = |hz: f64| -> usize { ((hz / sr) * n as f64).round() as usize };
    let (b0, b1, m1, h1) = (
        band_idx(20.0).min(bins),
        band_idx(250.0).min(bins),
        band_idx(2000.0).min(bins),
        band_idx(10000.0).min(bins),
    );
    // 起音检测聚焦 20Hz..4000Hz（底鼓 + 军鼓 + 人声起音）
    let onset_hi = band_idx(4000.0).min(bins);

    let mut raw: Vec<[f32; 3]> = Vec::with_capacity(n_frames);
    let mut flux_raw: Vec<f32> = Vec::with_capacity(n_frames);
    let mut prev_mag = vec![0.0f32; onset_hi];

    for f in 0..n_frames {
        let t = start_offset as f64 + f as f64 / fps as f64;
        let center = (t * sr) as i64 - (n as i64) / 2;
        for i in 0..n {
            let idx = center + i as i64;
            let s = if idx >= 0 && (idx as usize) < samples.len() {
                samples[idx as usize]
            } else {
                0.0
            };
            input[i] = s * hann[i];
        }
        if r2c.process_with_scratch(&mut input, &mut spectrum, &mut scratch).is_err() {
            raw.push([0.0; 3]);
            flux_raw.push(0.0);
            continue;
        }

        let rms = |lo: usize, hi: usize| -> f32 {
            if hi <= lo {
                return 0.0;
            }
            let mut acc = 0.0f32;
            for k in lo..hi {
                acc += spectrum[k].norm_sqr();
            }
            (acc / (hi - lo) as f32).sqrt()
        };
        raw.push([rms(b0, b1), rms(b1, m1), rms(m1, h1)]);

        // 半波整流频谱通量（低频段加权 1.5x 突出鼓点）
        let mut flux = 0.0f32;
        for k in b0..onset_hi {
            let mag = spectrum[k].norm();
            if f > 0 {
                let diff = (mag - prev_mag[k]).max(0.0);
                let weight = if k < b1 { 1.5 } else { 1.0 };
                flux += diff * weight;
            }
            prev_mag[k] = mag;
        }
        // 第 0 帧没有前一帧，置 0 避免抬高压制片头卡点阈值
        flux_raw.push(if f == 0 { 0.0 } else { flux });
    }

    let scales = [
        percentile98(&raw.iter().map(|r| r[0]).collect::<Vec<_>>()),
        percentile98(&raw.iter().map(|r| r[1]).collect::<Vec<_>>()),
        percentile98(&raw.iter().map(|r| r[2]).collect::<Vec<_>>()),
    ];
    let flux_scale = percentile98(&flux_raw);

    // 帧率无关的衰减系数（约 140ms 时间常数）
    let release = (-1.0 / (fps.max(1.0) * 0.14)).exp();
    let win = ((fps * 0.35).round() as usize).clamp(4, 16);

    let mut out = Vec::with_capacity(n_frames);
    let mut ema = [0.0f32; 3];
    let mut env = 0.0f32;

    for f in 0..n_frames {
        for i in 0..3 {
            let norm = (raw[f][i] / scales[i]).clamp(0.0, 1.0);
            ema[i] = smoothing * ema[i] + (1.0 - smoothing) * norm;
        }

        let lo = f.saturating_sub(win);
        let mean_flux = if f > lo {
            flux_raw[lo..f].iter().sum::<f32>() / (f - lo) as f32
        } else {
            flux_raw[f]
        };
        let onset = ((flux_raw[f] - mean_flux * 1.15).max(0.0) / flux_scale).clamp(0.0, 1.0);

        env = if onset > env { onset } else { env * release };
        out.push(FrameFeat {
            bass: ema[0],
            mid: ema[1],
            high: ema[2],
            pulse: env.clamp(0.0, 1.0),
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// 零依赖写出标准 PCM16 单声道 WAV，供单测验证 symphonia 解码
    fn write_test_wav(path: &Path, sample_rate: u32, samples: &[i16]) {
        let data_bytes = (samples.len() * 2) as u32;
        let mut f = File::create(path).unwrap();
        f.write_all(b"RIFF").unwrap();
        f.write_all(&(36 + data_bytes).to_le_bytes()).unwrap();
        f.write_all(b"WAVEfmt ").unwrap();
        f.write_all(&16u32.to_le_bytes()).unwrap();
        f.write_all(&1u16.to_le_bytes()).unwrap(); // PCM
        f.write_all(&1u16.to_le_bytes()).unwrap(); // mono
        f.write_all(&sample_rate.to_le_bytes()).unwrap();
        f.write_all(&(sample_rate * 2).to_le_bytes()).unwrap();
        f.write_all(&2u16.to_le_bytes()).unwrap();
        f.write_all(&16u16.to_le_bytes()).unwrap();
        f.write_all(b"data").unwrap();
        f.write_all(&data_bytes.to_le_bytes()).unwrap();
        for &s in samples {
            f.write_all(&s.to_le_bytes()).unwrap();
        }
    }

    #[test]
    fn no_path_gives_zero_features() {
        let out = analyze(None, 24.0, 2048, 0.75, 0.0, 12);
        assert_eq!(out.len(), 12);
        assert!(out.iter().all(|f| f.bass == 0.0 && f.mid == 0.0 && f.high == 0.0 && f.pulse == 0.0));
    }

    #[test]
    fn missing_file_gives_zero_features() {
        let out = analyze(Some("/nonexistent/pv-missing.wav"), 24.0, 256, 0.75, 0.0, 4);
        assert_eq!(out.len(), 4);
        assert!(out.iter().all(|f| f.pulse == 0.0));
    }

    #[test]
    fn sine_wav_boundaries() {
        let path = std::env::temp_dir().join("pv_audio_test_sine.wav");
        let mut pcm = Vec::with_capacity(48000);
        let mut phase = 0.0f32;
        for _ in 0..48000 {
            pcm.push((phase.sin() * 12000.0) as i16);
            phase += 2.0 * std::f32::consts::PI * 110.0 / 48000.0;
        }
        write_test_wav(&path, 48000, &pcm);

        let out = analyze(Some(path.to_str().unwrap()), 24.0, 1024, 0.75, 0.0, 24);
        let out_hi = analyze(Some(path.to_str().unwrap()), 24.0, 1024, 1.5, 0.0, 24);
        let _ = std::fs::remove_file(&path);

        assert_eq!(out.len(), 24);
        assert_eq!(out[0].pulse, 0.0);
        assert!(out.iter().all(|f| f.pulse.is_finite() && (0.0..=1.0).contains(&f.pulse)));
        assert!(out.iter().all(|f| f.bass.is_finite() && (0.0..=1.0).contains(&f.bass)));
        let mean_bass = out.iter().map(|f| f.bass).sum::<f32>() / out.len() as f32;
        assert!(mean_bass > 0.3, "110Hz 正弦应主要落在 bass 段, got {mean_bass}");
        let mean_bass_hi = out_hi.iter().map(|f| f.bass).sum::<f32>() / out_hi.len() as f32;
        assert!(mean_bass_hi > 0.0, "smoothing 1.5 钳制后仍应有正响应, got {mean_bass_hi}");
        assert!(out_hi.iter().all(|f| f.bass >= 0.0));
    }

    #[test]
    fn percentile_of_empty_is_one() {
        assert_eq!(percentile98(&[]), 1.0);
    }
}

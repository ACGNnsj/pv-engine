use std::io::Write;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::thread;

pub struct FfmpegSink {
    tx_full: Option<mpsc::SyncSender<Vec<u8>>>,
    rx_empty: mpsc::Receiver<Vec<u8>>,
    handle: Option<thread::JoinHandle<anyhow::Result<()>>>,
}

impl FfmpegSink {
    pub fn start(args: &[String], frame_bytes: usize) -> anyhow::Result<Self> {
        let mut child = Command::new("ffmpeg")
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .spawn()?;
        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| anyhow::anyhow!("ffmpeg stdin unavailable"))?;

        let (tx_full, rx_full) = mpsc::sync_channel::<Vec<u8>>(2);
        let (tx_empty, rx_empty) = mpsc::sync_channel::<Vec<u8>>(2);
        for _ in 0..2 {
            let _ = tx_empty.send(Vec::with_capacity(frame_bytes));
        }

        let handle = thread::spawn(move || -> anyhow::Result<()> {
            let mut write_err: Option<std::io::Error> = None;
            while let Ok(buf) = rx_full.recv() {
                if write_err.is_none() {
                    if let Err(e) = stdin.write_all(&buf) {
                        write_err = Some(e);
                    }
                }
                let _ = tx_empty.send(buf);
            }
            drop(stdin);
            let st = child.wait()?;
            if let Some(e) = write_err {
                return Err(e.into());
            }
            anyhow::ensure!(st.success(), "ffmpeg exited {st}");
            Ok(())
        });

        Ok(Self {
            tx_full: Some(tx_full),
            rx_empty,
            handle: Some(handle),
        })
    }

    /// 取出一个可复用的帧缓冲
    pub fn take_buf(&mut self) -> anyhow::Result<Vec<u8>> {
        match self.rx_empty.recv() {
            Ok(b) => Ok(b),
            Err(_) => {
                if let Some(h) = self.handle.take() {
                    h.join().map_err(|_| anyhow::anyhow!("ffmpeg writer thread panicked"))??;
                }
                anyhow::bail!("ffmpeg writer channel closed unexpectedly")
            }
        }
    }

    /// 交由后台线程写入管道
    pub fn submit_frame(&mut self, buf: Vec<u8>) -> anyhow::Result<()> {
        let tx = self.tx_full.as_ref().ok_or_else(|| anyhow::anyhow!("ffmpeg sink finished"))?;
        if tx.send(buf).is_err() {
            if let Some(h) = self.handle.take() {
                h.join().map_err(|_| anyhow::anyhow!("ffmpeg writer thread panicked"))??;
            }
            anyhow::bail!("ffmpeg writer channel closed");
        }
        Ok(())
    }

    pub fn finish(mut self) -> anyhow::Result<()> {
        drop(self.tx_full.take());
        if let Some(h) = self.handle.take() {
            h.join().map_err(|_| anyhow::anyhow!("ffmpeg writer thread panicked"))??;
        }
        Ok(())
    }
}

pub fn mp4_args(
    w: u32,
    h: u32,
    fps: f32,
    audio: Option<(&str, f32)>,
    duration: f32,
    codec: &str,
    crf: u8,
    preset: &str,
    out: &str,
) -> Vec<String> {
    let mut a = vec![
        "-y".into(),
        "-f".into(), "rawvideo".into(),
        "-pix_fmt".into(), "rgba".into(),
        "-s".into(), format!("{w}x{h}"),
        "-r".into(), format!("{fps}"),
        "-i".into(), "-".into(),
    ];
    if let Some((ap, start_offset)) = audio {
        if start_offset > 0.0 {
            a.extend(["-ss".into(), format!("{start_offset:.6}")]);
        }
        a.extend(["-i".into(), ap.into()]);
    }
    a.extend(["-c:v".into(), codec.into(), "-pix_fmt".into(), "yuv420p".into()]);
    if codec.contains("nvenc") {
        a.extend(["-cq".into(), crf.to_string(), "-preset".into(), preset.into()]);
    } else if codec.contains("videotoolbox") {
        a.extend(["-q:v".into(), (100u8.saturating_sub(crf * 2)).max(1).to_string()]);
    } else {
        a.extend(["-crf".into(), crf.to_string(), "-preset".into(), preset.into()]);
    }
    if audio.is_some() {
        a.extend(["-t".into(), format!("{duration:.6}"), "-shortest".into(), "-c:a".into(), "aac".into()]);
    }
    a.push(out.into());
    a
}

pub fn prores_args(w: u32, h: u32, fps: f32, out: &str) -> Vec<String> {
    vec![
        "-y".into(),
        "-f".into(), "rawvideo".into(),
        "-pix_fmt".into(), "rgba".into(),
        "-s".into(), format!("{w}x{h}"),
        "-r".into(), format!("{fps}"),
        "-i".into(), "-".into(),
        "-c:v".into(), "prores_ks".into(),
        "-profile:v".into(), "4444".into(),
        "-pix_fmt".into(), "yuva444p10le".into(),
        out.into(),
    ]
}

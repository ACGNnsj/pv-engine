use std::io::Write;
use std::process::{Child, Command, Stdio};

pub struct FfmpegSink { child: Child }
impl FfmpegSink {
    pub fn start(args: &[String]) -> anyhow::Result<Self> {
        let child = Command::new("ffmpeg").args(args).stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::inherit()).spawn()?;
        Ok(Self { child }) }
    pub fn write_frame(&mut self, bytes: &[u8]) -> anyhow::Result<()> {
        let stdin = self.child.stdin.as_mut().ok_or_else(|| anyhow::anyhow!("ffmpeg stdin closed"))?;
        stdin.write_all(bytes)?; Ok(()) }
    pub fn finish(mut self) -> anyhow::Result<()> {
        if let Some(s) = self.child.stdin.take() { drop(s); }
        let st = self.child.wait()?;
        anyhow::ensure!(st.success(), "ffmpeg exited {st}"); Ok(()) }
}
pub fn mp4_args(w: u32, h: u32, fps: f32, audio: Option<(&str, f32)>, duration: f32, out: &str) -> Vec<String> {
    let mut a = vec!["-y".into(), "-f".into(), "rawvideo".into(), "-pix_fmt".into(), "rgba".into(), "-s".into(), format!("{w}x{h}"), "-r".into(), format!("{fps}"), "-i".into(), "-".into()];
    if let Some((ap, start_offset)) = audio {
        if start_offset > 0.0 { a.extend(["-ss".into(), format!("{start_offset:.6}")]); }
        a.extend(["-i".into(), ap.into()]);
    }
    a.extend(["-c:v".into(), "libx264".into(), "-pix_fmt".into(), "yuv420p".into(), "-crf".into(), "18".into(), "-preset".into(), "fast".into()]);
    if audio.is_some() { a.extend(["-t".into(), format!("{duration:.6}"), "-shortest".into(), "-c:a".into(), "aac".into()]); }
    a.push(out.into()); a }
pub fn prores_args(w: u32, h: u32, fps: f32, out: &str) -> Vec<String> {
    vec!["-y".into(), "-f".into(), "rawvideo".into(), "-pix_fmt".into(), "rgba".into(), "-s".into(), format!("{w}x{h}"), "-r".into(), format!("{fps}"), "-i".into(), "-".into(), "-c:v".into(), "prores_ks".into(), "-profile:v".into(), "4444".into(), "-pix_fmt".into(), "yuva444p10le".into(), out.into()] }

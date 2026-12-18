# pv-engine 计划（Rust + wgpu + WGSL 手书渲染引擎）

依据手册：Rust+wgpu+WGSL 手书程序化渲染引擎实战手册（用户提供）。目标：承接 ComfyUI 双采素材，
独立出 MP4 审核片，也出 ProRes 4444 透明底 MOV 交 EffectCraft/FilmCraft 总装。

## 决策（与手册的差异，均为 ponytail 裁剪）

1. **M4 预览窗延后**：先用 `--frame` 单帧 PNG 命令覆盖 Agent 自查闭环；winit+notify 热重载等 M1-M3 验收后再加。
2. **着色器公共头**：`shaders/common.wgsl`（FrameUniforms/LayerUniforms/绑定 0~2）由 Rust 在加载时拼到每个全屏着色器前面，避免每份手抄一遍（手册模板 2/3 本就要求复用）。
3. **雪粒走手册 GPU compute 方案**，CPU 端播种一次（固定种子，可复现）；单帧随机访问时从镜头起点快进模拟。
4. **回读单 staging 缓冲**先行；双缓冲轮换等 profiler 说话再加。
5. **无纹理层**：`texture` 可为 null，绑定 1x1 透明纹理、着色器忽略采样——M1 渐变层靠这个，之后纯程序化层同理。
6. **坐标/时钟**：归一化坐标（中心 0,0），时间 `t = frame/fps` 确定性，禁止实时时钟（手册铁律）。
7. **音频偏移**：`audio.start_offset` 支持局部桥段（72.31s 起算），FFT 离线预计算逐帧特征后注入 uniform。

## 里程碑

- **M1 无头出片闭环**：main+spec+uniforms+gpu+export，渐变 WGSL → 管道 → 5s 1920x1080@24 `preview.mp4`。
  验收：ffprobe 时长/分辨率/帧率 + 抽帧 PNG 非黑且渐变随时间变化。
- **M2 分层合成 + 首个特效**：layer_blend 接 v9 五帧（finalblow/dissolveB3/streetC2/room/stepout），
  场景 `scene_72_87.json` 按 storyboard_v3_final 四拍；magic_eye 挂 A 拍漩涡中心；
  验收：单帧 PNG 目视为准 + ProRes 4444 透明 MOV ffprobe `yuva444p10le` 且 alpha 非全透。
- **M3 音频卡点 + GPU 粒子**：audio.rs 逐帧 bass/mid/high/beat_pulse；snow_sim 16K 粒子挂 C/D 拍。
  验收：魔眼光环随鼓点脉冲（抽帧对比）+ 每帧耗时打印，明显优于 CPU 逐颗模拟。
- **M4 预览热重载（延后）**：winit 窗口 + notify 监听 shaders/scene.json + 快捷键（Space/方向键/R/S）。

## 目录

```
pv-engine/
├── Cargo.toml
├── scene_72_87.json          # 72.31-87.36 四拍场景（指向 ../shots/keyframes_hand/v9*.png）
├── shaders/  common.wgsl layer_blend.wgsl gradient.wgsl magic_eye.wgsl water_ripple.wgsl snow_sim.wgsl output_tonemap.wgsl
├── src/      main.rs spec.rs audio.rs uniforms.rs gpu.rs export.rs
└── renders/
```

## Agent 铁律（手册 SOP）

1. 特效/节奏只改 scene.json + shaders/*.wgsl，非必要不改 src/*.rs。
2. 改完 WGSL 先跑 `pv-engine check-shaders`（退出码 0 才继续）。
3. 调参先 `pv-engine render --frame N --out x.png` 单帧自查，再整段渲染。
4. WGSL 条件分支内采样强制 textureSampleLevel。
5. 扩 Uniform 只改 uniforms.rs 的 encase 结构体并同步 WGSL 顺序，禁止手算对齐。

## 已知风险（速查）

- 回读撕裂 = 256B 行对齐未剥离 → copy_unpadded_frame 按 padded 切片。
- 透明边黑圈 = 预乘/反预乘混用 → 片元线性空间 rgb*=a，输出 Pass 反预乘。
- 发灰死白 = PNG 非 sRGB 上传或辉光未 tonemap → Rgba8UnormSrgb + Rgba16Float + ACES。
- WSL 无显示/GPU 直通未证实 → M1 先用 lavapipe(ICD lvp) 软渲染验证正确性，速度不够再切 Windows 构建。

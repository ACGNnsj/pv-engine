---
files:
  - "src/main.rs"
  - "src/preview.rs"
  - "src/particles.rs"
  - "src/gpu.rs"
  - "src/audio.rs"
  - "src/spec.rs"
---

# 任意一帧的输出只取决于帧号，与渲染顺序无关

同一场景的同一帧会经由多条路径渲染：整片顺序导出（`render` 主循环）、`--start` / `--end` / `--shot` 区间导出、`--frame` 单帧抽帧（`render_one`），以及预览窗的播放、跳帧、回跳和 A-B 循环（`draw_current`）。

**要求**：对给定的场景、资源和帧号 `f`，这些路径必须得到相同的画面。也就是说，传给 GPU 的每个输入只能由 `f`（以及由它算出的 `t`、`shot_t`、镜头索引）和场景数据决定，不能由"之前渲染过哪些帧"决定。具体来说：

- 粒子状态要从按镜头 ID 确定性播种的初始状态开始，用**绝对模拟步号**推进。每一步使用的音频特征帧，要由镜头起点和该步的绝对步号算出，不能从当前帧倒推。镜头起点帧必须直接由不变的 `shot.start` 和场景帧率 `canvas.fps` 算出，各路径用同一个值；不能用当前帧减去 `shot_time * fps` 来还原，因为 `shot_time` 是从当前帧算出的浮点数，不同帧还原出的起点会有微小差别，碰到 `ceil()` / `round()` 的整数边界时就会选中不同的音频帧。回跳（`target_step < sim_step`）时必须重新播种并重放。
- 转场需要的上一镜头尾帧，在每条路径上都要用同一套参数（`p_end`、`p_frame`、`build_frame_uniforms`）捕获。区间导出或抽帧如果从转场中途开始，必须先补捕获尾帧。
- 帧时间、镜头选择、转场进度 `u` 和缺省值（例如 `kind` 为空时按 `flash` 处理）在各路径上要用同样的公式和同样的取整方式。改其中一处时，其余路径要一起改，或者抽成共享函数。
- 不得引入依赖墙钟时间、随机数（未按镜头 ID 播种）或 `HashMap` 迭代顺序的渲染输入。

**为什么重要**：用户靠单帧抽帧和预览来检查成片。如果某帧单独渲染和顺序导出不一致，就会出现"检查时正常、成片出错"，而且很难复现。PR #1 的评审发现，`shot.start` 没有对齐帧时，顺序渲染和直接抽第 5 帧选中的音频记录不同（`[2,3,4]` 和 `[3,4,5]`），于是同一帧的粒子位置不同。

**不符合**（从当前帧倒推每步的音频帧，顺序推进时的取整结果与之不同）：

```rust
step_pu.sim_frame = frame - (steps_to_run - 1 - step);
```

**不符合**（用当前帧和 `shot_time` 还原镜头起点帧，浮点误差随渲染的帧而变）：

```rust
let start_frame = frame as f32 - shot_time * fps;
let abs_step = self.sim_step + step + 1;
step_pu.sim_frame = (start_frame + abs_step as f32 - 0.5).ceil().max(0.0) as u32;
```

例如 30 fps、`shot.start = 0.15` 时，顺序渲染在第 6 帧执行第 1 步，算出 `start_frame = 4.5`，选中音频帧 5；直接抽第 12 帧时算出 `start_frame ≈ 4.5000005`，同一第 1 步却选中音频帧 6。

**符合**（起点帧只由不变的 `shot.start` 和场景帧率算出，再加上绝对步号，与渲染的是哪一帧无关）：

```rust
// shot_start 即 shot.start，由调用方原样传入，各路径相同
let start_frame = shot_start * fps;
let abs_step = self.sim_step + step + 1;
step_pu.sim_frame = (start_frame + abs_step as f32 - 0.5).ceil().max(0.0) as u32;
```

评审时，如果改动影响某帧的输入，就把它分别放到顺序导出、`render_one`、区间导出和预览四条路径里推一遍，确认结果一致。

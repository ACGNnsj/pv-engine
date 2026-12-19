# pv-engine

Rust + wgpu + WGSL 的手书 / 动画 PV 渲染引擎：读取 scene JSON，逐帧合成图层与后处理，导出 H.264 MP4 或 ProRes 4444 透明 MOV。

## 特性

- 图层合成：位置 / 缩放 / 旋转 / 不透明度关键帧，支持线性、`ease_in`、`ease_out`、`ease_in_out`、`cubic_bezier`
- 混合模式：`normal`、`add`、`screen`、`multiply`
- WGSL 后处理链：调色、扬沙、雪、沸线、魔眼、沙尘、挂坠辉光、沙化雪
- GPU 粒子：Compute 模拟 + Instanced 绘制，按镜头 ID 确定性播种，抽帧可快进
- 音频特征：`bass` / `mid` / `high` / `beat_pulse`（频谱通量起音检测）
- 无头渲染、单帧抽帧、透明通道输出
- Dynamic Uniform Buffer + 双缓冲异步回读

## 环境

- Rust（edition 2021）
- 支持 Vulkan / Metal / DX12 的 GPU 适配器（WSL 需 GPU 直通，否则退回软件 llvmpipe）
- `ffmpeg`（导出视频时需要，位于 PATH）

## 构建

```bash
cargo build --release
```

## 用法

以下用 `cargo run --release --` 代替 `pv-engine`。

整片渲染（不透明 MP4）：

```bash
cargo run --release -- render --scene scene_v16b.json --out-dir renders
```

单帧抽帧（PNG 自查）：

```bash
cargo run --release -- render --scene scene_v16b.json --frame 300 --out renders/check_300.png
```

透明通道（ProRes 4444 MOV）：

```bash
cargo run --release -- render --scene scene_v16b.json --transparent --out-dir renders
```

编译校验全部着色器：

```bash
cargo run --release -- check-shaders
```

## 场景格式

最小示例（`scene_m1.json`）：

```json
{
  "canvas": {"width": 1920, "height": 1080, "fps": 24, "duration": 5.0, "transparent_output": false},
  "shots": [{
    "id": "M1", "start": 0.0, "end": 5.0,
    "camera": {"offset": [0.0, 0.0], "zoom": 1.0},
    "layers": [{
      "id": "grad", "texture": null, "shader": "gradient.wgsl", "parallax": 1.0,
      "pos": [0.0, 0.0], "scale": [1.0, 1.0], "rotation": 0.0, "opacity": 1.0,
      "blend": "normal", "params": [0.0, 0.0, 0.0, 0.0]
    }]
  }]
}
```

- `canvas`：画布尺寸、帧率、时长、是否默认透明输出。
- `audio`（可选）：`path`、`fft_size`、`smoothing`、`start_offset`（音轨从第几秒起算）。
- `shots[]`：`id`、`start`、`end`、`camera`、`layers`、`particles`、`transition`、`post_effects`。
- `layers[]`：`id`、`texture`（相对 scene 文件的路径，可为 null）、`shader`、`parallax`、`pos`、`scale`、`rotation`、`opacity`、`blend`、`params`。
- 动画值可写常量（`1.0`、`[0.2, 0.5]`），或关键帧数组：

```json
[{"t": 0.0, "v": [0, 0], "ease": "ease_in_out"},
 {"t": 0.928, "v": [-0.006, -0.002]}]
```

关键帧字段：`t`（秒）、`v`（标量或定长数组）、`ease`（可选）、`ctrl`（`cubic_bezier` 的控制点）。

## 着色器

`shaders/` 内：`bg_air`、`boil_lines`、`camera_breath`、`desert_wind`、`fg_dust`、`grade`、`gradient`、`layer_blend`、`magic_eye`、`output_tonemap`、`pendant_glow`、`sand_to_snow`、`snow_fall`、`snow_sim`、`snow_draw`、`text_reveal`、`water_ripple`，以及公共头 `common.wgsl`。

## 测试

```bash
cargo test
```

覆盖：贝塞尔插值与关键帧边界、`AnimVec` 双层数组拒收、音频首帧/缺失文件边界、`copy_unpadded_frame` 的 256B 行对齐。

## 目录

```
src/         main.rs spec.rs gpu.rs particles.rs audio.rs export.rs uniforms.rs
shaders/     WGSL 图层 / 后处理 / 粒子着色器
scene_*.json 示例与制作场景
renders/     渲染产物（已被 .gitignore 排除）
```

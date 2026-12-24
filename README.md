# pv-engine

Rust + wgpu + WGSL 的手书 / 动画 PV 渲染引擎：读取 scene JSON，逐帧合成图层与后处理，导出 H.264 MP4 或 ProRes 4444 透明 MOV。

## 特性

- 图层合成：位置 / 缩放 / 旋转 / 不透明度关键帧，支持线性、`ease_in`、`ease_out`、`ease_in_out`、`cubic_bezier`
- 图层矩形裁切 `clip`：归一化 `[x0, y0, x1, y1]`，支持关键帧分屏拉幕；圆形软边遮罩 `layer_circle_mask.wgsl`
- Python 场景辅助：`scripts/pv_builder.py` 可缓存生成横排、竖排与大字透明 PNG
- 混合模式：`normal`、`add`、`screen`、`multiply`
- WGSL 后处理链：调色、扬沙、雪、沸线、魔眼、沙尘、挂坠辉光、沙化雪
- HDR 线性空间 GPU 转场：`flash`、`cross`、`wipe`、`slide`、`radial`（径向模糊闪切）、`chroma`（色散推进）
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
cargo run --release -- render --scene scenes/scene_v16b.json --assets-dir .. --out-dir renders
```

单帧抽帧（PNG 自查）：

```bash
cargo run --release -- render --scene scenes/scene_v16b.json --assets-dir .. --frame 300 --out renders/check_300.png
```

透明通道（ProRes 4444 MOV）：

```bash
cargo run --release -- render --scene scenes/scene_v16b.json --assets-dir .. --transparent --out-dir renders
```

预览窗（`preview` feature，默认开启）：

```bash
cargo run --release -- preview --scene scenes/scene_v16b.json --assets-dir .. --frame 120
```

`--assets-dir`：场景里纹理与音轨相对路径的根目录；省略时按场景文件所在目录解析。场景文件已收拢到 `scenes/`，路径不再写死本机绝对路径。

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
- `layers[]`：`id`、`texture`（相对 `--assets-dir` 或场景目录的路径，可为 null）、`shader`、`parallax`、`pos`、`clip`、`scale`、`rotation`、`opacity`、`blend`、`params`。`clip` 为可选的归一化 `[x0, y0, x1, y1]`（左上角为 `[0, 0]`），支持关键帧动画；零面积裁切会跳过该图层绘制。
- `transition`（可选）：`kind`（见转场列表）与 `dur`（秒），在镜头开头做 HDR 转场。
- 动画值可写常量（`1.0`、`[0.2, 0.5]`），或关键帧数组：

```json
[{"t": 0.0, "v": [0, 0], "ease": "ease_in_out"},
 {"t": 0.928, "v": [-0.006, -0.002]}]
```

关键帧字段：`t`（秒）、`v`（标量或定长数组）、`ease`（可选）、`ctrl`（`cubic_bezier` 的控制点）。

## 着色器

`shaders/` 内：`bg_air`、`boil_lines`、`camera_breath`、`desert_wind`、`fg_dust`、`grade`、`gradient`、`layer_blend`、`layer_circle_mask`、`magic_eye`、`output_tonemap`、`pendant_glow`、`sand_to_snow`、`snow_fall`、`snow_sim`、`snow_draw`、`text_reveal`、`transition`、`water_ripple`，以及公共头 `common.wgsl`。

Python 排版（可选）：

```bash
python3 -m pip install -r scripts/requirements.txt
python3 -m unittest discover -s scripts -t scripts -v
```

`render_text_png(...)` 会按文字、字体、字号、颜色、方向、行距与 padding 生成哈希文件名，缓存于 `<assets-dir>/_text/`。

`layer_circle_mask.wgsl` 的参数为 `[center_x, center_y, radius, feather]`；半径按画布高度计算。省略 `params` 时，引擎提供 `[-1, -1, 0, 0]`，让 shader 使用中心与默认半径/羽化；显式圆心 `0` 表示画布左上角。

## 测试

```bash
cargo test
```

覆盖：贝塞尔插值与关键帧边界、`AnimVec` 双层数组拒收、音频首帧/缺失文件边界、`copy_unpadded_frame` 的 256B 行对齐。CI（GitHub Actions）在 push/PR 时跑 `cargo test` 与 `cargo test --no-default-features`。

## 目录

```
src/         main.rs spec.rs gpu.rs particles.rs preview.rs audio.rs export.rs uniforms.rs
shaders/     WGSL 图层 / 后处理 / 粒子 / 转场着色器
scenes/      示例与制作场景
renders/     渲染产物（已被 .gitignore 排除）
.github/     CI
```

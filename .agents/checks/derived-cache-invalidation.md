---
files:
  - "src/preview.rs"
  - "src/gpu.rs"
  - "src/particles.rs"
---

# 底层资源变化时必须作废派生缓存

引擎和预览窗把很多由其他状态派生出来的东西缓存起来，跨帧复用：

| 缓存 | 依赖的状态 | 现有作废点 |
| --- | --- | --- |
| `PreviewState::cached_trans_prev`、`Engine::trans_prev_valid` | 画布尺寸（`trans_prev` 纹理）、场景、着色器、纹理、音频特征 | `reload_scene`、`reload_shaders`、纹理热重载、`resize_canvas` |
| `tex_cache`、`Engine::tex_bg_cache` | 纹理文件内容、`layer_buf` / 布局（`ensure_layer_capacity`）、画布资源 | `clear_texture_cache`、`ensure_layer_capacity` |
| `Engine::pipeline_cache` | `common.wgsl` 前缀与各着色器文件 | `reload_shaders` |
| `ParticleSystem::active_shot` / `active_shader` / `sim_step`、`sim_bg` | 音频特征缓冲、存储缓冲、模拟 uniform 缓冲、粒子模板 | `set_audio_features`、`seed`、扩容分支 |

**要求**：只要改动重建、替换或修改了上表"依赖的状态"中的任何一项（新建纹理 / 缓冲 / 绑定组、改尺寸、换音频特征、重载着色器或纹理、重构这些路径），同一路径上必须同时作废所有依赖它的缓存，或者能说明该缓存与这项变化无关。新增缓存时，要在所有会让它过期的地方加上作废逻辑。

**为什么重要**：这些缓存过期不会报错，只会让预览静默显示错误画面，例如转场用的是旧尺寸、旧镜头的尾帧，粒子还按旧音频的轨迹在动，绑定组指向已经释放的缓冲。这样预览就和导出对不上。此前的评审已多次发现这类问题：画布缩放后没有重置 `cached_trans_prev`（PR #3），音频特征改变后粒子没有重新播种（PR #1）。

**不符合**（重构后缩放分支漏掉了转场快照缓存）：

```rust
if st.eng.width != width || st.eng.height != height {
    st.eng.resize_canvas(width, height);
    Self::clear_texture_cache(st);
    // cached_trans_prev 仍指向旧 trans_prev 纹理里的内容
}
```

**符合**：

```rust
if st.eng.width != width || st.eng.height != height {
    st.eng.resize_canvas(width, height);
    Self::clear_texture_cache(st);
    st.cached_trans_prev = None;
}
```

同理，替换 `audio_buf` 的函数必须同时清空 `active_shot` / `active_shader` 并把 `sim_step` 归零，见 `ParticleSystem::set_audio_features`。替换 `layer_buf` 时必须重建引用它的绑定组，并清空 `tex_bg_cache`，见 `ensure_layer_capacity`。

评审时，对每个新建或替换资源的赋值，都要查一遍上表里依赖它的缓存，确认同一路径上已经作废。

# H3 文本编码加速器（H3_ClipAccel）

MiniMax-H3 的文本编码器是 Qwen3VL-32B，int8 权重 27 GB。在 16 GB 的 AMD RX 9060 XT 上，它只能跑 CPU，单段编码 **96.5 秒**。本节点把这一段改成 llama.cpp + GGUF，用 AMD GPU（ROCm）跑 30 层：

```
首次（无缓存）  视觉塔 47 s + llama.cpp 14 s  ≈ 61 s
再次（命中）    28 ms
```

节点名保留旧类名 `H3_ClipLoaderGPU`，显示名改为「H3 文本编码加速器」。它不只做加载，是编码阶段加速的总入口：选路、抓输入、算 conditioning、复用缓存都在这一个节点里。

---

## 适用设备

**实测环境**（本文所有数字都来自这一套）：

| 项 | 配置 |
|---|---|
| GPU | **AMD Radeon RX 9060 XT 16 GB**（RDNA4 / gfx1200 / RX 9000 系） |
| CPU | AMD Ryzen 7 9700X，8 核 16 线程 |
| 内存 | 64 GB DDR5 |
| 系统 | Windows 11 |
| ROCm | 7.16 |
| PyTorch | 2.14.0 + rocm10.1 |
| ComfyUI | 0.48.0 |
| llama-cpp-python | 0.3.44（ROCm 预编译 wheel） |

**这个节点是围绕 16 GB 显存设计的。** 编码阶段分两段跑，两段不重叠：

| 阶段 | 显存峰值 |
|---|---|
| 视觉塔（bf16，GPU） | 约 8 GB |
| llama.cpp Q4_K_M，ngl=30 | 约 10 GB |

所以 16 GB 刚好够。节点在就地重建前会查 `torch.cuda.mem_get_info()`，可用显存低于 10 GB 就直接回退原生 CPU 路径，不会硬撑到 OOM。

**其他平台**：

| 平台 | 状态 |
|---|---|
| AMD RX 9000 系（RDNA4，gfx1200 / gfx1201）+ ROCm | **已实测** |
| 其他 AMD + ROCm（RDNA3 及更早） | 理论可行，需换对应架构的 llama-cpp-python wheel，**未实测** |
| NVIDIA + CUDA | 理论可行，需换 CUDA 版 llama-cpp-python，**未实测** |
| Apple Silicon / Metal | **需要改代码**：节点里直接用了 `torch.cuda.mem_get_info()` 和 `cuda:0` 设备串 |

强调「90 系」的原因是 **ROCm 对 `gfx1200` 的正式支持到 6.4 之后才有**，ROCm 版本不够根本装不上这张卡；并不是节点只能在 90 系上跑。

---

## 为什么不能直接把 32B 放上卡

四条路全部实测过，**公平条件下无一例外更慢**：

| 配置 | 编码耗时 |
|---|---|
| int8 TE / CPU（PyTorch，生产基准） | 96.5 s |
| int4 TE / GPU 全量常驻 | >302 s |
| int4 TE / GPU 用完即卸 | >302 s，内存峰值 39.59 GB 溢出 GTT |
| int4 TE / GPU 部分上卡 10 GB | >498 s |
| DisTorch2 expert 9.5 GB | >517 s |

根因不是算力：留在内存的那部分权重，**每层都要跨 PCIe 搬一次**，搬运算术赢不了纯 CPU 连续读。部分上卡分配本身是成功的（9.55 GB 上卡 / 4.7 GB 留内存），但编码从 280 s 劣化到 498 s。ComfyUI-MultiGPU 的 DisTorch2 分配几乎一样、还更慢，因为它把 258 个极小的 norm 层单独钉在卡上，增加了往返同步。

所以本节点的默认档是「原生」，上卡各档只作留档对照，换大卡再验。

---

## 它怎么做的

1. `encode_token_weights` 入口拿到 `token_weight_pairs`，里面已有完整 token 序列和参考图像素。
2. 按内容算指纹（token id + 图像像素 + 权重）。
3. 指纹目录下有 `cond.npy` 就直接返回；没有就地算。
4. 就地算：视觉塔（GPU, bf16）→ 文本查表 → 拼序列 → M-RoPE 四分量 → llama.cpp（Q4_K_M，30 层上卡）→ 乘尺度系数。
5. 落盘 `cond.npy` / `tags.npy` / `embeds.npy` / `pos.npy` / `meta.json`，下次直接复用。

**全程不跑那 50 层 PyTorch 前向**，也不需要拦截 `forward`。

---

## 性能

| 项 | 原生 CPU | 本节点 |
|---|---|---|
| 文本编码 | 96.5 s | **61 s**（首次）/ **28 ms**（缓存） |
| 整段（段 3，158 帧 1152×640） | 681.4 s | **404.7 s** |
| 采样 | 52.4 s/it | 57.1 s/it |

编码这一段省 96 秒，整段快 41%。采样速度不受影响，57.1 与 52.4 的差异是运行波动，不是编码路径带来的。

llama.cpp 吞吐实测：6935 token，ngl=30，**502 t/s**（13.8 s）。显存被别的进程占走时会掉到 155 t/s，见下文「显存时序」。

---

## 质量

599 token 对照（同一条 `<Picture 1>:` + 一张图 + 一句正文），逐 token 归一化余弦：

| 区段 | 余弦 |
|---|---|
| 文本段 | **0.9960** |
| 视觉段 | 0.8130 |
| 尾部正文 | **0.9942** |

> 表中是本节点**当前**行为，视觉段含 deepstack 输入侧近似。补齐 deepstack 后视觉段实测 **0.9928**，见下方更正。

视觉段的差距**已完整归因**：

- 视觉塔本身逐元素等价（`maxabs 0.000296`，余弦 1.000000），M-RoPE 顺序也是最优解。
- 剩下的 100% 来自 **deepstack 中间层注入**——ComfyUI 把视觉特征注入 transformer 第 8/16/24 层，本节点当前用输入侧近似代替（见下方更正）。
- 用输入侧近似 `+1.1×(d0+d1+d2)` 把视觉段从 0.7488 补到 **0.8130**；再多补不动（+1.0× 得 0.8126，+1.2× 得 0.8127，+2.0× 回落到 0.7939）。
- 有 deepstack 对照 0.7487、无 deepstack 对照 0.9634 —— 说明**除 deepstack 之外全部正确**。

段 3 实拍画面与 32B 基线一致：两只角色都在、左右位置没反（邵左潭右）、票根 007 在桌上、米粉店场景与热汤都对。

### 两个已知的结构性缺陷

**① 模长被拉平。** GGUF 转换时补了 `output_norm = ones(5120)`。llama.cpp 的 `llama_get_embeddings_ith` 返回的是过完 final RMSNorm 的向量，norm 权重全 1，所以每行 rms 恒等于 1，乘 4.34 只是补了个平均尺度。真实 hidden state 是逐 token 变化的，这部分信息丢失了。图结构上跳过不了这一层。

**② deepstack 目前只能近似（2026-12-11 更正：其实可以补齐）。** 0.8130 是输入侧偏移的上限。早期"llama.cpp 的 C API 没有 deepstack 注入接口"是错的——构建里有 `n_deepstack_layers` 键与注入代码，只是 GGUF 没写 `qwen3vl.n_deepstack_layers`，`required=false` 静默取 0，`n_embd_inp` 才掉回 5120。给 GGUF 补上该键（=3）并按 **20480 宽**喂入后，实测视觉段 **0.9928**（全序列 0.9929；CPU / ngl=0 / 1037 token），编码耗时不变。节点侧落地尚未做：需要喂 20480 宽 + 真 deepstack 并删掉 1.1 近似。

⚠️ **键与节点必须同版本上**：带键的 GGUF 配 5120 宽喂法会被按 20480 步长越界读，`rc=0` 不报错、只出 0.555 的静默废片。

① 来自 llama.cpp 的固定 graph，不改源码解决不了；② 不需要改源码，补一个 GGUF 元数据键即可（节点侧改动待做）。

---

## 参数

| 参数 | 说明 |
|---|---|
| `clip_name` | 文本编码器文件；`auto` 按体积从大到小挑第一个放得下的 |
| `type` | 与官方 CLIPLoader 一致，H3 用 `minimax` |
| `accel` | 加速路线，见下表 |
| `cache_dir` | 缓存根目录，默认在节点目录下的 `_cache`；工作流里可显式指定别的位置 |
| `cond_file` | 直指一个 `cond.npy`；留空则按指纹在 `cache_dir` 里找。**跨段复用要留空**，写死会把这段的 conditioning 喂给别的段 |
| `gguf_name` | 就地重建用的 GGUF；留空 = TE 同目录的 Q4_K_M，也可写绝对路径 |
| `ngl` | llama.cpp 上卡层数，默认 30（50 层里最划算） |
| `deep` | deepstack 输入侧近似系数，默认 1.1；0 = 完全不加 |
| `vram_gb` | 仅「部分上卡」生效，显存预算 6~14 |
| `strict` | 放不下时：`否` 回退 CPU，`是` 直接报错 |
| `precheck` | 加载前按文件体积估显存，省一次 OOM 尝试 |

### accel 七档

| 档位 | 行为 |
|---|---|
| `原生` | 官方 CPU 路径，对照基线 |
| **`llama.cpp 复用缓存`** | **主力**：命中就返回，缺失就地算 |
| `llama.cpp 抓取输入` | 只落 `pairs.pkl` 然后主动中止，几秒完成，供离线分析 |
| `default` | 同官方 CLIPLoader |
| `cpu` | 强制 CPU |
| `cuda:0 部分上卡` | 按 `vram_gb` 逐层放，需 `--disable-dynamic-vram`；**实测不可用** |
| `cuda:0 用完即卸` | 编码完立刻释放显存 |
| `cuda:0` | 全量常驻，会把 DiT 挤成半驻留 |

---

## 缓存布局

```
<cache_dir>/<指纹>/
    cond.npy     conditioning (1, N, 5120) float32
    tags.npy     视觉区间标记 (N)，0 = 视觉块（前后各扩 1）
    embeds.npy   拼好的输入序列 (N, 5120)
    pos.npy      M-RoPE 四分量 (4, N) int32
    meta.json    段号/seq/视觉区间/rms/参数
```

指纹 = sha1(token id 序列 + 参考图像素 + 权重) 前 16 位。**token 必须进指纹**——只算图像的话，改台词仍会命中旧缓存，画面还是老语义。这个坑踩过，见下。

缓存一份约 135 MB（`cond.npy`）+ 135 MB（`embeds.npy`）。

---

## 踩过的坑

### 1. 指纹漏 token（最危险）

第一版 `_iter_pairs` 判定是 `isinstance(obj[0], (str, dict))`，而 token 项是 `(21604, 1.0)`，首元素是 **int**，于是所有文本 token 被跳过，只把图像算进指纹。后果：**改了台词、只要参考图没变，就命中旧缓存，画面完全不更新，且不报错。**

### 2. 不要试图拦 `forward`

抓取阶段想在 `MiniMaxQwen3VL.forward` 入口落盘并中止，连续试了四种姿势全部失败：实例属性挂不住（`ModelPatcher` / dynamic-vram 包装会绕过）、类级 patch 也不触发、`process_tokens` 也不进。表现是 `encode` hook 进了、`forward` hook 不进，只落 `pairs.pkl` 没有 `embeds.npy`，然后每次抓取都白跑一遍 50 层 CPU 前向（就是那 96 秒）。

**正确做法**：`encode` 拿到的 `pairs` 里已经有完整图像和 token，直接在 `encode` 里算完返回，根本不需要往下走。

### 3. `n_batch` 必须 ≥ token 数

```
GGML_ASSERT(n_tokens_all <= cparams.n_batch) failed
```

6935 token 塞进 `n_batch=2048` 直接断言失败、进程崩。按 `1 << (total-1).bit_length()` 取 2 的幂，6935 → 8192。

### 4. `llama_batch_init` 的三个调用坑

- 返回的 `n_tokens` 是 0，`llama_decode` 看到 0 会**立刻返回 -1 且不打印任何日志**，必须手动 `b.n_tokens = n`。
- `llm.reset()` 不清 KV cache，第二次 decode 会报 M-RoPE 位置越界。用 `llm._ctx.memory_clear(True)`（必须传 data 参数）。
- `b.pos` 改指向 Python 数组后 `llama_batch_free` 会 free 非法指针导致堆破坏（exit -1073740940）。用 `llama_batch_init(4*n, 5120, 1)` 让 C 自己分配 4 倍位置空间。

### 5. M-RoPE 要自己分配 4 分量

`llama_batch_init` 只按 token 数分配 `pos`，但 mrope 需要 4 份，源码里 embd 输入是原样按 section-major 读取：

```cpp
// embd entry: tokens[i].pos as-is
udata->pos[j*n_tokens + i] = batch.pos[j*batch.n_tokens + i];
```

所以自己分配 `4*n` 个 int32，按 `pos[section*n + i]` 填 `(t, h, w, 0)`。

**Windows 上必须用 `ctypes.c_int32`**：`c_long` 是 32 位但会报 `TypeError: incompatible types, LP_c_longlong instead of LP_c_long`，`c_int64` 直接不匹配。

位置规则用官方 `qwen2vl_mrope_position_ids`：文本按序号递增；图像段 `t` 固定为视觉起点，`h` 跑 `grid_h//2` 行、`w` 跑 `grid_w//2` 列；图像之后的文本从 `起点 + max(grid)//2` 继续。**不能简化成 1D 递增**——那样视觉段的二维空间结构会被拉成一条直线（视觉段余弦从 0.671 掉到 0.613，尾部正文从 0.984 掉到 0.578）。

### 6. 视觉塔输入必须用扁平 patch

`process_qwen2vl_images` 产出的是 `(N, 1536)` 扁平化 patch，不是 `[1,3,2,H,W]` 五维张量。`patch_embed` 对两种形状的 `view` 顺序不同，传五维会把整张图的 patch 序列打乱（余弦掉到 0.447）。

另外 `Qwen3VLVisionModel.forward(x, grid_thw, premerge=None)` 返回 `(merged, deepstack_list)`，`deepstack_list` 是 `list[3]` 不是 tensor，要 `out[0]` 取 merged。

### 7. 显存时序

ComfyUI 进程残留占着显存时，llama.cpp 只会把部分层放上卡，吞吐从 502 t/s 掉到 155 t/s（编码从 14 秒变 45 秒），**不会报错**。所以节点在就地重建前会检查 `torch.cuda.mem_get_info()`，低于 10 GB 直接回退原生编码。

---

## 已证伪的路线（别重复）

| 路线 | 结果 |
|---|---|
| ClipProj 4B/8B 线性投影 | 速度达标，但**角色左右关系全部颠倒**（换 8B 也一样，是投影本身丢掉了结构属性） |
| 单卡 all-in-one `ClipProjLoader` | 采样劣化到 117.85 s/it |
| Q2_K GGUF 上卡 | 9.58 GB 常驻，编码 420 s、采样 61.91 s/it、整段 891.9 s，比基线慢 210 s |
| `GGML_VULKAN_DISABLE=1` | 对该 build 无效 |
| `llama_get_embeddings_layer_inp` 抓未归一化输出 | ASSERT 崩溃 |
| `llama-server` 三个接口 | 都不支持多模态 hidden state |
| int8 在 CPU 上加速 | `model_management.py:2196` 硬禁用；实测 `_int_mm` CPU 878 GFLOP/s，bf16 matmul 2745 GFLOP/s，int8 反而慢 3 倍 |

---

## 安装

把本目录放到 `ComfyUI/custom_nodes/H3_ClipLoaderGPU/`，重启 ComfyUI。

节点在菜单里叫「H3 文本编码加速器」，类名 `H3_ClipAccel`，旧类名 `H3_ClipLoaderGPU` 仍可用。

`llama-cpp-python` 需要 **ROCm 预编译版**（实测 0.3.44）。本地 DLL 已含 mrope sections 与 `llama_batch.pos` 四分量支持。CUDA 版是另一套 build，本节点没有在其上验证过。

### 发布前检查

```bash
python tools/check_sensitive.py            # 手动全量检查
python tools/install_hooks.py              # 装成 pre-commit
```

拦截本地盘符路径、家目录、密钥前缀、私钥块、内网地址、超大文件，以及 `.private_words.txt` 里的私人词表（已 gitignore）。

---

## 许可

MIT

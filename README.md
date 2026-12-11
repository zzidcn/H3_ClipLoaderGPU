# H3 文本编码加速器（H3_ClipAccel）

MiniMax-H3 的文本编码器是 Qwen3VL-32B，int8 权重 27 GB。在 16 GB 的 AMD RX 9060 XT 上，它只能跑 CPU，单段编码 **96.5 秒**。本节点把这一段改成 llama.cpp + GGUF，用 AMD GPU（ROCm）跑 30 层：

```
首次（无缓存）  视觉塔 70 s + llama.cpp 14 s  ≈ 84 s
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
| 视觉塔（**fp32**，GPU） | 约 8 GB |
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
2. 按内容算指纹（**模式盐** + token id + 图像像素 + 权重）。
3. 指纹目录下有 `cond.npy` 就直接返回；没有就地算。
4. 就地算：视觉塔（GPU, **fp32**）→ 文本查表 → 拼 **20480 宽**序列（主 hidden + 三层 deepstack 槽）→ M-RoPE 四分量 → llama.cpp（Q4_K_M，30 层上卡）→ 乘尺度系数。
5. 落盘 `cond.npy` / `tags.npy` / `embeds.npy` / `pos.npy` / `meta.json`，下次直接复用。

**全程不跑那 50 层 PyTorch 前向**，也不需要拦截 `forward`。

---

## 性能

| 项 | 原生 CPU | 本节点 |
|---|---|---|
| 文本编码（缓存未命中，首次） | 96.5 s | **约 26 s**（视觉塔 fp16 5 s + llama.cpp 14 s + 加载 4 s + 零碎 3 s）|
| 文本编码（缓存命中） | — | **28 ms** |
| 整段（段 3，158 帧 1152×640） | 681.4 s | **404.7 s** |
| 采样 | 52.4 s/it | 57.1 s/it |

**v1.6.1 起首次重建从 84.3 s 降到 34 s**：视觉塔的 `patch_embed` 是一个 `Conv3d(3→1152, kernel=stride=[2,16,16])`，
在 ROCm 上单图要 8.3 s（27 层 Transformer 加起来才 1.3 s、merger 0.01 s）；输入本来就是 flat patch，
数学上等价于一次 1536→1152 矩阵乘，换成 `addmm` 只要 3 ms。5 图视觉塔 48.8 s → 11.3 s，
输出 maxabs 差 1.1e-5，vs 原生 32B 真值余弦 0.984060 → 0.984079（没有变差）。

**v1.6.2 起原生回退路径也提速**：节点回退原生时（显存不足 / GGUF 缺键 / 不带加速），
视觉塔挂在 `clip.cond_stage_model.visual` 上，同样吃那 41 s 的 Conv3d 病态，节点会给**那个实例**打同样的补丁
（实测单图 patch_embed 10.3 s → 0.0000 s）。**只在 GPU 上生效**——CPU 上 Conv3d 反而更快
（0.07 s/图 vs 矩阵乘 0.35 s/图），所以每次调用按设备判断，落在 CPU 自动走原实现。

**v1.6.3 起视觉塔默认 fp16，34.6 s → 26.5 s**：5 图视觉塔 12.4 s → 4.9 s，整条链路正好省 8.1 s
（不是把成本挪到别处）。质量代价 vs 原生 32B 真值余弦 0.984297 → 0.983683（-0.0006），
只相当于 Q4 GGUF 本身 0.0157 误差预算的 4%，逐图差异与 fp32 复测波动同量级。
只用 fp16 不用 bf16：bf16 尾数 8 bit，同一输入余弦 0.9925 → 0.9865；fp16 尾数 11 bit，
视觉塔特征对 fp32 余弦 0.999900。要旧基线用环境变量 `H3_VIS_DTYPE=fp32` 退回。

生产里缓存总是命中（同一段、同素材、同提示词），所以实际省下的仍是那 96 秒，整段快 41%。
采样速度不受影响，57.1 与 52.4 的差异是运行波动，不是编码路径带来的。

llama.cpp 吞吐实测：6935 token，ngl=30，**497 t/s**（13.96 s）。显存被别的进程占走时会掉到 155 t/s，见下文「显存时序」。

---

## 质量

### v1.6.0 / v1.6.1（当前）

1037 token 对照（`<Picture 1>:` + 一张参考图 + 台词），走节点自己的 `load_clip`、缓存未命中、就地重建，
与 **32B 原生 deep 基线**逐 token 归一化余弦：

| 区段 | 余弦 |
|---|---|
| 全序列 | **0.9922** |
| 视觉段 | **0.9921**（p10 0.9898 / p50 0.9962 / p90 0.9978）|
| 文本段 | **1.0000** |

- `ngl=0`（纯 CPU）与 `ngl=30`（生产默认）数值完全一致（0.992173 / 0.992172），ngl=30 编码 2.51 s（413 t/s）。
- 剩余 0.007 来自 Q4_K_M 量化（权重余弦 0.9974），不是逻辑错误。

### 历史对照（同一口径）

| 版本 | 视觉段余弦 |
|---|---|
| 5120 宽、无 deepstack | 0.8704 |
| v1.5.x 输入侧近似 `+1.1×(d0+d1+d2)` | 0.8130 |
| **v1.6.0 真注入 20480 宽** | **0.9921** |

`cos(deep, nodeep) = 0.8767` —— deepstack 注入本身就是视觉段质量的主导项，其余环节（视觉塔、M-RoPE、文本查表）早已逐元素等价。

段 3 实拍画面与 32B 基线一致：两只角色都在、左右位置没反（邵左潭右）、票根「007 / 内场票」清晰可读。

> 画面只能做**结构性**判断，不能当数值证据：工作流里 `manager_settings.enhance.seed_control=randomize`，
> 每次跑 enhance 都换种子，两条 take 之间的方差远大于编码路径带来的差异
> （实测新旧两条 take 互相 MAD 45.69 / SSIM 0.3584，与各自对基线的 46.84 / 45.95 同一量级）。
> 要做严格 A/B，必须先把这个 seed 固定。

### 一个已解决、两个已知的结构性缺陷

**① 模长被拉平（未解决）。** GGUF 转换时补了 `output_norm = ones(5120)`。llama.cpp 的 `llama_get_embeddings_ith` 返回的是过完 final RMSNorm 的向量，norm 权重全 1，所以每行 rms 恒等于 1，乘 4.34 只是补了个平均尺度。真实 hidden state 是逐 token 变化的（原生逐 token rms 中位 3.87 / 均值 4.94），这部分信息丢失了。图结构上跳过不了这一层。**不影响方向**：余弦是逐 token 算的，尺度差异被约掉。

**② deepstack 已补齐（v1.6.0）。** 早期「llama.cpp 的 C API 没有 deepstack 注入接口」是错的——构建里有 `n_deepstack_layers` 键与注入代码，只是 GGUF 没写 `qwen3vl.n_deepstack_layers`，`required=false` 静默取 0，`n_embd_inp` 才掉回 5120。现在：

- 转换器（`gguf_fix_qwen3vl.py`）写 `qwen3vl.n_deepstack_layers = 3`，同时修正 `rope.freq_base` 5e6 与 `rope.sections = [24,20,20,0]`；
- 节点按 `n_embd_inp = 5120 × (1 + 3) = 20480` 喂入，三层 deepstack 填进 `5120×(k+1)` 槽位，由 llama.cpp 在第 0/1/2 层相加；
- 输入侧近似系数 `deep`（1.1）已从节点删除；缓存指纹加了模式盐 `ds-inject-20480`，v1.5.x 的老 `cond.npy` 自动失效，不会静默命中旧质量。

⚠️ **键与节点必须同版本上**：带键的 GGUF 配 5120 宽喂法会被按 20480 步长越界读，`rc=0` 不报错、只出 0.555 的静默废片。所以 `_build_cond` 先读这个键，缺键直接报错并回退原生编码。

**③ 量化本身的 0.007（未解决，也不打算解决）。** Q4_K_M 权重余弦 0.9974，换 Q5/Q6 体积和耗时都要涨，16 GB 卡上不划算。

---

## 参数

| 参数 | 说明 |
|---|---|
| `clip_name` | 文本编码器文件；`auto` 按体积从大到小挑第一个放得下的 |
| `type` | 与官方 CLIPLoader 一致，H3 用 `minimax` |
| `accel` | 加速路线，见下表 |
| `cache_dir` | 缓存根目录，默认在节点目录下的 `_cache`；工作流里可显式指定别的位置 |
| `cond_file` | 直指一个 `cond.npy`；留空则按指纹在 `cache_dir` 里找。**跨段复用要留空**，写死会把这段的 conditioning 喂给别的段 |
| `gguf_name` | 就地重建用的 GGUF；留空 = 默认名 `qwen3vl-32B-MiniMax-H3-Q4_K_M-llamacpp.gguf`，按 **TE 所在目录 → 其上级 → 各 `text_encoders` 根**依次找；也可写绝对路径 |
| `ngl` | llama.cpp 上卡层数，默认 30（50 层里最划算） |
| `vram_gb` | 仅「部分上卡」生效，显存预算 6~14 |
| `strict` | 放不下时：`否` 回退 CPU，`是` 直接报错 |
| `precheck` | 加载前按文件体积估显存，省一次 OOM 尝试 |
| `cache_keep` | **缓存保留份数**，默认 **20**，超出按最旧优先删；`0` = 不限份数（旧行为） |
| `cache_max_gb` | **缓存容量上限（GB）**，默认 `0` = 不限；扣到上限以下为止，与 `cache_keep` 任一先触发即清理 |
| `capture_keep` | **`cap_*` 抓取目录保留份数**，默认 **3**（一份实测可达 0.9 GB）；`0` = 不限 |
| `keep_debug` | 是否保留 `embeds/pos/pairs.pkl/vis_*` 等调试件，默认 **否**；关掉后单份缓存体积减半 |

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

指纹 = sha1(**模式盐** + token id 序列 + 参考图像素 + 权重) 前 16 位。**token 必须进指纹**——只算图像的话，改台词仍会命中旧缓存，画面还是老语义。这个坑踩过，见下。

v1.6.0 的模式盐是 `ds-inject-20480`：注入方式变了，指纹必须跟着变，否则会静默命中 v1.5.x 的 5120 宽老 `cond.npy`，质量悄悄退回 0.8130。

缓存一份 ≈ token 数 × 40 KB：`cond.npy` 与 `embeds.npy` 各 `N×5120×4` 字节（各 20 KB/token）。
实测 5545 token = **216.7 MB**；一集 6 段（提示词各不相同）≈ **1.3 GB**，十集连载 ≈ 13 GB。
每多一张参考图约 +1000 token ≈ +40 MB。

### 保留策略（v1.6.4）

v1.6.3 及以前只写不删，**重启也不清**，靠人手动删目录。v1.6.4 起由节点自己裁：

| 参数 | 默认 | 行为 |
|---|---|---|
| `cache_keep` | `20` | 份数上限，超出按 mtime 最旧优先删 |
| `cache_max_gb` | `0` | 容量上限；`0` = 不限。与份数上限任一先触发即清理 |

- 触发点：**每次命中缓存**后、**每次就地重建完**各裁一次（不需要重启或手动跑）。
- 只处理「目录里有 `cond.npy` 且不以 `cap_` 开头」的指纹目录；`cap_*` 是抓取模式的原始输入，**不动**。
- 刚写入/正在命中的那一份受保护，不会被当次清掉。
- 两个参数都设 `0` = 完全关闭清理，退回旧行为。
- 删缓存不会出错，只是同提示词下次要重算：视觉塔 3.8 s + llama 30 s ≈ 47 s（缓存命中是 20~30 ms）。

### 会累积的东西一共有四类（v1.6.5 起全部自动管）

| what | 单份体积 | 谁写的 | 策略 |
|---|---|---|---|
| 指纹缓存目录 | 217 MB（带调试件）/ **108 MB**（剥完） | `llama.cpp 复用缓存` 就地重建 | `cache_keep=20` + `cache_max_gb` |
| `pairs.pkl` / `vis_cache.npz` / `vis_deep*.npy` / `embeds.npy` / `pos.npy` / `*_backup.npy` | 每份 ≈ 110 MB | 抓取档、逐层 hook、v1.5.x 遗留 | `keep_debug=否` 时在裁剪里剥掉（只留 `cond.npy`+`tags.npy`+`meta.json`） |
| `cap_<时间戳>/` | **867 MB** | `llama.cpp 抓取输入` 档 | `capture_keep=3`，按最新留 |
| 半成品目录（有 `cond.npy` 没 `meta.json`） | 同指纹目录 | 重建中途崩 / v1.5.x 老模式盐 | 直接删（它们永远命中不了，只会挤占 keep 配额） |

**`meta.json` 是完整性哨兵**：重建时它最后写，命中时要求它在位。以前只看 `cond.npy` 有没有，
崩在写 `cond.npy` 之后就会留下半份缓存——命中后 `tags.npy` 缺失退化成全 1，视觉 tag 全丢，
画面悄悄掉质量，日志里只有一行“命中缓存”。`cond.npy` 现在也是先写 `.npy.tmp` 再原子替换。

**剥离调试件会刷新目录 mtime**（删文件就会改目录时间），LRU 会因此把最旧的目录误判成最新。
`_strip_debug()` 在剥完把原 mtime 写回去，别把这段删了。

启动时（`accel=llama.cpp 两档`）会打一行家底，方便发现「一直在涨」：

```
[H3-ENC] 缓存家底：6 份指纹 / 1.27 GB，1 份 cap / 0.85 GB，其它 0 MB（<cache_dir>）
```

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

### 8. 视觉塔必须 fp32（v1.6.0）

节点原先用 bf16 跑视觉塔（快，单图 10.9 s）。但原生 `comfy/text_encoders/qwen3vl.py:67` 是 `self.visual(image.to(device, dtype=torch.float32), grid)`——**fp32 喂入**。bf16 下同一输入的余弦从 0.9925 掉到 **0.9865**，1014 个视觉 token 里 185 个 cos<0.999、最差 0.66（max|diff| 5.24）。改 fp32 后 0.9922，代价只有视觉塔单图 10.9 s → 15.0 s。**这 0.006 是白丢的，没有理由用 bf16。**

### 9. GGUF 不在 TE 同目录 → 静默回退原生（v1.6.0）

TE 放在 `text_encoders/MiniMax-H3/`、GGUF 放在上一级 `text_encoders/` 是很自然的布局，但节点原先**只在 TE 同目录找 GGUF**。找不到时只打印一行「缺失，缓存未命中时回退原生」然后照常跑——而 llama 档的 TE 是留在 CPU 的，于是 32B 原生在 CPU 上跑十几分钟，**两次各卡 10~35 分钟**。

生产里这个 bug 一直没暴露，只因为缓存一直是命中的（根本不走到「找 GGUF」这一步）。现在候选目录是 TE 目录 → 其上级 → 各 `text_encoders` 根，绝对路径优先。

> 教训：**缓存命中会掩盖路径 bug**。凡是「缓存未命中才走」的分支，都要单独构造一次未命中的场景实测。

### 10. ROCm 上视觉塔的 Conv3d 慢 2700 倍（v1.6.1）

排查「视觉塔为什么 10 s/图」时，先怀疑过注意力后端和 batch：

- 5 图合并成一次 batched forward：53.7 s → 51.1 s，只省 2.6 s（数值等价 cos 1.00000000）→ 不是 kernel launch 数量问题
- 强制 SDPA：fp32 53.8 s（反而更慢）、fp16 46.1 s（只快 9%）→ 注意力后端不是瓶颈
- 微基准：这台卡 fp32 GEMM 7.6 TFLOP/s、fp16 38 TFLOP/s，27 层纯 GEMM 理论只要 0.42 s

分段计时才看出真相：**`patch_embed` 一个 Conv3d 吃掉 8.3 s**，27 层 Transformer 合计 1.3 s、merger 0.01 s。
它是 `Conv3d(3→1152, kernel=stride=[2,16,16])` 逐 patch 卷积，而输入本来就是 `(N, 1536)` 扁平 patch，
数学上等价于一次 1536→1152 矩阵乘——`addmm` 只要 **3 ms**。

节点只改**实例**（`vm.patch_embed.forward`），不动类全局，其它用同一类的工作流不受影响；
形状对不上自动走原实现。实测 patch_embed maxabs 差 1.1e-5，5 图视觉塔 48.8 s → 11.3 s，
vs 原生 32B 真值余弦 0.984060 → 0.984079。

> 教训：**先做分段计时再猜后端**。任务管理器那张「CPU 93% / GPU 2%」的截图其实就是答案——
> GPU 侧的三个优化手段全试过都只动 10%，说明时间根本不在 GPU 上。

### 11. 「decode 变快」是假象：必须看整条链路的总时间（v1.6.2）

试过把 `n_ubatch` 从 1024 放大到 8192（整段一次喂），decode 从 13.9 s 掉到 7.7 s，看着白赚 6 s。
**但总耗时 36.0 s ≈ 36.7 s 一点没变**，还多吃了 4.5 GB 显存、余弦从 0.984079 掉到 0.983954。

分段计时才看出真相：GPU 的活只是从 decode 窗口**挪到了取输出窗口**（取输出 1.1 s → 8.9 s），
合计 16.6 s 反而比 1024 的 15.0 s 更慢。`llama_decode` 返回时 GPU 还没算完，
谁第一个碰输出谁就替它等——ubatch 越大，攒在后面的活越多。

已撤回，`n_ubatch` 固定 1024（`_pick_ubatch` 保留函数体但直接返回 1024，附撤回原因）。

> 教训：**单段耗时不能当验收指标**。任何「某一步快了 N 秒」都要用整条链路的总时间复核，
> 否则就是把成本从 A 挪到 B 还以为赚了。验收标准应该是「总吞吐优于基线」，不是「某一阶段更快」。

顺带落地的两点（都在 v1.6.2）：
- **整块取 embeddings**：`llama_get_embeddings` 一次取完，替代 6935 次 `llama_get_embeddings_ith`
  （每次一次 host-device 往返）。结果**逐位一致**（maxabs 0），同步点从 6935 个降到 1 个。
- **原生回退路径也打 patch_embed 补丁**（见「性能」节），只在 GPU 上生效。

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

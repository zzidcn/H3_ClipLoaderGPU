# H3_ClipLoaderGPU

ComfyUI 自定义节点：让 MiniMax H3 的文本编码器在**显卡上**完成编码，编码结束后再让 DiT 上卡采样，两者不抢显存。

## 已验证不可行：ClipProj 4B/8B 投影（2026-12-11）

拿 [ComfyUI-ClipProj](https://github.com/nicolab28/ComfyUI-ClipProj) 的「小编码器 + 学到的线性投影替代 32B」在本机试过：能跑、确实省时间，但**角色的空间关系会错**，不作生产方案。

| 配置 | 整段（段 3 / 158 帧） | 采样 | 左右位置 |
|---|---|---|---|
| 32B int8 / CPU（本机生产） | 11.4 分钟 | 60.85 s/it | 正确 |
| 4B + `ClipProjApply` | 9.0 分钟 | 61.30 s/it | 颠倒 |
| 8B + `ClipProjApply` | 9.8 分钟 | 61.31 s/it | 颠倒 |

剧本写明「潭羊羊在画面右侧、邵羊羊在画面左侧」，32B 遵守，4B 和 8B 都做反。换更大的 8B（cos_test 0.8207，比 4B 的 0.8116 还高）没有解决 —— 所以这是**线性投影本身丢掉了可数/结构属性**，不是编码器不够大。

三条顺带实测：

- 单卡别用 all-in-one `ClipProjLoader`：它把编码器 pin 在卡上，实测采样劣化到 **117.85 s/it**（比 32B 慢一倍）。要用官方的 `CLIPLoader → ClipProjApply`。
- Comfy-Org 导出的 4B/8B 编码器可能剥掉 `visual.*`（4B 的 fp8_scaled 就是）。缺视觉塔时参考图失效，细节会退化：粗瓷碗从两个变一个、票根文字糊成色块。
- 判断有没有视觉塔，直接读 safetensors header 里的 `visual.merger.linear_fc2.weight`：shape[0] 是 2560/4096/5120 分别对应 4B/8B/32B，缺失就是纯文本塔。

## 先说结论：16 GB 卡上不划算

在 RX 9060 XT 16 GB + ROCm gfx1200 上实测，把 H3 文本编码器搬上显卡**没有收益，反而更慢**：

| 配置 | 编码耗时 | DiT 采样 |
|---|---|---|
| int8 TE / CPU | 286.7 s | 113.87 s/it |
| int4 TE / CPU | 286.4 s | 113.87 s/it |
| int4 TE / GPU 全量常驻 | 未单独计时 | 259.68 s/it |
| int4 TE / GPU 全量 + 编码后卸载 | **> 573 s，超时未完成** | 未测 |
| int4 TE / GPU 全量 + 用完即卸（2026-12-10 复测） | **> 302 s，未完成** | 未测 |
| int4 TE / GPU 部分上卡 10 GB（2026-12-10） | **> 498 s，未完成** | 未测 |
| DisTorch2 expert 9.5 GB（2026-12-10 对照） | **> 517 s，未完成** | 未测 |
| **int8 TE / CPU（生产基准，同日复测）** | **280 s** | **60.85 s/it** |

瓶颈不在算力。int4 convrot 是自定义量化格式，ROCm 上每层反量化的 kernel 开销压不住；叠加 aimdo 的 VBAR 分配器在 12.85 GB 占用下反复换页。所以节点默认值站 `default`（等同官方 CLIPLoader），`cuda` 各档留给换大卡或改跑 int8 满精度时再验。

### 部分上卡：已实测不可用，仅留档

`cuda:0 部分上卡` 需要在启动时加 `--disable-dynamic-vram`（否则 `ModelPatcherDynamic.patch_model` 的 `assert not load_weights` 会直接拒绝），此时走静态 `ModelPatcher` 的 lowvram 逐层逻辑，日志会出现：

```
loaded partially; 10240.00 MB usable, 9552.44 MB loaded, 4706.33 MB offloaded
```

分配本身是成功的（9.55 GB 上卡 / 4.7 GB 留内存），但编码从 280 s 劣化到 **498 s 以上**：上卡那部分算得快，留内存那部分每层都要跨 PCIe 搬一次，搬运算术赢不了纯 CPU 的连续读。

同条件下的第三方对照（ComfyUI-MultiGPU 的 `CLIPLoaderDisTorch2MultiGPU`，expert 模式 `cuda:0,9.5gb;cpu,*`）分配几乎一样（9.73 GB / 4.53 GB），但更慢（>517 s），因为它把 258 个极小的 norm 层单独钉在卡上，反而增加了往返同步。该仓库 2026-09-30 已归档，且与 ComfyUI 0.48 不兼容（`lowvram_available` 已被移除）。

附带发现：静态模式下 `interrupt` 后 `finally` 里的 `unpatch_model` **能正常执行**（实测 4432 ms 退回内存）；动态模式则不会，TE 会一直占着显存直到杀进程。


## 解决什么问题

ComfyUI 0.48 开启 `--enable-dynamic-vram` 后：

```python
def text_encoder_initial_device(load_device, offload_device, model_size=0):
    if comfy.memory_management.aimdo_enabled:
        return offload_device        # 无条件 CPU，连 model_size 都不看
```

结果是文本编码器无论多大都被放在 CPU。本机实测：int8 25.28 GB 放不下可以理解，但 13.93 GB 的 int4 明明塞得进 15.9 GB 显存，也一样在 CPU 上跑满 4 分 47 秒，而这段时间显存全程空闲。

官方 `CLIPLoader` 的 `device` 只给 `["default", "cpu"]`，没有 cuda 选项。

## 怎么绕过去

不改 ComfyUI 任何源码。`comfy.sd.load_clip` 的 `model_options` 本来就支持三个覆盖键（`comfy/sd.py:258-265`），aimdo 那个判断只是 fallback：

```python
model_options["load_device"]    = torch.device("cuda:0")
model_options["offload_device"] = torch.device("cpu")
model_options["initial_device"] = torch.device("cuda:0")   # 关键
```

## 安装

把本目录放到 `ComfyUI/custom_nodes/H3_ClipLoaderGPU/`，重启 ComfyUI。

节点在菜单里叫 **H3 CLIP Loader (可上显卡)**，类名 `H3_ClipLoaderGPU`。

## 参数

| 参数 | 说明 |
|---|---|
| `clip_name` | 文本编码器文件；选 `auto` 会按体积从大到小挑第一个放得下的档位 |
| `type` | 与官方 CLIPLoader 一致，H3 用 `minimax` |
| `device` | `default`（默认，同官方）/ `cpu` / `cuda:0 部分上卡`（按 `vram_gb` 预算逐层放，需 `--disable-dynamic-vram`；**实测不可用，见上**）/ `cuda:0 用完即卸`（编码完立刻释放显存）/ `cuda:0`（全量常驻，会把 DiT 挤成半驻留） |
| `vram_gb` | 仅 `部分上卡` 生效，给编码器的显存预算，默认 10、范围 6~14 |
| `strict` | `否`：放不下自动回退 CPU；`是`：放不下直接报错，便于确认是否真上卡 |
| `precheck` | 开：加载前用文件体积估一次显存，省掉一次 OOM 尝试（OOM 回退要白花几十秒） |

## 输出

- `clip`：CLIP 对象，接主节点的 `clip` 输入
- `info`：一行诊断，含体积、最终设备、实占显存、加载耗时

## 实测注意（参考经验，不是硬性限制）

- 各档体积（15.9 GB 卡）：int8 25.28 GB / nvfp4 14.61 GB / int4 13.93 GB。
- 曾有单次对比记录：int4 文本编码器出现角色配色与左右站位异常。这只是一次测试的观察，换参考图、换种子、换提示词都可能不同，建议自己复测后再决定，不要当作通用结论。
- 像素级一致性只在同一量化档内成立；换档后不要和旧片段混剪。

## 时序

```
default / cpu：       TE 在 CPU 编码 → DiT 进显存采样
cuda:0 用完即卸：     TE 整份进显存编码 → 编码完立即卸载释放 → DiT 进显存采样
cuda:0：              TE 整份进显存编码 →（不卸载）→ DiT 只能在半驻留状态采样
```

卸载走 `ModelPatcherDynamic.unpatch_model` → `partially_unload` → `vbar.free_memory`，在 aimdo 动态显存下能把 VBAR 占的显存真正还回去，这点已实测确认。

## 为什么不做「部分层上卡」

原本想在 TE 上只放 6 GB、其余留在内存。查源码发现这套环境做不到：

```python
# comfy/model_patcher.py:2221  ModelPatcherDynamic.patch_model
assert not load_weights     # 注释：自定义节点作者请改用 load_models_gpu()
```

aimdo 动态模式用的是 `ModelPatcherDynamic`，它的 `load()`（1935 行）根本不读 `lowvram_model_memory`，而是走 VBAR 分配器整份映射，没有「按预算逐层」这回事。官方的 lowvram 逐层逻辑只存在于静态 `ModelPatcher`（1009-1138 行），也就是**关掉 `--enable-dynamic-vram` 才生效**。生态里 ComfyUI-MultiGPU 的 `virtual_vram_gb` 是同一思路，它的文档也写明 aimdo 环境下只对主设备保持 aimdo、其他设备回退 legacy patching，同样踩不到这条路。


## 通过 ComfyUI Registry 安装（版本管理）

发布后可在 ComfyUI Manager 里直接搜 `H3 CLIP Loader` 安装与更新，无需手动 clone。

也可以命令行：

```bash
comfy node install h3-clip-loader-gpu
```

仓库信息见 `pyproject.toml` 的 `[tool.comfy]` 段。
## 发布前检查（防止本地私人信息外泄）

仓库自带一个提交前拦截，扫描**已跟踪 + 待提交**的文件：

```bash
python tools/check_sensitive.py            # 手动全量检查
python tools/install_hooks.py              # 装成 pre-commit，每次提交自动跑
```

拦截规则分两类：

- **通用硬规则**（写死在脚本里，可公开）：本地盘符路径、Unix 家目录、密钥前缀、私钥块、内网地址、超大文件、二进制/媒体文件
- **私人词表**：把本机项目名、角色名、真名等写进 `.private_words.txt`（已 gitignore，不会入库），脚本逐行匹配，命中即拒

模板见 `.private_words.example.txt`。误报就把规则改精确，不要直接 `--no-verify` 绕过。

## 许可

MIT


# H3_ClipLoaderGPU

ComfyUI 自定义节点：让 MiniMax H3 的文本编码器在**显卡上**完成编码，编码结束后再让 DiT 上卡采样，两者不抢显存。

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

把本目录放到 `ComfyUI/custom_nodes/H3_ClipDevice/`，重启 ComfyUI。

节点在菜单里叫 **H3 CLIP Loader (可上显卡)**，类名 `H3_ClipLoaderGPU`。

## 参数

| 参数 | 说明 |
|---|---|
| `clip_name` | 文本编码器文件；选 `auto` 会按体积从大到小挑第一个放得下的档位 |
| `type` | 与官方 CLIPLoader 一致，H3 用 `minimax` |
| `device` | `cuda:0` / `default` / `cpu` |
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
CLIPLoader(GPU) → TE 进显存编码 → 编码完卸载 → DiT 进显存采样
```

编码与采样不重叠，因此不会互相挤显存。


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


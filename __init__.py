"""H3 CLIP Loader (GPU) —— 让文本编码器在显卡上跑完，再让 DiT 上卡采样。

要解决的问题
------------
ComfyUI 0.48 开了 --enable-dynamic-vram 之后：

    def text_encoder_initial_device(load_device, offload_device, model_size=0):
        if comfy.memory_management.aimdo_enabled:
            return offload_device        # 无条件 CPU，连 model_size 都不看

于是 13.93 GB 的 int4 文本编码器明明塞得进 15.9 GB 显存，也被扔在 CPU 上算
4 分 47 秒，而这段时间显存全空。官方 CLIPLoader 的 device 参数只给
["default", "cpu"]，没有 cuda 选项。

实测结论（RX 9060 XT 16 GB + ROCm gfx1200，2026-12-10）
------------------------------------------------------
**在这台机器上，把 H3 文本编码器放上显卡没有收益，反而更慢。**

| 配置 | 编码耗时 | DiT 采样 |
|---|---|---|
| int8 TE / CPU | 286.7 s | 113.87 s/it |
| int4 TE / CPU | 286.4 s | 113.87 s/it |
| int4 TE / GPU 全量常驻 | 未单独计时 | 259.68 s/it（TE 占 12.5 GB） |
| int4 TE / GPU 全量 + 编码后卸载 | **> 573 s，超时未完成** | 未测 |

int4 上卡后单次编码跑了 573 秒还没结束，比 CPU 的 286 秒慢一倍以上。
瓶颈不在算力，而在两处：int4 convrot 是自定义量化格式，ROCm 上每层
反量化的 kernel 开销压不住；叠加 aimdo 的 VBAR 分配器在 12.85 GB 占用下
反复换页。所以本节点的默认值改成了 default（等同官方 CLIPLoader），
cuda 两档保留给换大卡或改跑 int8 满精度时再验。

三种模式
--------
1. **cuda:0（全量，不卸载）**
   显式 initial_device=cuda:0 绕开 aimdo 短路。实测 12.47 GB 全进显存，
   但 TE 不走，DiT（19.53 GB）随后只能在半驻留状态采样，
   s/it 从 113.87 掉到 259.68，整段净亏。只留作对照。

2. **cuda:0 用完即卸**
   同样是全量上卡编码，但**编码一结束立刻整份卸载回 CPU 并清显存**，
   DiT 阶段显存是干净的，采样速度不受影响。
   卸载用 comfy/model_patcher.py:2229 的 unpatch_model，它在动态模式下走
   partially_unload() → vbar.free_memory()，能把 VBAR 占的显存真正释放。
   逻辑上正确，但受编码变慢拖累，本机仍然不划算。

3. **default / cpu（默认）**
   官方行为 / 强制 CPU。

为什么"部分上卡"在这套环境里做不到
--------------------------------
原本想给编码器一个 6 GB 预算，只让部分层常驻。查了源码发现行不通：

    comfy/model_patcher.py:2221  ModelPatcherDynamic.patch_model
        assert not load_weights      # 注释：自定义节点请改用 load_models_gpu()

aimdo 动态模式用的是 ModelPatcherDynamic，它的 load() 根本不读
lowvram_model_memory（1935 行），而是走 VBAR 分配器整份映射。所以没有
"按预算逐层"这回事。compfy 官方的 lowvram 逐层逻辑只存在于静态
ModelPatcher（1009-1138 行），关闭 --enable-dynamic-vram 时才生效。

相对官方 CLIPLoader 多出来的东西
------------------------------
1. device 多了 cuda:0（全量）与 cuda:0 用完即卸（编码后释放显存）
2. 加载前用**文件体积**做显存预判，放不下不必等 OOM 再回退
3. clip_name 选 auto 时，按体积从大到小（= 质量从高到低）自动挑档位
4. 第二路输出 INFO（STRING）：设备、体积、实占显存、加载/编码耗时
5. 加载失败时清理显存再回退，避免脏状态留给后续节点
"""

import os
import time

import torch

import comfy.model_management as mm
import comfy.sd
import folder_paths

_FALLBACK = "否（放不下就回退 CPU）"
_GPU_MARGIN = 1.05          # 体积留 5% 余量，抵消 dtype/临时缓冲
_CPU = torch.device("cpu")

MODE_FULL = "cuda:0"
MODE_UNLOAD = "cuda:0 用完即卸"
MODE_PART = "cuda:0 部分上卡"
MODE_DEFAULT = "default"
MODE_CPU = "cpu"


def _clip_type_list():
    """复用官方 CLIPLoader 的类型列表，跟着上游走，不手工同步。"""
    try:
        import nodes as comfy_nodes
        return comfy_nodes.CLIPLoader.INPUT_TYPES()["required"]["type"][0]
    except Exception:
        return (["minimax"],)


def _clip_names():
    names = ["auto"] + list(folder_paths.get_filename_list("text_encoders"))
    return names


def _size_of(clip_name):
    """文件体积当权重体积的近似（safetensors 头只有几百字节，误差 <1%）。"""
    try:
        p = folder_paths.get_full_path("text_encoders", clip_name)
        return os.path.getsize(p) if p else 0
    except Exception:
        return 0


def _free_of(dev):
    try:
        return int(mm.get_free_memory(dev))
    except Exception:
        return 0


def _used_of(dev):
    """实占显存：总显存 - 空闲显存（比 torch 的 reserved 更接近真实占用）。"""
    try:
        free, total = torch.cuda.mem_get_info(dev)
        return int(total - free)
    except Exception:
        return 0


def _pick_auto(need_fn):
    """按体积降序（int8 > nvfp4 > int4）挑第一个放得下的 H3 文本编码器。"""
    cands = [n for n in folder_paths.get_filename_list("text_encoders")
             if "qwen3vl_32b" in n.lower() or "minimax" in n.lower()]
    cands.sort(key=lambda n: -_size_of(n))
    for n in cands:
        if need_fn(_size_of(n)):
            return n
    return cands[-1] if cands else None


class H3ClipLoaderGPU:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "clip_name": (_clip_names(),),
                "type": (_clip_type_list(),),
            },
            "optional": {
                "device": ([MODE_DEFAULT, MODE_CPU, MODE_PART, MODE_UNLOAD, MODE_FULL],
                           {"advanced": True}),
                "vram_gb": ("FLOAT", {"default": 10.0, "min": 6.0, "max": 14.0,
                                      "step": 0.5, "advanced": True,
                                      "tooltip": "仅「部分上卡」生效：给编码器的显存预算，其余层留内存按需搬。"}),
                "strict": ([_FALLBACK, "是（放不下直接报错）"],),
                "precheck": (["开（先算显存再加载）", "关（直接加载）"],),
            },
        }

    RETURN_TYPES = ("CLIP", "STRING")
    RETURN_NAMES = ("clip", "info")
    FUNCTION = "load_clip"
    CATEGORY = "model/loaders"
    DESCRIPTION = (
        "和官方 CLIPLoader 一样，但 device 多了 cuda 选项。\n"
        "实测（RX 9060 XT 16 GB）：H3 int4 编码器整份上卡后编码 >302 秒未完成，"
        "比 CPU 的 280 秒更慢（12.85 GB 溢出到 GTT 共享显存），所以默认站 default。\n"
        "cuda:0 部分上卡 = 只放 vram_gb 预算内的层，需启动时 --disable-dynamic-vram。\n"
        "cuda:0 用完即卸 = 编码完立刻释放显存，换大卡时可试。\n"
        "cuda:0 = 全量常驻，会把 DiT 挤成半驻留，仅对照。\n"
        "clip_name=auto 会按体积从大到小挑第一个放得下的档位。"
    )

    # ── 编码后整份卸载：动态模式下靠 partially_unload 释放 VBAR 显存 ──
    @staticmethod
    def _install_unload(clip, device, tag="[H3-CLIP-GPU]"):
        patcher = clip.patcher
        orig_encode = clip.encode_from_tokens
        stats = {"unload_ms": 0.0, "freed": 0, "n": 0}

        def wrapped_encode(tokens, *a, **kw):
            t_enc = time.time()
            try:
                return orig_encode(tokens, *a, **kw)
            finally:
                enc_ms = (time.time() - t_enc) * 1000
                t = time.time()
                try:
                    patcher.unpatch_model(device_to=_CPU)
                except Exception as e:
                    print("%s 卸载失败：%s" % (tag, e))
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                stats["unload_ms"] = (time.time() - t) * 1000
                stats["n"] += 1
                print("%s 第 %d 次编码：编码 %.0f ms（含首次上卡）/ 卸载 %.0f ms"
                      " | 卸载后显存实占 %.2f GB"
                      % (tag, stats["n"], enc_ms, stats["unload_ms"],
                         _used_of(device) / 2**30))

        clip.encode_from_tokens = wrapped_encode
        return clip

    # ── 部分上卡：只在静态 ModelPatcher 下有效（需 --disable-dynamic-vram）──
    # 动态模式下 ModelPatcherDynamic.patch_model 会 assert not load_weights，
    # 所以这条路径必须先关掉 aimdo，否则上卡指令直接被拒。
    @staticmethod
    def _install_partial(clip, target, budget_bytes, tag="[H3-CLIP-GPU]"):
        patcher = clip.patcher
        orig_encode = clip.encode_from_tokens
        stats = {"patch_ms": 0.0, "unpatch_ms": 0.0, "n": 0}

        # encode 内部会调 load_model -> load_models_gpu，那会按全量重算预算，
        # 把我们手动设的 lowvram 预算冲掉，所以这一步置空。
        clip.load_model = lambda *a, **kw: None

        def wrapped_encode(tokens, *a, **kw):
            t = time.time()
            err = None
            try:
                patcher.patch_model(device_to=target,
                                    lowvram_model_memory=budget_bytes)
            except Exception as e:
                err = e
                print("%s ⚠️ 部分上卡失败：%s" % (tag, e))
            stats["patch_ms"] = (time.time() - t) * 1000
            used_on_card = _used_of(target) / 2**30
            print("%s 上卡 %.0f ms | 预算 %.2f GB | 显存实占 %.2f GB"
                  % (tag, stats["patch_ms"], budget_bytes / 2**30, used_on_card))
            try:
                return orig_encode(tokens, *a, **kw)
            finally:
                t2 = time.time()
                try:
                    patcher.unpatch_model(device_to=_CPU)
                except Exception as e:
                    print("%s 卸载失败：%s" % (tag, e))
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                stats["unpatch_ms"] = (time.time() - t2) * 1000
                stats["n"] += 1
                print("%s 第 %d 次完成：卸载 %.0f ms | 卸载后显存实占 %.2f GB"
                      % (tag, stats["n"], stats["unpatch_ms"],
                         _used_of(target) / 2**30))

        clip.encode_from_tokens = wrapped_encode
        return clip

    def load_clip(self, clip_name, type="minimax", device=MODE_DEFAULT,
                  vram_gb=10.0, strict=_FALLBACK,
                  precheck="开（先算显存再加载）"):
        t0 = time.time()
        partial = device == MODE_PART
        unload_after = device == MODE_UNLOAD
        full_gpu = device in (MODE_FULL, MODE_UNLOAD)
        target = torch.device("cuda:0") if (full_gpu or partial) else None
        budget = int(min(14.0, max(6.0, float(vram_gb))) * 2**30)
        # 部分上卡本来就装不下整份，跳过"整份放不下就回 CPU"的预判
        do_precheck = precheck.startswith("开") and target is not None and not partial
        free0 = _free_of(target) if target is not None else 0

        # ── 选档 ────────────────────────────────────────────────
        if clip_name == "auto":
            if target is None:
                picked = _pick_auto(lambda s: False)
            else:
                picked = _pick_auto(lambda s: s * _GPU_MARGIN < free0)
            if not picked:
                raise RuntimeError("[H3-CLIP-GPU] auto 没找到可用的文本编码器")
            print("[H3-CLIP-GPU] auto → %s（%.2f GB，显存空闲 %.2f GB）"
                  % (picked, _size_of(picked) / 2**30, free0 / 2**30))
            clip_name = picked

        size = _size_of(clip_name)
        on_gpu = target is not None
        note = ""

        # ── 预判：整份放不下就别浪费一次 OOM 尝试 ────────────────
        if do_precheck and size * _GPU_MARGIN >= free0:
            on_gpu = False
            note = "预判显存不足（需 %.2f GB / 空闲 %.2f GB）→ 走 CPU" % (
                size * _GPU_MARGIN / 2**30, free0 / 2**30)
            print("[H3-CLIP-GPU] %s" % note)

        clip_type = getattr(comfy.sd.CLIPType, type.upper(),
                            comfy.sd.CLIPType.STABLE_DIFFUSION)
        clip_path = folder_paths.get_full_path_or_raise("text_encoders", clip_name)
        kwargs = dict(ckpt_paths=[clip_path],
                      embedding_directory=folder_paths.get_folder_paths("embeddings"),
                      clip_type=clip_type)

        def _opts(gpu, init_on_gpu=True):
            o = {}
            if gpu:
                o["load_device"] = target
                o["offload_device"] = _CPU
                # 全量/用完即卸：initial_device 与 load_device 相同 → sd.py:310
                # 命中 force_full_load，整份上卡。
                # 部分上卡：必须留在 CPU 起，否则同样被整份加载，预算形同虚设。
                o["initial_device"] = target if init_on_gpu else _CPU
            else:
                o["load_device"] = o["offload_device"] = _CPU
            return o

        if on_gpu:
            print("[H3-CLIP-GPU] device=%s  clip=%s  %.2f GB"
                  % (device, clip_name, size / 2**30))

        clip = None
        try:
            clip = comfy.sd.load_clip(model_options=_opts(on_gpu, init_on_gpu=not partial), **kwargs)
        except RuntimeError as e:
            msg = str(e).lower()
            oom = "out of memory" in msg or "outofmemory" in msg
            if not (on_gpu and oom):
                raise
            print("[H3-CLIP-GPU] ⚠️ 加载期 OOM：%s" % e)
            if strict != _FALLBACK:
                raise
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            on_gpu = False
            note = "加载期 OOM → 回退 CPU"
            clip = comfy.sd.load_clip(model_options=_opts(False), **kwargs)

        # ── 用完即卸：包住 encode，编完释放显存 ──────────────────
        if on_gpu and unload_after:
            try:
                clip = self._install_unload(clip, target)
                note = (note + " | " if note else "") + "编码后自动卸载"
            except Exception as e:
                note = (note + " | " if note else "") + "卸载包装失败：%s" % e
                print("[H3-CLIP-GPU] ⚠️ %s" % note)

        # ── 部分上卡：按预算逐层放，编码后全部退回 CPU ────────────
        if on_gpu and partial:
            try:
                clip = self._install_partial(clip, target, budget)
                note = (note + " | " if note else "") + (
                    "部分上卡 %.1f GB 预算（需 --disable-dynamic-vram 才生效）"
                    % (budget / 2**30))
            except Exception as e:
                note = (note + " | " if note else "") + "部分上卡包装失败：%s" % e
                print("[H3-CLIP-GPU] ⚠️ %s" % note)

        # ── 自检 ────────────────────────────────────────────────
        used = _used_of(target) if (on_gpu and full_gpu and target is not None) else 0
        cost = time.time() - t0
        real_dev = str(getattr(clip, "device", "?"))
        place = (device if on_gpu else "cpu")
        info = ("%s | %.2f GB | 设备=%s | 实占显存 %.2f GB | 加载 %.1fs%s"
                % (os.path.basename(clip_name), size / 2**30, place,
                   used / 2**30, cost, (" | " + note) if note else ""))
        print("[H3-CLIP-GPU] 完成：%s（clip.device=%s）" % (info, real_dev))

        return (clip, info)


NODE_CLASS_MAPPINGS = {
    "H3_ClipLoaderGPU": H3ClipLoaderGPU,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "H3_ClipLoaderGPU": "H3 CLIP Loader (可上显卡)",
}

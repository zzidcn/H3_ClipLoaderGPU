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

本节点怎么绕过去
----------------
不改 ComfyUI 任何一行源码。comfy.sd.load_clip 的 model_options 本来就支持
load_device / offload_device / initial_device 三个覆盖键（sd.py:258-265），
aimdo 那个判断只是 fallback。显式给 initial_device=cuda:0 就能落到显存。

时序上没有额外代价：编码跑完，模型链里原有的 _clean_cache()/unload 会把 TE
卸掉，DiT 采样时才进显存，两者不会同时驻留。

相对官方 CLIPLoader 多出来的东西
------------------------------
1. device 多了 cuda:0（核心）
2. 加载前用**文件体积**做显存预判，放不下不必等 OOM 再回退
3. auto_pick：clip_name 选 auto 时，按"体积从大到小"（= 质量从高到低）
   自动挑第一个放得下的档位，省得手工改文件名试
4. 第二路输出 INFO（STRING）：实际设备、体积、加载耗时、显存占用，
   可以接 Show Text 之类看，也可以被下游记录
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
_AUTO = "auto（按体积自动挑放得下的）"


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
                "device": (["cuda:0", "default", "cpu"], {"advanced": True}),
                "strict": ([_FALLBACK, "是（放不下直接报错）"],),
                "precheck": (["开（先算显存再加载）", "关（直接加载）"],),
            },
        }

    RETURN_TYPES = ("CLIP", "STRING")
    RETURN_NAMES = ("clip", "info")
    FUNCTION = "load_clip"
    CATEGORY = "model/loaders"
    DESCRIPTION = (
        "和官方 CLIPLoader 一样，但 device 多了 cuda:0。\n"
        "cuda:0 时显式指定 initial_device，绕开 aimdo 的强制 CPU。\n"
        "编码完成后照常卸载，不会和 DiT 抢显存。\n"
        "clip_name=auto 会按体积从大到小挑第一个放得下的档位。"
    )

    def load_clip(self, clip_name, type="minimax", device="cuda:0",
                  strict=_FALLBACK, precheck="开（先算显存再加载）"):
        t0 = time.time()
        target = torch.device(device) if device.startswith("cuda") else None
        do_precheck = precheck.startswith("开") and target is not None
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

        # ── 预判：放不下就别浪费一次 OOM 尝试 ────────────────────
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

        def _opts(gpu):
            o = {}
            if gpu:
                o["load_device"] = target
                o["offload_device"] = torch.device("cpu")
                o["initial_device"] = target      # 关键：绕开 aimdo 短路
            else:
                o["load_device"] = o["offload_device"] = torch.device("cpu")
            return o

        if on_gpu:
            print("[H3-CLIP-GPU] initial_device=%s  clip=%s  %.2f GB"
                  % (device, clip_name, size / 2**30))

        clip = None
        try:
            clip = comfy.sd.load_clip(model_options=_opts(on_gpu), **kwargs)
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

        # ── 自检 ────────────────────────────────────────────────
        free1 = _free_of(target) if (on_gpu and target is not None) else 0
        used = max(0, free0 - free1) if on_gpu else 0
        cost = time.time() - t0
        real_dev = str(getattr(clip, "device", "?"))
        info = ("%s | %.2f GB | 设备=%s | 实占显存 %.2f GB | 加载 %.1fs%s"
                % (os.path.basename(clip_name), size / 2**30,
                   device if on_gpu else "cpu", used / 2**30, cost,
                   (" | " + note) if note else ""))
        print("[H3-CLIP-GPU] 完成：%s（clip.device=%s）" % (info, real_dev))

        return (clip, info)


NODE_CLASS_MAPPINGS = {
    "H3_ClipLoaderGPU": H3ClipLoaderGPU,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "H3_ClipLoaderGPU": "H3 CLIP Loader (可上显卡)",
}

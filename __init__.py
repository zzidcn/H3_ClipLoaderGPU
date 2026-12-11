"""H3 文本编码加速器 —— 文本编码阶段所有加速手段的统一入口。

定位
----
不是"换个加载器"，而是**编码阶段加速的综合节点**：一个节点收口全部已验证 /
试验中的提速路径，按 `accel` 参数切换，互不干扰，默认走原生行为。

四条路线（`accel`）
------------------
1. `原生`（默认）
   等同官方 CLIPLoader：CPU 上跑 bf16 GEMM，int8 量化只省存储不省算力。
   H3 32B 实测约 280~287 s/段。

2. `GPU 全量` / `GPU 用完即卸` / `GPU 部分上卡`
   显式 initial_device=cuda:0 绕开 aimdo 的无条件 CPU 短路。
   本机实测全部不划算（12.85 GB 溢出 GTT，编码反而 >302~573 s），
   保留作对照，换大卡时可再验。

3. `llama.cpp 抓取输入`
   把本次真实的编码输入完整落盘：拼接后的 input embeddings（N×5120）、
   视觉区间 tags、三层 deepstack、视觉塔 merged、结构化 meta。
   存完立刻中止本次任务（不浪费采样时间），供离线用 llama.cpp 重算。

4. `llama.cpp 复用缓存`
   按输入指纹找 `cond.npy`，直接返回预计算 conditioning。
   H3 32B 实测 599 token 0.76 s（≈792 t/s），对比 CPU 的 96.5 s 快约 125 倍；
   整段 338.7 s vs 基线 681.4 s。

缓存布局（`cache_dir`）
---------------------
    <cache_dir>/<指纹>/
        meta.json        段号/seq/视觉区间/参考图数量
        embeds.npy       抓取：文本+视觉拼好的输入序列 (N,5120)
        tags.npy         抓取：视觉区间标记 (N)，0=视觉块
        vis_merged.npy   抓取：视觉塔输出 (M,5120)
        vis_deep{0,1,2}.npy  抓取：三层 deepstack (M,5120)
        cond.npy         注入：离线算好的 conditioning (N,5120)

指纹取 token_weight_pairs（prompt 字符串 + 参考图像素 + 权重）的 sha1 前 16 位，
同一段、同一素材、同一提示词永远命中同一目录。

已知边界
--------
deepstack 中间层注入：v1.6.0 起走**真注入** —— 按 `n_embd_inp = 5120 × (1 + n_deepstack_layers)`
喂入，三层 deepstack 填进 `5120×(k+1)` 槽位，由 llama.cpp 在第 0/1/2 层相加。
实测 1037 token 对照 32B 原生 deep 基线：全序列 0.9922 / 视觉段 0.9921（v1.5.x 输入侧近似是 0.8130），
ngl=0 与 ngl=30 数值一致，编码耗时 3.68 s → 2.51 s。原先的"输入侧近似系数 1.1"已删除；
指纹加了模式盐，v1.5.x 的老 cond.npy 自动失效。

视觉塔必须 fp32（原生 qwen3vl.py:67 就是 fp32 喂入）：bf16 下同一输入余弦掉到 0.9865，
代价只有单图 10.9 s → 15.0 s，没有理由用 bf16。

v1.6.1 提速：视觉塔 `patch_embed` 的 `Conv3d(kernel=stride=[2,16,16])` 在 ROCm 上单图 8.3 s，
而它在 flat patch 上等价于一次 1536→1152 矩阵乘（3 ms）。节点只替换**实例**的 forward，
5 图视觉塔 48.8 s → 11.3 s、首次重建 84.3 s → 34 s，vs 原生 32B 真值 0.984060 → 0.984079。

v1.6.2：① 原生回退路径的视觉塔也打同一个实例补丁（单图 patch_embed 10.3 s → 0.0000 s），
补丁**只在 GPU 上生效**（CPU 上 Conv3d 反而快 5 倍）；② 整块取 embeddings 替代 6935 次逐 token 取，
结果逐位一致、同步点 6935 → 1；③ 试过放大 `n_ubatch`，**实测总耗时没变**（活从 decode 挪到取输出），
已撤回，固定 1024——详见 README「踩坑 11」。

⚠️ GGUF 必须带 `qwen3vl.n_deepstack_layers`（=3）。缺键时 llama.cpp 静默按 0 处理、
`n_embd_inp` 掉回 5120，这时喂 20480 宽会被越界读、`rc=0` 不报错只出垃圾；
所以 `_build_cond` 先读这个键，缺键直接报错并回退原生编码。
"""

import hashlib
import json
import os
import pathlib
import pickle
import shutil
import time
import types

import numpy as np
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

ACCEL_NATIVE = "原生"
ACCEL_LLAMA_CAPTURE = "llama.cpp 抓取输入"
ACCEL_LLAMA_CACHE = "llama.cpp 复用缓存"

_DEFAULT_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_cache")

# 抓取期的进程级暂存（一次只跑一个任务，够用）
_CAP = {"dir": None, "fp": None, "vis": []}


# ── 通用小工具 ────────────────────────────────────────────────
def _clip_type_list():
    """复用官方 CLIPLoader 的类型列表，跟着上游走，不手工同步。"""
    try:
        import nodes as comfy_nodes
        return comfy_nodes.CLIPLoader.INPUT_TYPES()["required"]["type"][0]
    except Exception:
        return (["minimax"],)


def _clip_names():
    return ["auto"] + list(folder_paths.get_filename_list("text_encoders"))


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


def _cache_root(path):
    p = (path or "").strip() or _DEFAULT_CACHE
    os.makedirs(p, exist_ok=True)
    return p


def _to_np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu().numpy()
    return np.asarray(x)


def _iter_pairs(obj, depth=0):
    """把各种嵌套的 token_weight_pairs 摊平成 (item, weight)。

    comfy 不同版本 / 不同编码器返回的层级不一致（可能是 [(t,w)]、
    [[(t,w)]] 或 (t, w, extra)），这里按"第一个位置是 str 或 dict"判定成对。
    """
    if depth > 5:
        return
    if isinstance(obj, (tuple, list)):
        # (token_or_dict, weight) 二元组：首元素可以是 str / dict / int(token id)
        if len(obj) == 2 and isinstance(obj[0], (str, dict, int)) and isinstance(obj[1], (int, float)):
            yield obj[0], float(obj[1])
        elif len(obj) > 2 and isinstance(obj[0], (str, dict, int)):
            yield obj[0], obj[1]
            for x in obj[2:]:
                yield from _iter_pairs(x, depth + 1)
        else:
            for x in obj:
                yield from _iter_pairs(x, depth + 1)


# ── GGUF 元数据：deepstack 层数 ────────────────────────────────
_GGUF_SCALAR_SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_GGUF_DS_CACHE = {}


def _gguf_n_deepstack(path):
    """读 GGUF 的 `qwen3vl.n_deepstack_layers`（u32），缺键返回 0。

    为什么必须自己读：llama.cpp 用 `get_key(..., required=false)`，缺键不报错、
    静默取 0 → `n_embd_inp = n_embd × (1 + n_deepstack_layers)` 掉回 5120。
    这时若按 20480 宽喂入会被按 5120 步长越界读，`rc=0` 不报错、只出垃圾。
    所以喂之前必须确认这个键在、值对。
    """
    try:
        st = os.stat(path)
        ck = (path, st.st_size, int(st.st_mtime))
    except OSError:
        ck = None
    if ck and ck in _GGUF_DS_CACHE:
        return _GGUF_DS_CACHE[ck]

    import struct
    want = b"qwen3vl.n_deepstack_layers"
    n = 0
    with open(path, "rb") as f:
        head = f.read(24)
        if len(head) < 24 or head[:4] != b"GGUF":
            raise RuntimeError("不是 GGUF 文件：%s" % path)
        n_kv = struct.unpack_from("<Q", head, 16)[0]
        buf, pos = b"", 0

        def need(k):
            nonlocal buf, pos
            while len(buf) - pos < k:
                more = f.read(max(8 << 20, k))
                if not more:
                    raise RuntimeError("GGUF 头部读穿（没找到 %s）" % want.decode())
                buf = buf[pos:] + more
                pos = 0

        for _ in range(n_kv):
            need(8)
            klen = struct.unpack_from("<Q", buf, pos)[0]
            pos += 8
            need(klen)
            key = buf[pos:pos + klen]
            pos += klen
            need(4)
            vt = struct.unpack_from("<I", buf, pos)[0]
            pos += 4
            if vt == 8:                                   # string
                need(8)
                slen = struct.unpack_from("<Q", buf, pos)[0]
                pos += 8
                need(slen)
                pos += slen
            elif vt == 9:                                 # array
                need(12)
                et = struct.unpack_from("<I", buf, pos)[0]
                cnt = struct.unpack_from("<Q", buf, pos + 4)[0]
                pos += 12
                if et == 8:                               # 字符串数组：逐个跳
                    for _ in range(cnt):
                        need(8)
                        slen = struct.unpack_from("<Q", buf, pos)[0]
                        pos += 8
                        need(slen)
                        pos += slen
                else:
                    sz = _GGUF_SCALAR_SZ.get(et)
                    if sz is None:
                        raise RuntimeError("GGUF 未知数组元素类型 %d" % et)
                    need(sz * cnt)
                    pos += sz * cnt
            else:
                sz = _GGUF_SCALAR_SZ.get(vt)
                if sz is None:
                    raise RuntimeError("GGUF 未知值类型 %d" % vt)
                if key == want:
                    if vt != 4:
                        raise RuntimeError("%s 不是 u32（type=%d）" % (want.decode(), vt))
                    need(sz)
                    n = struct.unpack_from("<I", buf, pos)[0]
                    break
                need(sz)
                pos += sz
    if ck:
        _GGUF_DS_CACHE[ck] = n
    return n


# 缓存模式盐：deepstack 注入方式变了，旧 cond.npy（5120 宽 + 输入侧近似）必须失效。
# 不加盐的话指纹不变，会静默命中旧质量——和 _iter_pairs 漏判是同一类坑。
_FP_MODE = "ds-inject-20480"


def _fingerprint(pairs):
    """对 token_weight_pairs 取内容指纹：缓存模式盐 + prompt 文本 + 参考图像素 + 权重。"""
    h = hashlib.sha1()
    h.update(b"M" + _FP_MODE.encode("utf-8"))
    for item, w in _iter_pairs(pairs):
        if isinstance(item, str):
            h.update(b"T")
            h.update(item.encode("utf-8", "ignore"))
        elif isinstance(item, dict):
            h.update(b"I")
            h.update(str(item.get("type", "")).encode())
            a = np.ascontiguousarray(_to_np(item.get("data")).astype(np.float32, copy=False))
            h.update(str(a.shape).encode())
            h.update(a.tobytes())
        else:
            h.update(b"?")
            h.update(repr(item).encode("utf-8", "ignore"))
        try:
            h.update(repr(round(float(w), 6)).encode())
        except Exception:
            pass
    return h.hexdigest()[:16]


# ── llama.cpp 两档：类级 hook，装一次即幂等 ────────────────────
# 为什么必须类级：把 forward 挂到 nn.Module 实例上时，ComfyUI 后续的
# ModelPatcher / dynamic-vram 包装会让 self.transformer(...) 走不到实例属性，
# 表现为 encode hook 进了、forward hook 不进（抓取只落 pairs.pkl 没有 embeds）。
_CFG = {"mode": ACCEL_NATIVE, "root": None, "cond_file": None,
        "te_path": None, "gguf": None, "ngl": 30,
        # 缓存保留策略：keep=份数上限（0=不限），max_gb=容量上限（0=不限），
        # cap_keep=抓取目录份数上限（0=不限），keep_debug=是否留 embeds/pos/pairs/vis
        "keep": 20, "max_gb": 0.0, "cap_keep": 3, "keep_debug": False}
_PATCHED = {"hooks": False}


# ────────────────────────────────────────────────────────────
# 缓存保留策略（v1.6.4 起，v1.6.5 扩展）
# 一份缓存 = tokens × 40 KB（cond.npy 与 embeds.npy 各 20 KB/token，
# 都是 N×5120×4 字节）。实测 5545 token = 216.7 MB，一集 6 段 ≈ 1.3 GB。
# 以前只写不删，重启也不清 —— 现在分三件事自动管：
#   ① 指纹目录按「份数 / 容量」裁（cache_keep / cache_max_gb）
#   ② 调试件剥掉（embeds / pos / pairs.pkl / vis_* / *_backup.npy）→ 单份体积减半
#   ③ cap_* 抓取目录按「份数」裁（capture_keep，一份实测 867 MB）
# ────────────────────────────────────────────────────────────
# 这些文件对「命中出片」没用，只在离线分析（复算余弦 / 看视觉 tag）时才需要。
_DEBUG_FILES = ("pairs.pkl", "vis_cache.npz", "vis_merged.npy",
                "vis_deep0.npy", "vis_deep1.npy", "vis_deep2.npy",
                "embeds.npy", "pos.npy")
_DEBUG_GLOBS = ("*_backup.npy", "cond_v15x*.npy", "*.tmp", "*.tmp.npy",
                "cond_tmp.npy")


def _dir_mb(p):
    try:
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 2 ** 20
    except Exception:
        return 0.0


def _strip_debug(d):
    """剥掉调试件，只留 cond.npy / tags.npy / meta.json。返回释放的 MB。

    注意：删目录里的文件会把**目录 mtime 刷成现在**，LRU 排序会因此把最旧的目录
    误判成最新（实测踩到）。所以剥完要把原 mtime 写回去。
    """
    freed = 0.0
    try:
        st = d.stat()
    except Exception:
        st = None
    try:
        for name in _DEBUG_FILES:
            f = d / name
            if f.is_file():
                freed += f.stat().st_size / 2 ** 20
                f.unlink()
        for pat in _DEBUG_GLOBS:
            for f in d.glob(pat):
                if f.is_file():
                    freed += f.stat().st_size / 2 ** 20
                    f.unlink()
    except Exception:
        pass
    if st is not None and freed > 0:
        try:
            os.utime(d, (st.st_atime, st.st_mtime))
        except Exception:
            pass
    return freed


def _prune_cache(root, keep=20, max_gb=0.0, protect=None, tag="[H3-ENC]",
                 cap_keep=3, keep_debug=False):
    """按份数/容量裁剪缓存目录；protect=刚写入的那一份，永不删。"""
    if not root or not os.path.isdir(root):
        return
    keep = int(keep or 0)
    cap_keep = int(cap_keep or 0)
    max_bytes = float(max_gb or 0) * 2 ** 30
    if keep <= 0 and max_bytes <= 0 and cap_keep <= 0 and keep_debug:
        return                      # 全都关 = 不清理（旧行为）
    protect = os.path.abspath(protect) if protect else None
    try:
        all_dirs = [d for d in pathlib.Path(root).iterdir() if d.is_dir()]
    except Exception as e:
        print("%s 缓存清理跳过：%s" % (tag, e), flush=True)
        return
    caps = [d for d in all_dirs if d.name.startswith("cap_")]
    fps = [d for d in all_dirs
           if (d / "cond.npy").exists() and not d.name.startswith("cap_")]
    # 有 cond 但没 meta = 重建中断的半成品，或 v1.5.x 老模式盐的残留：永远不会命中，
    # 留着只会占位、还会把真缓存挤出 keep 配额 → 直接删。
    stale = [d for d in fps if not (d / "meta.json").exists()]
    cands = [d for d in fps if (d / "meta.json").exists()]
    freed = 0.0
    for d in stale:
        mb = _dir_mb(d)
        try:
            shutil.rmtree(d)
            freed += mb
        except Exception as e:
            print("%s 残留目录删除失败 %s：%s" % (tag, d.name, e), flush=True)
    if stale:
        print("%s 清掉 %d 份不可用残留（缺 meta.json/老版本）：%.0f MB"
              % (tag, len(stale), freed), flush=True)

    # ③ 抓取目录：只按份数留最新的
    if cap_keep > 0 and len(caps) > cap_keep:
        caps.sort(key=lambda d: d.stat().st_mtime, reverse=True)
        for d in caps[cap_keep:]:
            mb = _dir_mb(d)
            try:
                shutil.rmtree(d)
                freed += mb
            except Exception as e:
                print("%s 抓取目录删除失败 %s：%s" % (tag, d.name, e), flush=True)

    cands.sort(key=lambda d: d.stat().st_mtime, reverse=True)   # 新 → 旧
    doomed = []
    if keep > 0:
        doomed += cands[keep:]
    if max_bytes > 0:
        total = sum(_dir_mb(d) for d in cands) * 2 ** 20
        for d in reversed(cands):                                # 从最旧开始砍
            if total <= max_bytes:
                break
            if d in doomed or (protect and os.path.abspath(str(d)) == protect):
                continue
            doomed.append(d)
            total -= _dir_mb(d) * 2 ** 20
    for d in doomed:
        if protect and os.path.abspath(str(d)) == protect:
            continue
        mb = _dir_mb(d)
        try:
            shutil.rmtree(d)
            freed += mb
        except Exception as e:
            print("%s 缓存删除失败 %s：%s" % (tag, d.name, e), flush=True)

    # ② 留在盘上的指纹目录：剥调试件（受保护的那份也剥，只留运行必需）
    if not keep_debug:
        for d in cands:
            if d.exists():
                freed += _strip_debug(d)

    left = [d for d in cands if d.exists()]
    total_mb = sum(_dir_mb(d) for d in left)
    if freed > 0.5:
        print("%s 缓存清理：释放 %.0f MB，现存 %d 份 / %.2f GB、抓取 %d 份（keep=%d, max=%.1fGB, cap_keep=%d）"
              % (tag, freed, len(left), total_mb / 1024,
                 len([d for d in caps if d.exists() and d.name.startswith("cap_")]),
                 keep, max_gb, cap_keep), flush=True)
    return len(doomed)


def _cache_report(root, tag="[H3-ENC]"):
    """启动时报一次缓存家底，便于及时发现「一直涨」。"""
    if not root or not os.path.isdir(root):
        return
    try:
        fps, caps, other = [], [], 0.0
        for d in pathlib.Path(root).iterdir():
            if not d.is_dir():
                continue
            mb = _dir_mb(d)
            if d.name.startswith("cap_"):
                caps.append(mb)
            elif (d / "cond.npy").exists():
                fps.append(mb)
            else:
                other += mb
        print("%s 缓存家底：%d 份指纹 / %.2f GB，%d 份 cap / %.2f GB，其它 %.0f MB（%s）"
              % (tag, len(fps), sum(fps) / 1024, len(caps), sum(caps) / 1024,
                 other, root), flush=True)
    except Exception:
        pass


def _save_capture(embeds, embeds_info, grid_src, tag, d):
    """把一次真实编码输入落盘：embeds / tags / 视觉特征 / meta。"""
    import comfy.text_encoders.minimax as mm_text
    seq = embeds.shape[1]
    tags = mm_text.token_tags_from_embeds_info(seq, embeds_info)
    vis_ranges = []
    for e in embeds_info:
        if e.get("type") == "image":
            vis_ranges.append([int(e["index"]), int(e["size"])])
    np.save(os.path.join(d, "embeds.npy"), _to_np(embeds).astype(np.float32))
    np.save(os.path.join(d, "tags.npy"), tags.numpy().astype(np.int64))
    vis = _CAP["vis"]
    if vis:
        np.save(os.path.join(d, "vis_merged.npy"),
                np.concatenate([v["merged"] for v in vis], axis=0))
        layers = min(len(v["deep"]) for v in vis)
        for i in range(layers):
            np.save(os.path.join(d, "vis_deep%d.npy" % i),
                    np.concatenate([v["deep"][i] for v in vis], axis=0))
    meta = {
        "fp": _CAP["fp"],
        "seq": int(seq),
        "vision_ranges": vis_ranges,
        "n_images": len(vis_ranges),
        "vision_feat_rows": int(sum(v["merged"].shape[0] for v in vis)),
        "grid": [v["grid"] for v in vis],
        "t": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("%s 抓取完成：seq=%d 视觉区间=%s 视觉特征=%d 行 → %s"
          % (tag, seq, vis_ranges, meta["vision_feat_rows"], d), flush=True)


def _seq_of(pairs):
    """把 token_weight_pairs 摊到「一段序列」这层：[[(item,w),...]] → [(item,w),...]"""
    x = pairs
    while True:
        if (isinstance(x, (list, tuple)) and len(x) == 1
                and isinstance(x[0], (list, tuple)) and len(x[0]) > 0
                and isinstance(x[0][0], (tuple, list))):
            x = x[0]
        else:
            return x


def _fast_patch_embed(pe):
    """把视觉塔 patch_embed 的 Conv3d 换成等价矩阵乘（GPU 上实测快 2700 倍）。

    `Qwen35VisionPatchEmbed` 用 `Conv3d(3→1152, kernel=stride=[2,16,16])` 逐 patch 卷积，
    输入已经是 flat patch，所以数学上就是一次 1536 → 1152 的线性。ROCm 上这个 Conv3d
    单图要 8.3 s（27 层 Transformer 加起来才 1.3 s、merger 0.01 s），换成 addmm 只要 3 ms；
    输出 maxabs 差 1.1e-5，5 图视觉塔 48.8 s → 6.7 s。

    **只在 GPU 上替换**：CPU 上 Conv3d 反而更快（实测 0.07 s/图 vs 矩阵乘 0.35 s/图），
    所以每次调用按输入/权重设备判断，落在 CPU 就走原实现。

    只改实例，不动类全局——其它用同一类的工作流不受影响。形状对不上返回 None。
    """
    w = pe.proj.weight
    shape = (pe.in_channels, pe.temporal_patch_size, pe.patch_size, pe.patch_size)
    if tuple(w.shape[1:]) != shape:
        return None
    k = pe.in_channels * pe.temporal_patch_size * pe.patch_size * pe.patch_size
    b = pe.proj.bias
    conv_fwd = type(pe).forward
    cache = {}

    def fwd(x):
        if x.device.type != "cuda" or w.device.type != "cuda":
            return conv_fwd(pe, x)
        key = x.dtype
        W = cache.get(key)
        if W is None:
            W = w.reshape(w.shape[0], k).to(x.dtype).t().contiguous()
            cache[key] = W
        x = x.reshape(x.shape[0], k)
        if b is None:
            return x @ W
        return torch.addmm(b.to(x.dtype), x, W)
    return fwd


def _patch_native_visual(clip, tag=""):
    """给**原生回退路径**的视觉塔实例打同样的 patch_embed 补丁。

    节点的原生回退（显存不足 / GGUF 缺键 / 不带加速）走 `comfy.sd.load_clip`，
    视觉塔挂在 `clip.cond_stage_model.visual` 上。生产里 25 GB TE 只能部分上卡，
    视觉塔是在 GPU 上跑的（整塔在 CPU 上单图要 132 s，5 图 660 s，而生产原生只要 96.5 s），
    所以那 41 s 的 Conv3d 病态在回退路径同样存在。

    实例级：只改这一个 CLIP 对象，别的工流不受影响。拿不到就静默跳过。
    """
    try:
        vm = getattr(getattr(clip, "cond_stage_model", None), "visual", None)
        pe = getattr(vm, "patch_embed", None)
        if pe is None:
            return False
        f = _fast_patch_embed(pe)
        if f is None:
            return False
        pe.forward = f
        print("%s 原生视觉塔 patch_embed：Conv3d → 矩阵乘（实例级，仅 GPU 生效）" % tag, flush=True)
        return True
    except Exception as e:
        print("%s 原生视觉塔补丁跳过：%s" % (tag, e), flush=True)
        return False


def _pick_ubatch(total, n_batch, ngl, tag=""):
    """[已撤回] 曾按空闲显存自适应放大 n_ubatch，实测**不通过验收**，固定 1024。

    背景：整段一次喂（ubatch=8192）decode 从 13.9 s 降到 7.7 s 看着是白赚，
    但 GPU 的活只是从 decode 窗口挪到了取输出窗口（取输出 1.1 s → 8.9 s），
    合计 16.6 s 反而比 1024 的 15.0 s 慢；整条链路总耗时 36.0 s ≈ 36.7 s 没变，
    还多吃了 4.5 GB 显存、余弦从 0.984079 掉到 0.983954。
    「decode 变快」是假象——**必须看整条链路的总时间**，不能看单段。
    """
    return 1024


def _build_cond(pairs, out_dir, tag, te_path, gguf_path, ngl=30):
    """就地重建 conditioning：视觉塔(GPU) + 文本查表 + M-RoPE + llama.cpp。
    返回 (cond[1,N,5120] float32, tags[N] int64, N)。

    deepstack 走**真注入**：按 `n_embd_inp = 5120 × (1 + n_deepstack_layers)` 宽喂入，
    三层 deepstack 填进 `5120×(k+1)` 槽位，由 llama.cpp 在第 0/1/2 层相加。
    GGUF 缺 `qwen3vl.n_deepstack_layers` 时直接报错（宁可回退原生，也不越界读出垃圾）。
    """
    import gc
    import ctypes as C
    import comfy.ops
    import comfy.text_encoders.minimax as mm_text
    from comfy.text_encoders.qwen3vl import Qwen3VLVisionModel
    from comfy.text_encoders.qwen_vl import process_qwen2vl_images, qwen2vl_mrope_position_ids
    from safetensors import safe_open

    n_ds = _gguf_n_deepstack(gguf_path)
    if n_ds <= 0:
        raise RuntimeError(
            "GGUF 缺 qwen3vl.n_deepstack_layers（llama.cpp 会静默按 0 处理，"
            "n_embd_inp 掉回 5120；此时喂 20480 宽会被越界读成垃圾且 rc=0）。"
            "请先给 GGUF 补上该键（=3），或改用原生编码。")
    wide = 5120 * (1 + n_ds)
    print("%s deepstack 真注入：n_deepstack_layers=%d → n_embd_inp=%d"
          % (tag, n_ds, wide), flush=True)

    t0 = time.time()
    seq = _seq_of(pairs)
    n_img = sum(1 for it in seq if isinstance(it[0], dict))
    n_tok = len(seq) - n_img
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 视觉塔默认 fp16（v1.6.3 起）：5 图视觉塔 12.4 s → 4.9 s，整条链路 34.6 s → 26.5 s。
    # 质量代价 vs 原生 32B 真值 cos 0.984297 → 0.983683（-0.0006），只相当于 Q4 GGUF
    # 本身 0.0157 误差预算的 4%；逐图差异与 fp32 复测波动同量级。
    # 只用 fp16 不用 bf16：bf16 尾数只有 8 bit，实测同一输入 cos 0.9925 → 0.9865
    # （1014 个视觉 token 里 185 个 cos<0.999、最差 0.66）；fp16 尾数 11 bit，
    # 视觉塔特征对 fp32 的 cos 为 0.999900。
    # 要旧基线就用环境变量 H3_VIS_DTYPE=fp32 退回（原生 comfy/text_encoders/qwen3vl.py:67 是 fp32 喂入）。
    td = torch.float16
    if os.environ.get("H3_VIS_DTYPE", "").lower() in ("fp32", "float32", "single"):
        td = torch.float32
    print("%s 就地重建：文本 %d / 图 %d（视觉塔 %s）"
          % (tag, n_tok, n_img, "fp16" if td == torch.float16 else "fp32"), flush=True)

    vis, grids = [], []
    if n_img:
        with safe_open(te_path, framework="pt") as f:
            sd = {k[7:]: f.get_tensor(k) for k in f.keys() if k.startswith("visual.")}
        cfg = dict(hidden_size=1152, intermediate_size=4304, depth=27,
                   deepstack_visual_indexes=[8, 16, 24], num_heads=16, patch_size=16,
                   temporal_patch_size=2, in_channels=3, spatial_merge_size=2,
                   num_position_embeddings=2304, out_hidden_size=5120)
        vm = Qwen3VLVisionModel(cfg, device=dev, dtype=td, ops=comfy.ops.disable_weight_init)
        vm.load_state_dict(sd, strict=False)
        # 混精权重必须统一到 td：int8_convrot 的视觉塔是 matmul=bf16 / norm=fp32，
        # 而 disable_weight_init 下权重是普通张量，`nn.Module.to()` 不会动它们。
        # 于是 fp16 档报 "expected Float but found Half"（norm），
        # fp32 档报 "mat1 and mat2 must have the same dtype, Float and BFloat16"（matmul）。
        _cast = 0
        for _p in list(vm.parameters()) + list(vm.buffers()):
            if _p.is_floating_point() and _p.dtype != td:
                _p.data = _p.data.to(td)
                _cast += 1
        if _cast:
            print("%s   视觉塔权重统一到 %s（%d 个张量）"
                  % (tag, str(td).replace("torch.", ""), _cast), flush=True)
        vm = vm.to(device=dev, dtype=td).eval()
        _fast = _fast_patch_embed(vm.patch_embed)
        if _fast is not None:
            vm.patch_embed.forward = _fast
            print("%s patch_embed：Conv3d → 等价矩阵乘（ROCm 上 Conv3d 慢 2700 倍）" % tag, flush=True)
        with torch.no_grad():
            for it in seq:
                if not isinstance(it[0], dict):
                    continue
                flat, grid = process_qwen2vl_images(it[0]["data"], patch_size=16,
                                                   image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5])
                out = vm(flat.to(dev, dtype=td), grid.to(dev))
                vis.append((_to_np(out[0]).astype(np.float32),
                            [_to_np(d).astype(np.float32) for d in out[1]]))
                grids.append(grid.cpu())
        del vm, sd
        gc.collect(); torch.cuda.empty_cache()
        print("%s   视觉塔 %d 图 %.1fs" % (tag, n_img, time.time() - t0), flush=True)

    blocks, deeps, embeds_info, pos = [], [], [], 0
    for it in seq:
        if isinstance(it[0], dict):
            m, dl = vis[len(blocks)]
            if len(dl) != n_ds:
                raise RuntimeError("视觉塔给出 %d 层 deepstack，GGUF 声明 %d 层，对不上"
                                   % (len(dl), n_ds))
            blocks.append(m)          # 不再做输入侧近似
            deeps.append(dl)
            n = m.shape[0]
            embeds_info.append({"type": "image", "index": pos, "size": n,
                                "extra": {"grid": grids[len(blocks) - 1],
                                          "deepstack": [torch.from_numpy(d) for d in dl]}})
            pos += n
        else:
            pos += 1
    total = pos

    with safe_open(te_path, framework="pt") as f:
        emb_w = f.get_tensor("model.embed_tokens.weight").float()
    ids = [int(it[0]) for it in seq if not isinstance(it[0], dict)]
    txt = emb_w[torch.tensor(ids, dtype=torch.long)].numpy() if ids else np.zeros((0, 5120), np.float32)
    del emb_w
    gc.collect()

    X = np.zeros((total, wide), dtype=np.float32)
    ti = vi = cur = 0
    for it in seq:
        if isinstance(it[0], dict):
            b = blocks[vi]; n = b.shape[0]
            X[cur:cur + n, :5120] = b
            for k in range(n_ds):          # deepstack 槽：5120×(k+1)，llama.cpp 按层取用
                X[cur:cur + n, 5120 * (k + 1):5120 * (k + 2)] = deeps[vi][k]
            cur += n; vi += 1
        else:
            X[cur, :5120] = txt[ti]; cur += 1; ti += 1

    POS = np.zeros((4, total), dtype=np.int32)
    if n_img:
        p3 = qwen2vl_mrope_position_ids(embeds_info, total, torch.device("cpu"))
        POS[0] = p3[0].numpy().astype(np.int32)
        POS[1] = p3[1].numpy().astype(np.int32)
        POS[2] = p3[2].numpy().astype(np.int32)
    else:
        idx = np.arange(total, dtype=np.int32)
        POS[0] = POS[1] = POS[2] = idx

    try:
        import llama_cpp as L
    except Exception:
        tdir = os.path.join(os.path.dirname(torch.__file__), "lib")
        lcp = os.path.join(sys.prefix, "Lib", "site-packages", "llama_cpp", "lib")
        for p in (tdir, lcp):
            if os.path.isdir(p):
                os.add_dll_directory(p)
        os.environ["PATH"] = tdir + os.pathsep + lcp + os.pathsep + os.environ.get("PATH", "")
        import llama_cpp as L

    print("%s   组装 X/POS 完成，累计 %.2fs" % (tag, time.time() - t0), flush=True)
    n_batch = max(2048, 1 << max(0, (total - 1).bit_length()))
    n_ctx = max(4096, ((total // 1024) + 2) * 1024)
    n_ub = _pick_ubatch(total, n_batch, ngl, tag)
    _t = time.time()
    llm = L.Llama(model_path=gguf_path, n_gpu_layers=ngl, n_ctx=n_ctx,
                  n_batch=n_batch, n_ubatch=n_ub, embeddings=True,
                  pooling_type=L.LLAMA_POOLING_TYPE_NONE, logits_all=False, verbose=False)
    print("%s   llama 加载 %.2fs" % (tag, time.time() - _t), flush=True)
    ctx = C.c_void_p(llm._ctx.ctx)
    L.llama_set_embeddings(ctx, True)
    llm._ctx.memory_clear(True)
    _t = time.time()
    Xc = np.ascontiguousarray(X, dtype=np.float32)
    b = L.llama_batch_init(4 * total, wide, 1)
    C.memmove(b.embd, Xc.ctypes.data, total * wide * 4)
    for i in range(total):
        b.n_seq_id[i] = 1
        b.seq_id[i][0] = 0
        b.logits[i] = 1
    for s in range(4):
        for i in range(total):
            b.pos[s * total + i] = int(POS[s, i])
    b.n_tokens = total
    print("%s   batch 准备 %.2fs（%d 次 ctypes 赋值）" % (tag, time.time() - _t, total * 3 + 4 * total), flush=True)
    t1 = time.time()
    rc = L.llama_decode(ctx, b)
    dt = time.time() - t1
    if rc != 0:
        del llm
        gc.collect(); torch.cuda.empty_cache()
        raise RuntimeError("llama_decode rc=%d" % rc)
    # 整块取 embeddings：逐 token 调 llama_get_embeddings_ith 是 6935 次 host-device 往返，
    # 每次一次 GPU 同步，ubatch 越大越慢（实测 1024 → 1.14 s、8192 → 8.32 s），
    # 正好把大 ubatch 省下的 decode 时间吃光。整块取 0.01 s，结果逐位一致（maxabs 0）。
    try:
        H = np.ctypeslib.as_array(L.llama_get_embeddings(ctx), shape=(total, 5120)).copy()
    except Exception:
        H = np.stack([np.ctypeslib.as_array(L.llama_get_embeddings_ith(ctx, i), shape=(5120,)).copy()
                      for i in range(total)])
    H *= 4.34
    print("%s   取输出 %.2fs" % (tag, time.time() - t1 - dt), flush=True)
    _t = time.time()
    del llm
    gc.collect(); torch.cuda.empty_cache()
    print("%s   释放 llama %.2fs" % (tag, time.time() - _t), flush=True)
    cond = H[None].astype(np.float32)
    print("%s   llama.cpp %d token %.2fs（%.0f t/s）" % (tag, total, dt, total / max(dt, 1e-6)), flush=True)

    os.makedirs(out_dir, exist_ok=True)
    # cond.npy 先写临时名再原子替换：中途崩掉不会留下「有 cond 没 meta」的半份。
    # 临时名必须以 .npy 结尾 —— np.save("x.tmp") 会自动补成 "x.tmp.npy"，
    # 写成 cond.npy.tmp 会导致 os.replace 找不到源文件、整段回退原生编码。
    tmp = os.path.join(out_dir, "cond_tmp.npy")
    np.save(tmp, cond)
    os.replace(tmp, os.path.join(out_dir, "cond.npy"))
    # embeds.npy 保持文档里的 N×5120 口径（纯输入 embeddings，不含 deepstack 槽）
    np.save(os.path.join(out_dir, "embeds.npy"), X[:, :5120])
    np.save(os.path.join(out_dir, "pos.npy"), POS)
    if n_img:
        tags = np.asarray(mm_text.token_tags_from_embeds_info(total, embeds_info)).astype(np.int64).ravel()
    else:
        tags = np.ones(total, dtype=np.int64)
    np.save(os.path.join(out_dir, "tags.npy"), tags)
    # meta.json 最后写，充当「这份缓存完整」的哨兵（命中要求它在）
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"seq": int(total), "text_tokens": int(n_tok), "images": int(n_img),
                   "vision_ranges": [[int(e["index"]), int(e["size"])] for e in embeds_info],
                   "ds_layers": int(n_ds), "n_embd_inp": int(wide),
                   "ngl": ngl, "gguf": os.path.basename(gguf_path),
                   "rms_median": float(np.median(np.sqrt((H ** 2).mean(axis=1)))),
                   "t": time.strftime("%Y-%m-%d %H:%M:%S")}, f, ensure_ascii=False, indent=2)
    print("%s   完成 %.1fs → %s" % (tag, time.time() - t0, out_dir), flush=True)
    return cond, tags, total


def _ensure_class_hooks(tag="[H3-ENC]"):
    if _PATCHED["hooks"]:
        return

    import comfy.sd1_clip as sd1
    import comfy.text_encoders.minimax as mm_text
    import comfy.text_encoders.qwen3vl as q3

    orig_encode = mm_text.MiniMaxH3ClipModel.encode_token_weights
    orig_fwd = mm_text.MiniMaxQwen3VL.forward
    orig_vis = q3.Qwen3VLVisionModel.forward
    orig_proc = sd1.SDClipModel.process_tokens

    # ① 视觉塔：抓 merged + 三层 deepstack
    def vis_forward(self, x, grid_thw, premerge=None, _orig=orig_vis):
        out = _orig(self, x, grid_thw, premerge)
        if _CAP["dir"] and isinstance(out, tuple) and len(out) > 1:
            try:
                _CAP["vis"].append({
                    "merged": _to_np(out[0]),
                    "deep": [_to_np(d) for d in out[1]],
                    "grid": [int(v) for v in np.asarray(_to_np(grid_thw)).ravel()],
                })
            except Exception as e:
                print("%s 视觉塔特征暂存失败：%s" % (tag, e))
        return out

    # ② process_tokens 出口：这里是"输入刚拼好、transformer 还没跑"的位置，
    #    抓完就能中止，完全不必跑 50 层（那 280 秒就是它）。
    def proc(self, tokens, device, _orig=orig_proc):
        out = _orig(self, tokens, device)
        if not _CAP["dir"] or not isinstance(self, mm_text.MiniMaxH3ClipModel):
            return out
        d = _CAP["dir"]
        try:
            embeds, attention_mask, num_tokens, embeds_info = out
            if embeds is not None:
                _save_capture(embeds, embeds_info, None, tag, d)
        finally:
            _CAP.update(dir=None, fp=None, vis=[])
        raise RuntimeError(
            "%s 抓取模式：真实输入已保存到 %s，主动中止本次任务（不烧采样时间）"
            % (tag, d))

    # ③ transformer 入口：兜底（process_tokens 万一被重写）
    def fwd(self, input_ids, attention_mask=None, embeds=None, num_tokens=None,
            intermediate_output=None, final_layer_norm_intermediate=True,
            dtype=None, embeds_info=[], _orig=orig_fwd, **kwargs):
        if not _CAP["dir"]:
            return _orig(self, input_ids, attention_mask=attention_mask, embeds=embeds,
                         num_tokens=num_tokens, intermediate_output=intermediate_output,
                         final_layer_norm_intermediate=final_layer_norm_intermediate,
                         dtype=dtype, embeds_info=embeds_info, **kwargs)
        d = _CAP["dir"]
        try:
            if embeds is not None:
                _save_capture(embeds, embeds_info, None, tag, d)
        finally:
            _CAP.update(dir=None, fp=None, vis=[])
        raise RuntimeError(
            "%s 抓取模式：真实输入已保存到 %s，主动中止本次任务（不烧采样时间）"
            % (tag, d))

    # ③ encode 入口：指纹 → 命中就用 / 缺失就地算 / 都不行才回退原生
    def encode(self, pairs, _orig=orig_encode):
        mode = _CFG["mode"]
        root = _CFG["root"]
        if mode not in (ACCEL_LLAMA_CAPTURE, ACCEL_LLAMA_CACHE) or not root:
            return _orig(self, pairs)

        try:
            fp = _fingerprint(pairs)
        except Exception as e:
            fp = "nofp"
            print("%s 指纹计算失败（用 nofp 占位）：%s" % (tag, e))

        # 抓取档：只落 pairs 立刻中止，不再往下烧 50 层前向
        if mode == ACCEL_LLAMA_CAPTURE:
            d = os.path.join(root, "cap_" + time.strftime("%Y%m%d_%H%M%S"))
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "pairs.pkl"), "wb") as f:
                pickle.dump(pairs, f)
            # 抓取档每跑一次就是一份（实测 867 MB），顺手按份数裁掉最旧的
            _prune_cache(root, _CFG.get("keep", 20), _CFG.get("max_gb", 0.0),
                         protect=d, tag=tag,
                         cap_keep=_CFG.get("cap_keep", 3),
                         keep_debug=True)      # 抓取件本身就是调试件，别剥
            raise RuntimeError(
                "%s 抓取模式：真实输入已保存到 %s，主动中止（未跑前向，未烧采样）" % (tag, d))

        forced = (_CFG.get("cond_file") or "").strip()
        d = os.path.dirname(forced) if forced else os.path.join(root, fp)
        npy = forced if forced else os.path.join(d, "cond.npy")

        # 命中要求 meta.json 在位（它是重建时最后写的哨兵）：中途崩掉只会留下半个
        # cond.npy，旧逻辑把它当真命中、tags 退化成全 1 → 视觉 tag 全丢，质量悄悄掉。
        complete = bool(forced) or os.path.exists(os.path.join(d, "meta.json"))
        if os.path.exists(npy) and complete:
            t0 = time.time()
            x = torch.from_numpy(np.load(npy)).float()
            tpath = os.path.join(d, "tags.npy")
            if os.path.exists(tpath):
                tags = torch.from_numpy(np.load(tpath)).long()
            else:
                tags = torch.ones(x.shape[1], dtype=torch.long)
            print("%s 命中缓存 %s：%s 用时 %.0f ms（视觉 tag %d 个）"
                  % (tag, fp, tuple(x.shape), (time.time() - t0) * 1000, int((tags == 0).sum())),
                  flush=True)
            # 命中也要顺手裁一次：份数上限可能已被别的任务撑爆，而这条路径不写新缓存
            _prune_cache(root, _CFG.get("keep", 20), _CFG.get("max_gb", 0.0),
                         protect=d, tag=tag,
                         cap_keep=_CFG.get("cap_keep", 3),
                         keep_debug=_CFG.get("keep_debug", False))
            return (x, None, {"minimax_token_tags": tags})
        if os.path.exists(npy) and not complete:
            print("%s ⚠️ 缓存 %s 缺 meta.json（上次重建中断的半成品），按未命中重算"
                  % (tag, fp), flush=True)

        # 缓存缺失：先看有没有算的条件
        te = _CFG.get("te_path")
        gguf = _CFG.get("gguf")
        if not te or not gguf or not os.path.exists(str(gguf)):
            print("%s ⚠️ 缓存缺失且缺 TE/GGUF 路径，回退原生编码" % tag)
            return _orig(self, pairs)
        free0 = 0.0
        try:
            free0 = torch.cuda.mem_get_info()[0] / 1024 ** 3
            # 先自己把显存要回来再判断：上一段采样用了 DynamicVRAM 流式加载，
            # 模型卸载之后 torch 的 reserved 池不会还给驱动（实测 16GB 卡上白占 5~6GB），
            # llama.cpp 看到的就是「只剩 7.5GB」。这里 unload + empty_cache 把池子吐回去。
            try:
                mm.unload_all_models()
            except Exception:
                pass
            try:
                mm.soft_empty_cache()
            except Exception:
                torch.cuda.empty_cache()
            free = torch.cuda.mem_get_info()[0]
        except Exception:
            free = 0
        need = 10 * 1024 ** 3
        if free <= 0:
            free = int(free0 * 1024 ** 3)
        if free < need:
            # 还是不够：按可用显存降 ngl（30 层里最划算，少几层也不至于退回 CPU 十几分钟）
            base_ngl = int(_CFG.get("ngl", 30))
            by_free = int(base_ngl * (free / need) * 0.9)
            ngl = max(12, min(base_ngl, by_free))
            if free < 6 * 1024 ** 3:
                print("%s ⚠️ 显存只剩 %.1f GB（回收前 %.1f GB，需 ≥10 GB），回退原生编码"
                      % (tag, free / 1024 ** 3, free0), flush=True)
                return _orig(self, pairs)
            print("%s ℹ️ 显存只剩 %.1f GB（回收前 %.1f GB），降档跑 llama.cpp：ngl %d → %d"
                  % (tag, free / 1024 ** 3, free0, base_ngl, ngl), flush=True)
        else:
            ngl = int(_CFG.get("ngl", 30))
            if free0 and free0 < free / 1024 ** 3:
                print("%s ℹ️ 回收显存 %.1f → %.1f GB" % (tag, free0, free / 1024 ** 3),
                      flush=True)

        print("%s 缓存缺失，就地重建（指纹 %s）→ %s" % (tag, fp, d), flush=True)
        try:
            cond, tags_np, total = _build_cond(
                pairs, d, tag, te, gguf,
                ngl=ngl)
        except Exception as e:
            print("%s ⚠️ 就地重建失败，回退原生编码：%s" % (tag, e))
            import traceback
            traceback.print_exc()
            return _orig(self, pairs)
        # 新写完一份，按份数/容量裁一次（刚写的那份受保护）
        _prune_cache(root, _CFG.get("keep", 20), _CFG.get("max_gb", 0.0),
                     protect=d, tag=tag,
                     cap_keep=_CFG.get("cap_keep", 3),
                     keep_debug=_CFG.get("keep_debug", False))
        return (torch.from_numpy(cond), None,
                {"minimax_token_tags": torch.from_numpy(tags_np)})

    mm_text.MiniMaxH3ClipModel.encode_token_weights = encode
    mm_text.MiniMaxQwen3VL.forward = fwd
    q3.Qwen3VLVisionModel.forward = vis_forward
    sd1.SDClipModel.process_tokens = proc
    _PATCHED["hooks"] = True
    print("%s 已安装类级 hook（encode / forward / vision）" % tag, flush=True)


def _install_llama(clip, mode, cache_root, tag="[H3-ENC]"):
    """登记本次运行的加速路线，并确保类级 hook 已装。"""
    _CFG["mode"] = mode
    _CFG["root"] = cache_root
    _ensure_class_hooks(tag)
    return clip


class H3ClipAccel:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "clip_name": (_clip_names(),),
                "type": (_clip_type_list(),),
            },
            "optional": {
                "accel": ([ACCEL_NATIVE, ACCEL_LLAMA_CACHE, ACCEL_LLAMA_CAPTURE]
                          + [MODE_DEFAULT, MODE_CPU, MODE_PART, MODE_UNLOAD, MODE_FULL],
                          {"default": ACCEL_NATIVE,
                           "tooltip": "编码阶段加速路线。原生=官方行为；"
                                      "llama.cpp 抓取=落盘真实输入后中止；"
                                      "llama.cpp 复用=按输入指纹取预计算 conditioning；"
                                      "cuda:0 三档为实测不划算的对照档。"}),
                "cache_dir": ("STRING", {"default": _DEFAULT_CACHE, "advanced": True,
                                         "tooltip": "llama.cpp 两档的缓存根目录。"}),
                "cond_file": ("STRING", {"default": "", "advanced": True,
                                         "tooltip": "直指一个 cond.npy；留空则按输入指纹在 cache_dir 里找。"}),
                "gguf_name": ("STRING", {"default": "", "advanced": True,
                                         "tooltip": "就地重建用的 GGUF；留空=TE 同目录的 Q4_K_M，也可写绝对路径。"}),
                "ngl": ("INT", {"default": 30, "min": 0, "max": 99, "step": 1, "advanced": True,
                                "tooltip": "llama.cpp 上卡层数。50 层里 30 层最划算（实测 346~506 t/s）。"}),
                "vram_gb": ("FLOAT", {"default": 10.0, "min": 6.0, "max": 14.0,
                                      "step": 0.5, "advanced": True,
                                      "tooltip": "仅「部分上卡」生效：给编码器的显存预算，其余层留内存按需搬。"}),
                "strict": ([_FALLBACK, "是（放不下直接报错）"],),
                "precheck": (["开（先算显存再加载）", "关（直接加载）"],),
                "cache_keep": ("INT", {"default": 20, "min": 0, "max": 100000, "step": 1,
                                       "advanced": True,
                                       "tooltip": "缓存保留份数上限，超出时按最旧优先删除；"
                                                  "0 = 不限份数。一份约 tokens×40KB（5545 token≈217MB）。"}),
                "cache_max_gb": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 20000.0, "step": 0.5,
                                           "advanced": True,
                                           "tooltip": "缓存总容量上限（GB），超出时从最旧开始删；"
                                                      "0 = 不限容量。与份数上限任一先触发即清理。"}),
                "capture_keep": ("INT", {"default": 3, "min": 0, "max": 1000, "step": 1,
                                         "advanced": True,
                                         "tooltip": "「抓取输入」档产出的 cap_* 目录保留份数，"
                                                    "按最新优先；一份可达 0.9 GB。0 = 不限。"}),
                "keep_debug": (["否（只留 cond+tags）", "是（保留 embeds/pos/pairs/vis）"],
                               {"default": "否（只留 cond+tags）",
                                "tooltip": "裁剪时是否保留调试件。关掉后单份缓存体积减半"
                                           "（只影响离线分析，不影响出片）。"}),
            },
        }

    RETURN_TYPES = ("CLIP", "STRING")
    RETURN_NAMES = ("clip", "info")
    FUNCTION = "load_clip"
    CATEGORY = "model/loaders"
    DESCRIPTION = (
        "编码阶段加速统一入口。accel=原生 走官方 CPU 路径；"
        "llama.cpp 抓取输入 把真实 embeds/tags/deepstack 落盘后中止；"
        "llama.cpp 复用缓存 按输入指纹直接返回预计算 conditioning"
        "（实测 599 token 0.76 s，整段 338.7 s vs 基线 681.4 s）。"
        "cuda:0 三档为实测不划算的对照档，换大卡可再验。"
        "clip_name=auto 按体积从大到小挑第一个放得下的档位。"
    )

    # ── 编码后整份卸载：动态模式下靠 partially_unload 释放 VBAR 显存 ──
    @staticmethod
    def _install_unload(clip, device, tag="[H3-ENC]"):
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
    @staticmethod
    def _install_partial(clip, target, budget_bytes, tag="[H3-ENC]"):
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

    def load_clip(self, clip_name, type="minimax", accel=ACCEL_NATIVE,
                  cache_dir=_DEFAULT_CACHE, cond_file="", gguf_name="",
                  ngl=30, vram_gb=10.0, strict=_FALLBACK,
                  precheck="开（先算显存再加载）", cache_keep=20, cache_max_gb=0.0,
                  capture_keep=3, keep_debug="否（只留 cond+tags）"):
        t0 = time.time()

        # llama.cpp 两档：编码器本身仍按 CPU 起，只有视觉塔和 hook 上卡
        llama = accel in (ACCEL_LLAMA_CAPTURE, ACCEL_LLAMA_CACHE)
        device = MODE_CPU if llama else accel
        # 钩子即使不在 llama 档也要装，否则上一次的路线会残留到本次
        _CFG["mode"] = accel
        _CFG["root"] = _cache_root(cache_dir) if llama else None
        _CFG["cond_file"] = (cond_file or "").strip() or None
        _CFG["ngl"] = int(ngl)
        _CFG["keep"] = int(cache_keep or 0)
        _CFG["max_gb"] = float(cache_max_gb or 0)
        _CFG["cap_keep"] = int(capture_keep or 0)
        _CFG["keep_debug"] = str(keep_debug).startswith("是")
        _CFG["te_path"] = None
        _CFG["gguf"] = None
        _ensure_class_hooks()
        if llama:
            _cache_report(_CFG["root"])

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
                raise RuntimeError("[H3-ENC] auto 没找到可用的文本编码器")
            print("[H3-ENC] auto → %s（%.2f GB，显存空闲 %.2f GB）"
                  % (picked, _size_of(picked) / 2**30, free0 / 2**30))
            clip_name = picked

        # llama.cpp 就地重建要用到：TE 全路径 + 同目录的 GGUF
        if llama:
            try:
                te_full = folder_paths.get_full_path("text_encoders", clip_name)
            except Exception:
                te_full = None
            if te_full:
                _CFG["te_path"] = te_full
                gname = (gguf_name or "").strip() or "qwen3vl-32B-MiniMax-H3-Q4_K_M-llamacpp.gguf"
                # GGUF 常和 TE 分目录放（TE 在 text_encoders\MiniMax-H3\、GGUF 在 text_encoders\）。
                # 只在 TE 同目录找会静默找不到 → 缓存未命中就回退原生，而 llama 档 TE 留在 CPU，
                # 原生 32B 在 CPU 上要跑十几分钟，等于卡死。候选目录：TE 目录 / 其上级 / 各 text_encoders 根。
                cands = [gname] if os.path.isabs(gname) else []
                te_dir = os.path.dirname(te_full)
                for base in [te_dir, os.path.dirname(te_dir)] + list(
                        folder_paths.get_folder_paths("text_encoders") or []):
                    if not os.path.isabs(gname):
                        cands.append(os.path.join(base, gname))
                gpath = next((p for p in cands if os.path.exists(p)), None)
                _CFG["gguf"] = gpath
                print("[H3-ENC] 就地重建素材：TE=%s | GGUF=%s（%s）"
                      % (os.path.basename(te_full),
                         os.path.basename(gpath) if gpath else gname,
                         "可用" if gpath else "缺失，缓存未命中时回退原生"))
            else:
                print("[H3-ENC] ⚠️ 拿不到 TE 全路径，缓存未命中时会回退原生")

        size = _size_of(clip_name)
        on_gpu = target is not None
        note = ""
        if llama:
            note = "llama.cpp 路线（%s）" % accel

        # ── 预判：整份放不下就别浪费一次 OOM 尝试 ────────────────
        if do_precheck and size * _GPU_MARGIN >= free0:
            on_gpu = False
            note = "预判显存不足（需 %.2f GB / 空闲 %.2f GB）→ 走 CPU" % (
                size * _GPU_MARGIN / 2**30, free0 / 2**30)
            print("[H3-ENC] %s" % note)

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
            print("[H3-ENC] device=%s  clip=%s  %.2f GB"
                  % (device, clip_name, size / 2**30))

        clip = None
        try:
            clip = comfy.sd.load_clip(model_options=_opts(on_gpu, init_on_gpu=not partial), **kwargs)
        except RuntimeError as e:
            msg = str(e).lower()
            oom = "out of memory" in msg or "outofmemory" in msg
            if not (on_gpu and oom):
                raise
            print("[H3-ENC] ⚠️ 加载期 OOM：%s" % e)
            if strict != _FALLBACK:
                raise
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            on_gpu = False
            note = "加载期 OOM → 回退 CPU"
            clip = comfy.sd.load_clip(model_options=_opts(False), **kwargs)

        # ── 原生回退路径的视觉塔也提速（实例级，仅 GPU 生效）──────────
        _patch_native_visual(clip, "[H3-ENC]")

        # ── 用完即卸：包住 encode，编完释放显存 ──────────────────
        if on_gpu and unload_after:
            try:
                clip = self._install_unload(clip, target)
                note = (note + " | " if note else "") + "编码后自动卸载"
            except Exception as e:
                note = (note + " | " if note else "") + "卸载包装失败：%s" % e
                print("[H3-ENC] ⚠️ %s" % note)

        # ── 部分上卡：按预算逐层放，编码后全部退回 CPU ────────────
        if on_gpu and partial:
            try:
                clip = self._install_partial(clip, target, budget)
                note = (note + " | " if note else "") + (
                    "部分上卡 %.1f GB 预算（需 --disable-dynamic-vram 才生效）"
                    % (budget / 2**30))
            except Exception as e:
                note = (note + " | " if note else "") + "部分上卡包装失败：%s" % e
                print("[H3-ENC] ⚠️ %s" % note)

        # ── llama.cpp 抓取 / 复用 ────────────────────────────────
        if llama:
            root = _cache_root(cache_dir)
            try:
                clip = _install_llama(clip, accel, root)
                note = (note + " | " if note else "") + "缓存根=%s" % root
            except Exception as e:
                note = (note + " | " if note else "") + "llama.cpp 接管失败：%s" % e
                print("[H3-ENC] ⚠️ %s" % note)

        # ── 自检 ────────────────────────────────────────────────
        used = _used_of(target) if (on_gpu and full_gpu and target is not None) else 0
        cost = time.time() - t0
        real_dev = str(getattr(clip, "device", "?"))
        place = (device if on_gpu else "cpu")
        info = ("%s | %.2f GB | 设备=%s | 实占显存 %.2f GB | 加载 %.1fs%s"
                % (os.path.basename(clip_name), size / 2**30, place,
                   used / 2**30, cost, (" | " + note) if note else ""))
        print("[H3-ENC] 完成：%s（clip.device=%s）" % (info, real_dev))

        return (clip, info)


NODE_CLASS_MAPPINGS = {
    "H3_ClipLoaderGPU": H3ClipAccel,
    "H3_ClipAccel": H3ClipAccel,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "H3_ClipLoaderGPU": "H3 文本编码加速器（兼容旧名）",
    "H3_ClipAccel": "H3 文本编码加速器",
}

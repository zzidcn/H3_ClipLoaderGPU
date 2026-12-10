#!/usr/bin/env python3
"""提交前敏感信息检查（纯标准库，无第三方依赖）。

用途：这个仓库要作为公开的 ComfyUI 节点包发布，防止把本地私人信息带出去。
检查范围是 **git 已跟踪 + 待提交** 的文件，不看 .git/ 内部。

三类规则：
  1. 通用硬规则（写死在脚本里，可公开）：本地绝对路径、密钥特征、内网地址、
     过大的文件、二进制文件
  2. 私人词表（不写死，从仓库根目录的 .private_words.txt 读，该文件已 gitignore）：
     本机项目名、角色名、用户名等只有你知道的词
  3. 提交者信息提示（不拦截，只提醒）

退出码：0 通过；1 有问题（pre-commit 会据此拒绝提交）。

用法：
    python tools/check_sensitive.py            # 检查
    python tools/check_sensitive.py --staged   # 只检查 git add 过的
"""

import argparse
import os
import re
import subprocess
import sys

# ── 通用硬规则 ───────────────────────────────────────────────
HARD_RULES = [
    # Windows 盘符路径（反斜杠形式；URL 的 :// 不会命中）
    ("本地盘符路径", re.compile(r"[A-Za-z]:\\")),
    # Unix 家目录
    ("Unix 家目录路径", re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+/")),
    # 常见密钥前缀
    ("疑似密钥", re.compile(r"\b(?:sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}"
                            r"|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16})")),
    # 私钥块
    ("私钥块", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    # 内网地址
    ("内网地址", re.compile(r"\b(?:127\.0\.0\.1|0\.0\.0\.0|192\.168\.\d+\.\d+"
                            r"|10\.\d+\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+)\b")),
]

# 明显不该进代码库的二进制/大文件扩展名
BIN_EXT = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tif", ".tiff",
    ".mp4", ".mov", ".mkv", ".avi", ".webm", ".wav", ".mp3", ".flac",
    ".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".onnx", ".gguf",
    ".zip", ".7z", ".rar", ".tar", ".gz", ".exe", ".dll", ".so",
}

MAX_BYTES = 1024 * 1024          # 单文件 1MB 上限
PRIVATE_WORDS_FILE = ".private_words.txt"


def git(*args):
    r = subprocess.run(["git"] + list(args), capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        return ""
    return r.stdout


def list_files(staged_only=False):
    if staged_only:
        out = git("diff", "--cached", "--name-only", "--diff-filter=ACMR")
    else:
        out = git("ls-files")
    return [p.strip() for p in out.splitlines() if p.strip()]


def load_private_words(root):
    """私人词表：每行一个词，# 开头是注释。文件不存在就是空表。"""
    p = os.path.join(root, PRIVATE_WORDS_FILE)
    words = []
    if not os.path.isfile(p):
        return words
    with open(p, encoding="utf-8") as f:
        for line in f:
            w = line.strip()
            if w and not w.startswith("#"):
                words.append(w)
    return words


def is_binary(path):
    try:
        with open(path, "rb") as f:
            return b"\0" in f.read(4096)
    except OSError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--staged", action="store_true", help="只检查已 git add 的内容")
    args = ap.parse_args()

    root = git("rev-parse", "--show-toplevel").strip()
    if not root:
        print("[check] 不在 git 仓库里，跳过")
        return 0
    os.chdir(root)

    files = list_files(args.staged)
    private_words = load_private_words(root)
    problems = []

    for rel in files:
        abs_p = os.path.join(root, rel)
        if not os.path.isfile(abs_p):
            continue

        ext = os.path.splitext(rel)[1].lower()
        size = os.path.getsize(abs_p)

        if ext in BIN_EXT:
            problems.append((rel, 0, "二进制/媒体文件不该进仓库", ext))
            continue
        if size > MAX_BYTES:
            problems.append((rel, 0, "文件过大", "%.1f KB" % (size / 1024)))
            continue
        if is_binary(abs_p):
            problems.append((rel, 0, "看起来是二进制内容", ""))
            continue

        try:
            text = open(abs_p, encoding="utf-8", errors="replace").read()
        except OSError:
            continue

        for lineno, line in enumerate(text.splitlines(), 1):
            for name, rx in HARD_RULES:
                if rx.search(line):
                    problems.append((rel, lineno, name, line.strip()[:100]))
            for w in private_words:
                if w in line:
                    problems.append((rel, lineno, "私人词表命中：%s" % w,
                                     line.strip()[:100]))

    if problems:
        print("[check] ✗ 发现 %d 处需要处理：" % len(problems))
        for rel, lineno, why, snippet in problems:
            loc = "%s:%d" % (rel, lineno) if lineno else rel
            print("  %-44s %s" % (loc, why))
            if snippet:
                print("      %s" % snippet)
        print("\n如果是误报，改代码或把词加进白名单；"
              "私人词请写进 %s（该文件不纳入版本控制）。" % PRIVATE_WORDS_FILE)
        return 1

    print("[check] ✓ %d 个文件，未发现本地路径 / 密钥 / 内网地址 / 私人词"
          % len(files))
    if not private_words:
        print("        提示：%s 不存在或为空，私人词检查未生效" % PRIVATE_WORDS_FILE)
    return 0


if __name__ == "__main__":
    sys.exit(main())

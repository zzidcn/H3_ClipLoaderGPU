#!/usr/bin/env python3
"""安装 pre-commit 钩子：每次 git commit 前自动跑敏感信息检查。

    python tools/install_hooks.py

卸载：删掉 .git/hooks/pre-commit 即可。
"""

import os
import stat
import subprocess
import sys

HOOK = """#!/bin/sh
# 由 tools/install_hooks.py 安装：提交前跑本地敏感信息检查，不通过就拒绝提交。
# 注意：Windows 上 python.exe 可能是 Microsoft Store 的占位别名，command -v 能找到
# 但一执行就失败，所以必须先用 import sys 探一次真实可用性，否则会误拦所有提交。
root=$(git rev-parse --show-toplevel) || exit 0
cd "$root" || exit 0
for py in python3 python py; do
    if command -v "$py" >/dev/null 2>&1; then
        if "$py" -c "import sys" >/dev/null 2>&1; then
            "$py" tools/check_sensitive.py --staged || exit 1
            exit 0
        fi
    fi
done
echo "[hook] 没找到可用的 python，跳过敏感信息检查" >&2
echo "[hook] 建议手动跑：python tools/check_sensitive.py --staged" >&2
exit 0
"""


def main():
    r = subprocess.run(["git", "rev-parse", "--show-toplevel"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print("[install] 当前目录不在 git 仓库里")
        return 1

    root = r.stdout.strip()
    hooks = os.path.join(root, ".git", "hooks")
    os.makedirs(hooks, exist_ok=True)
    path = os.path.join(hooks, "pre-commit")

    if os.path.exists(path):
        backup = path + ".bak"
        os.replace(path, backup)
        print("[install] 已有钩子已备份到 %s" % os.path.basename(backup))

    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(HOOK)

    # 加可执行位（Windows 上无意义，但 git 会记住）
    mode = os.stat(path).st_mode
    os.chmod(path, mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    print("[install] ✓ 已安装 pre-commit 钩子：%s" % path)
    print("          下次 git commit 会自动检查；要临时跳过用 git commit --no-verify")
    return 0


if __name__ == "__main__":
    sys.exit(main())

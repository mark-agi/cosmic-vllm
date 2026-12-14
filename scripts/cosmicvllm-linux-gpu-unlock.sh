#!/bin/bash
# Offline maintenance only. Never install, fetch code, or unload a running module.
set -euo pipefail
export PATH=/usr/sbin:/usr/bin:/sbin:/bin
case "${1:-status}" in
  status)
    if [[ -d /sys/module/gpu_unlock ]]; then
      echo "GPU Unlock 已加载。"
    else
      echo "GPU Unlock 未加载。"
    fi
    ;;
  rollback)
    if [[ $EUID != 0 || ! -x /usr/sbin/update-grub || ! -f /boot/grub/grub.cfg ]]; then
      echo "仅支持管理员在使用 GRUB 的 Linux 主机上本地回滚。" >&2
      exit 1
    fi
    /usr/bin/python3 -I -S - <<'PY'
import fcntl
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

def disable(text):
    # Only edit the simple quoted assignment written by the old installer.
    lines = re.findall(r'(?m)^\s*GRUB_CMDLINE_LINUX_DEFAULT\s*=.*$', text)
    match = re.search(r'(?m)^GRUB_CMDLINE_LINUX_DEFAULT="([a-zA-Z0-9_.,+ =:/@-]*)"[ \t]*$', text)
    if len(lines) != 1 or not match or "module_blacklist=" in text:
        raise ValueError("启动参数不符合自动回滚条件，请由系统管理员检查。")
    args = match.group(1).split()
    if args.count("gpu_unlock.targets=all") != 1:
        raise ValueError("未检测到可安全回滚的原始启动参数。")
    new_args = re.sub(r"(?<!\S)gpu_unlock\.targets=all(?!\S)", "module_blacklist=gpu_unlock", match.group(1))
    return text[:match.start(1)] + new_args + text[match.end(1):]

def rollback(grub, generated):
    if not grub.is_file() or grub.is_symlink() or grub.stat().st_uid or grub.stat().st_mode & 0o022:
        raise ValueError("请先核对 GRUB 文件及其权限。")
    with grub.open("r", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        before = handle.read()
        updated = disable(before)
        if not os.path.samestat(os.fstat(handle.fileno()), grub.stat()):
            raise ValueError("启动配置已变化，请重新检查。")
        backup = Path(tempfile.mkdtemp(prefix="cosmic-grub-", dir=grub.parent))
        shutil.copy2(grub, backup / "original")
        print("GRUB 备份", backup / "original", flush=True)
        def apply(conf):
            temp = backup / "staged"
            shutil.copy2(backup / "original", temp)
            temp.write_text(conf, encoding="utf-8")
            os.replace(temp, grub)
            subprocess.run(["/usr/sbin/update-grub"], check=True)
        try:
            apply(updated)
            entries = generated.read_text(encoding="utf-8", errors="replace")
            if not re.search(r"(?m)^\s*linux(?:efi)?\s+.*\bmodule_blacklist=gpu_unlock(?:\s|$)", entries):
                raise ValueError("生成的启动配置未包含禁用参数。")
        except BaseException:
            print("回滚未成功，正在恢复原始启动配置。", flush=True)
            apply(before)
            raise

if __name__ == "__main__":
    rollback(Path("/etc/default/grub"), Path("/boot/grub/grub.cfg"))
PY
    echo "已更新启动配置。重启后请复核 GPU Unlock 加载状态，原组件文件保留。"
    ;;
  *)
    echo "GPU Unlock 暂不提供新安装。仅支持 status 和 rollback。" >&2
    exit 2
    ;;
esac

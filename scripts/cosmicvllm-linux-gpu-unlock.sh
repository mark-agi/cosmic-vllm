#!/bin/bash
# Offline maintenance & verified local DKMS staging only. Never fetch code or unload a running module.
set -euo pipefail
export PATH=/usr/sbin:/usr/bin:/sbin:/bin
case "${1:-status}" in
  status)
    if [[ -d /sys/module/gpu_unlock ]]; then
      echo "GPU Unlock 已加载。"
    elif command -v dkms >/dev/null 2>&1 && dkms status 2>/dev/null | grep -qiE "gpu[-_]unlock"; then
      echo "GPU Unlock DKMS 已安装（等待重启生效）。"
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
  install-dkms)
    SRC_DIR="${2:-}"
    if [[ $EUID != 0 || -z "$SRC_DIR" || ! -f "$SRC_DIR/dkms.conf" || ! -x /usr/sbin/dkms || ! -x /usr/sbin/update-grub || ! -f /boot/grub/grub.cfg ]]; then
      echo "安装 GPU Unlock DKMS 需要管理员权限、已校验本地源码目录、dkms 与 GRUB。" >&2
      exit 2
    fi
    /usr/bin/python3 -I -S - "$SRC_DIR" <<'PY'
import fcntl
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

def enable_grub_arg(text):
    lines = re.findall(r'(?m)^\s*GRUB_CMDLINE_LINUX_DEFAULT\s*=.*$', text)
    match = re.search(r'(?m)^GRUB_CMDLINE_LINUX_DEFAULT="([a-zA-Z0-9_.,+ =:/@-]*)"[ \t]*$', text)
    if len(lines) != 1 or not match:
        raise ValueError("GRUB_CMDLINE_LINUX_DEFAULT 格式不符合自动配置条件，请管理员检查。")
    args = [a for a in match.group(1).split() if a != "module_blacklist=gpu_unlock"]
    if "gpu_unlock.targets=all" not in args:
        args.append("gpu_unlock.targets=all")
    new_args = " ".join(args)
    return text[:match.start(1)] + new_args + text[match.end(1):]

def install_dkms_and_grub(src_dir: Path, grub: Path, generated: Path):
    if not (src_dir / "dkms.conf").is_file():
        raise ValueError("缺少 dkms.conf。")
    if not grub.is_file() or grub.is_symlink() or grub.stat().st_uid or grub.stat().st_mode & 0o022:
        raise ValueError("请先核对 GRUB 文件及其权限。")
    pkg_ver = "2.0.0"
    ver_match = re.search(r'PACKAGE_VERSION="([^"]+)"', (src_dir / "dkms.conf").read_text(encoding="utf-8", errors="ignore"))
    if ver_match and re.fullmatch(r"[0-9A-Za-z._-]+", ver_match.group(1)):
        pkg_ver = ver_match.group(1)
    dest_dir = Path(f"/usr/src/gpu-unlock-{pkg_ver}")
    shutil.copytree(src_dir, dest_dir, dirs_exist_ok=True, symlinks=False)
    status = subprocess.run(["/usr/sbin/dkms", "status", "-m", "gpu-unlock", "-v", pkg_ver],
                            capture_output=True, text=True, check=False).stdout
    if "gpu-unlock" not in status:
        subprocess.run(["/usr/sbin/dkms", "add", "-m", "gpu-unlock", "-v", pkg_ver], check=True)
    subprocess.run(["/usr/sbin/dkms", "build", "-m", "gpu-unlock", "-v", pkg_ver], check=True)
    subprocess.run(["/usr/sbin/dkms", "install", "-m", "gpu-unlock", "-v", pkg_ver], check=True)
    with grub.open("r", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        before = handle.read()
        updated = enable_grub_arg(before)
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
            if not re.search(r"(?m)^\s*linux(?:efi)?\s+.*\bgpu_unlock\.targets=all(?:\s|$)", entries):
                raise ValueError("生成的启动配置未包含 gpu_unlock.targets=all。")
        except BaseException:
            print("配置未成功，正在恢复原始启动配置。", flush=True)
            apply(before)
            raise

if __name__ == "__main__":
    install_dkms_and_grub(Path(sys.argv[1]), Path("/etc/default/grub"), Path("/boot/grub/grub.cfg"))
PY
    echo "GPU Unlock DKMS 与启动配置已就绪，请重启系统后验证模块加载。"
    ;;
  *)
    echo "GPU Unlock 仅支持 status、rollback 与已校验源码目录的 install-dkms。" >&2
    exit 2
    ;;
esac

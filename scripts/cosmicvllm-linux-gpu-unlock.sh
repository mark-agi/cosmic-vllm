#!/usr/bin/env bash
# CosmicVLLM Linux Independent Edition — Native Kernel GPU Unlock Installer (DKMS + Firmware + initramfs + GRUB)
# Supported hardware: NVIDIA GeForce RTX 20/30/40 series (Turing / Ampere / Ada Lovelace)
# Note: Requires bare-metal Ubuntu/Debian Linux (NOT WSL2, because WSL2 uses Windows WDDM /dev/dxg).
set -euo pipefail

ACTION="${1:-status}"
SUDO=""
if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
  SUDO="sudo"
fi

check_env() {
  if [[ "$(uname -s)" != "Linux" ]]; then
    echo "[CosmicVLLM] ERROR: GPU Unlock 仅支持原生 Linux 内核环境。"
    exit 1
  fi
  if grep -qiE "microsoft|wsl" /proc/version 2>/dev/null; then
    echo "[CosmicVLLM] ERROR: 检测到 WSL2 虚拟内核；GPU Unlock 需要在物理机原生 Ubuntu/Debian Linux 下运行（WSL2 无法加载 nvidia.ko 内核模块）。"
    exit 2
  fi
}

grub_add_param() {
  local grub_file="/etc/default/grub"
  if [[ ! -f "$grub_file" ]]; then
    echo "[CosmicVLLM] WARN: 未找到 $grub_file，跳过 GRUB 参数自动写入。"
    return 0
  fi
  if grep -q "gpu_unlock\.targets=" "$grub_file"; then
    echo "[CosmicVLLM] GRUB 已包含 gpu_unlock.targets 参数。"
    return 0
  fi
  $SUDO cp -a "$grub_file" "${grub_file}.cosmicvllm.bak.$(date +%s)"
  $SUDO python3 - "$grub_file" <<'PY'
import re, sys
p = sys.argv[1]
txt = open(p, "r", encoding="utf-8").read()
if re.search(r'^GRUB_CMDLINE_LINUX_DEFAULT="([^"]*)"', txt, flags=re.M):
    txt = re.sub(
        r'^GRUB_CMDLINE_LINUX_DEFAULT="([^"]*)"',
        lambda m: f'GRUB_CMDLINE_LINUX_DEFAULT="{(m.group(1) + " gpu_unlock.targets=all").strip()}"',
        txt,
        count=1,
        flags=re.M,
    )
else:
    txt += '\nGRUB_CMDLINE_LINUX_DEFAULT="gpu_unlock.targets=all"\n'
open(p, "w", encoding="utf-8").write(txt)
PY
  if command -v update-grub >/dev/null 2>&1; then
    $SUDO update-grub
  elif command -v grub-mkconfig >/dev/null 2>&1; then
    $SUDO grub-mkconfig -o /boot/grub/grub.cfg
  fi
}

grub_remove_param() {
  local grub_file="/etc/default/grub"
  if [[ ! -f "$grub_file" ]] || ! grep -q "gpu_unlock\.targets=" "$grub_file"; then
    return 0
  fi
  $SUDO python3 - "$grub_file" <<'PY'
import re, sys
p = sys.argv[1]
txt = open(p, "r", encoding="utf-8").read()
txt = re.sub(r'\s*gpu_unlock\.targets=[^\s"\']+', '', txt)
txt = re.sub(r'GRUB_CMDLINE_LINUX_DEFAULT="\s+', 'GRUB_CMDLINE_LINUX_DEFAULT="', txt)
open(p, "w", encoding="utf-8").write(txt)
PY
  if command -v update-grub >/dev/null 2>&1; then
    $SUDO update-grub
  elif command -v grub-mkconfig >/dev/null 2>&1; then
    $SUDO grub-mkconfig -o /boot/grub/grub.cfg
  fi
}

case "$ACTION" in
  status)
    check_env
    mod_loaded=0
    cmdline_set=0
    dkms_ready=0
    [[ -d /sys/module/gpu_unlock ]] && mod_loaded=1
    grep -q "gpu_unlock\.targets=" /proc/cmdline 2>/dev/null && cmdline_set=1
    if [[ -f "/lib/modules/$(uname -r)/updates/dkms/gpu_unlock.ko" ]] || PATH="$PATH:/usr/sbin:/sbin" dkms status 2>/dev/null | grep -qiE 'gpu[-_]unlock.*(installed|已安装)'; then
      dkms_ready=1
    fi

    if [[ $mod_loaded -eq 1 && $cmdline_set -eq 1 ]]; then
      echo "[CosmicVLLM] ACTIVE: GPU Unlock 内核解封模块已激活并生效！"
    elif [[ $dkms_ready -eq 1 ]]; then
      echo "[CosmicVLLM] PENDING_REBOOT: GPU Unlock DKMS 已构建安装，重启物理机后生效。"
    else
      echo "[CosmicVLLM] INACTIVE: 物理机 Linux 已就绪，尚未启用 GPU Unlock 模块。"
    fi
    timeout 5 nvidia-smi --query-gpu=name,pci.device_id,driver_version --format=csv,noheader 2>/dev/null || true
    ;;

  install)
    check_env
    # Warn if running legacy proprietary NVIDIA <550 driver which can stay stuck in P8 clocks after GPU Unlock FLR handoff
    CUR_DRV="$(timeout 5 nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '[:space:]' || true)"
    CUR_MAJOR="${CUR_DRV%%.*}"
    if [[ -n "$CUR_MAJOR" && "$CUR_MAJOR" =~ ^[0-9]+$ && "$CUR_MAJOR" -lt 550 ]]; then
      echo "[CosmicVLLM] WARN: 检测到旧版闭源 NVIDIA 驱动 (${CUR_DRV})；GPU Unlock 在重启后需要现代 GSP 开放内核驱动 (nvidia-driver-580-open 或 570+/590+-open) 才能正常升频至 P0 满血频率。建议先升级驱动或在安装后执行 sudo apt-get install -y nvidia-driver-580-open。"
    fi
    echo "[CosmicVLLM] 1/6 检查并安装编译依赖 (dkms, build-essential, linux-headers, zstd, curl, python3)..."
    $SUDO apt-get update -y
    $SUDO apt-get install -y dkms build-essential zstd curl python3 "linux-headers-$(uname -r)" || true
    # Also ensure headers for newest installed kernel image if newer than running kernel
    NEWEST_KVER="$(ls -1 /boot/vmlinuz-* 2>/dev/null | sed 's|.*/vmlinuz-||' | sort -V | tail -n 1 || true)"
    if [[ -n "$NEWEST_KVER" && "$NEWEST_KVER" != "$(uname -r)" ]]; then
      $SUDO apt-get install -y "linux-headers-${NEWEST_KVER}" || true
    fi

    echo "[CosmicVLLM] 2/6 拉取 Cosmic 内核加速驱动源码包..."
    TMP_DIR="/opt/cosmicvllm/gpu-unlock"
    CACHE_DIR="/opt/cosmicvllm/gpu-unlock-cache"
    $SUDO rm -rf "$TMP_DIR"
    $SUDO mkdir -p "$TMP_DIR" "$CACHE_DIR"
    curl -fsSL "https://cosmicagi.cn/downloads/cosmic-gpu-unlock-dkms.tar.gz" | $SUDO tar -xz -C "$TMP_DIR" --strip-components=1

    echo "[CosmicVLLM] 3/6 下载并提取签名固件资产（首次约需 1-3 分钟）..."
    cd "$TMP_DIR"
    VER="$(cat VERSION | tr -d '[:space:]')"
    $SUDO make CACHE="$CACHE_DIR" assets

    echo "[CosmicVLLM] 4/6 安装 DKMS 源码、固件与 initramfs 启动钩子..."
    # Some repacked tarballs omit README.md which Makefile install-dkms expects
    if [[ ! -f README.md ]]; then
      printf "CosmicVLLM Native Kernel GPU Unlock DKMS (%s)\n" "$VER" | $SUDO tee README.md >/dev/null
    fi
    $SUDO make CACHE="$CACHE_DIR" install-dkms install-firmware install-initramfs-tools install-licenses

    # Clean any older DKMS entry for same version before registering
    $SUDO dkms remove -m gpu-unlock -v "$VER" --all 2>/dev/null || true
    $SUDO dkms add -m gpu-unlock -v "$VER"
    # Build & install for running kernel AND newest installed kernel (if any)
    for kver in "$(uname -r)" "$NEWEST_KVER"; do
      if [[ -n "$kver" && -d "/lib/modules/${kver}/build" ]]; then
        echo "[CosmicVLLM] 为内核 ${kver} 编译并安装 gpu-unlock/${VER} ..."
        $SUDO dkms build -m gpu-unlock -v "$VER" -k "$kver"
        $SUDO dkms install -m gpu-unlock -v "$VER" -k "$kver"
      fi
    done

    echo "[CosmicVLLM] 5/6 写入 GRUB 内核启动参数 (gpu_unlock.targets=all)..."
    grub_add_param

    echo "[CosmicVLLM] 6/6 重建 initramfs..."
    $SUDO update-initramfs -u -k all
    echo "[CosmicVLLM] 安装完成！请执行 sudo reboot 重启物理机使 RTX 显卡 Tensor Core 解封生效（如遇异常可在 GRUB 删去 gpu_unlock.targets=all 秒级回退）。"
    ;;

  rollback)
    check_env
    echo "[CosmicVLLM] 正在卸载 GPU Unlock DKMS、清理 GRUB 参数并恢复标准 initramfs..."
    grub_remove_param
    if command -v dkms >/dev/null 2>&1; then
      while IFS= read -r entry; do
        mod="${entry%%,*}"
        mod="${mod// /}"
        [[ -n "$mod" ]] && $SUDO dkms remove "$mod" --all || true
      done < <(dkms status 2>/dev/null | grep -iE 'gpu[-_]unlock' | sed 's/:.*//' | sed 's/, /\//g' || true)
    fi
    if [[ -d /sys/module/gpu_unlock ]]; then
      $SUDO modprobe -r gpu_unlock || true
    fi
    $SUDO rm -rf /usr/src/gpu-unlock-* /usr/lib/firmware/gpu-unlock \
      /usr/share/initramfs-tools/modules.d/gpu-unlock.conf \
      /usr/share/initramfs-tools/scripts/init-top/gpu-unlock \
      /etc/modules-load.d/*gpu*unlock* /etc/modprobe.d/*gpu*unlock* || true
    $SUDO apt-get remove -y gpu-unlock-dkms gpu-unlock-firmware 2>/dev/null || true
    $SUDO update-initramfs -u -k all
    echo "[CosmicVLLM] 已回退完成，重启生效。"
    ;;

  *)
    echo "Usage: $0 {status|install|rollback}"
    exit 1
    ;;
esac

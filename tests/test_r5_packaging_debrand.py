"""Tests for M6 / R5: version 4.2.0 consistency, Windows installer de-branding & unified pipeline, and CI de-brand audit."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest

import cosmicvllm

REPO_ROOT = Path(__file__).resolve().parent.parent
DESKTOP_DIR = REPO_ROOT / "desktop"
INSTALLER_DIR = DESKTOP_DIR / "build" / "installer"
WIN_RELEASE_DIR = DESKTOP_DIR / "build" / "windows-release"


def test_version_420_consistency():
    assert cosmicvllm.__version__ == "4.2.0"

    pkg = json.loads((DESKTOP_DIR / "package.json").read_text(encoding="utf-8"))
    assert pkg["version"] == "4.2.0"
    assert pkg["build"]["appId"] == "ai.cosmic.vllm"
    assert pkg["build"]["productName"] == "Cosmic Factory"
    assert pkg["build"]["win"]["artifactName"] == "CosmicFactory-Windows-${version}-${arch}-Setup.${ext}"
    assert pkg["build"]["mac"]["artifactName"] == "CosmicFactory-macOS-${version}-${arch}.${ext}"
    assert pkg["build"]["linux"]["artifactName"] == "CosmicFactory-Linux-${version}-${arch}.${ext}"
    assert pkg["build"]["dmg"]["title"] == "Cosmic Factory ${version}"
    assert pkg["build"]["dmg"]["background"] == "build/dmg-background.png"
    assert pkg["build"]["dmg"]["iconSize"] == 104
    assert pkg["build"]["dmg"]["window"] == {"width": 600, "height": 380}
    assert pkg["build"]["nsis"]["shortcutName"] in ("奇点工厂", "Cosmic Factory")
    assert (DESKTOP_DIR / "build" / "dmg-background.png").is_file()
    assert (DESKTOP_DIR / "build" / "dmg-background@2x.png").is_file()
    assert (DESKTOP_DIR / "build" / "installerHeader.bmp").is_file()
    assert (DESKTOP_DIR / "build" / "installerSidebar.bmp").is_file()

    nsi = (INSTALLER_DIR / "CosmicSetup.nsi").read_text(encoding="utf-8")
    assert '!define APP_VERSION "4.2.0"' in nsi
    assert '!define OUT_FILE "../../release/CosmicFactory-Windows-${APP_VERSION}-x64-Setup.exe"' in nsi

    ps1 = (INSTALLER_DIR / "CosmicInstallerUI.ps1").read_bytes().decode("utf-8-sig")
    assert '[string]$Version = "4.2.0"' in ps1


def test_electron_and_linux_update_continuity_preserved():
    gateway_ts = (DESKTOP_DIR / "electron" / "gateway-start.ts").read_text(encoding="utf-8")
    assert 'value.product === "CosmicVLLM"' in gateway_ts
    assert "奇点工厂" in gateway_ts and "Cosmic Factory" in gateway_ts

    main_ts = (DESKTOP_DIR / "electron" / "main.ts").read_text(encoding="utf-8")
    assert 'app.setName("Cosmic Factory")' in main_ts
    assert "migrateLegacyUserData()" in main_ts
    assert 'SRC="$MNT/Cosmic Factory.app"' in main_ts
    assert 'SRC="$MNT/Cosmic vLLM.app"' in main_ts
    assert 'identifier "ai.cosmic.factory"' in main_ts
    assert 'identifier "ai.cosmic.vllm"' in main_ts
    assert "奇点工厂" in main_ts and "Cosmic Factory" in main_ts

    after_install = (DESKTOP_DIR / "build" / "linux-after-install.sh").read_text(encoding="utf-8")
    assert 'SANDBOX="/opt/Cosmic Factory/chrome-sandbox"' in after_install

    after_pack = (DESKTOP_DIR / "build" / "afterPack.cjs").read_text(encoding="utf-8")
    assert 'version || "4.2.0"' in after_pack
    assert "parts[2] ?? 0" in after_pack
    assert 'InternalName: "Cosmic Factory"' in after_pack
    assert 'ProductName: "Cosmic Factory"' in after_pack


def test_cosmic_setup_nsi_debranded_and_llama_server_free():
    nsi = (INSTALLER_DIR / "CosmicSetup.nsi").read_text(encoding="utf-8")
    assert 'Name "Cosmic Factory · 奇点工厂"' in nsi
    assert 'InstallDir "$LOCALAPPDATA\\Programs\\Cosmic Factory"' in nsi
    assert 'BrandingText "奇点工厂 · Cosmic Factory ${APP_VERSION}"' in nsi
    assert 'VIAddVersionKey "ProductName" "Cosmic Factory"' in nsi
    assert 'VIAddVersionKey "FileDescription" "奇点工厂 · Cosmic Factory ${APP_VERSION} Setup"' in nsi
    assert 'Delete "$DESKTOP\\奇点工厂.lnk"' in nsi
    assert 'Delete "$SMPROGRAMS\\奇点工厂.lnk"' in nsi
    assert 'taskkill /F /IM "Cosmic Factory.exe"' in nsi
    assert 'taskkill /F /IM "Cosmic vLLM.exe"' in nsi
    assert 'taskkill /F /IM "CosmicVLLM.exe"' in nsi
    assert "$_" not in nsi.replace("$$_", ""), "Unescaped PowerShell $_ inside NSIS script triggers warning 6000"
    assert "$$_.ExecutablePath" in nsi and "$$_.ProcessId" in nsi
    assert "llama-server" not in nsi.lower()
    assert "strata" not in nsi.lower()
    assert "freetoken" not in nsi.lower()
    assert "ktransformers" not in nsi.lower()


def test_cosmic_installer_ui_ps1_bom_valid_xaml_balanced_and_debranded():
    ps1_path = INSTALLER_DIR / "CosmicInstallerUI.ps1"
    raw = ps1_path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf"), "CosmicInstallerUI.ps1 must have UTF-8 BOM for PowerShell 5.1"

    text = raw.decode("utf-8-sig")
    m = re.search(r'\[xml\]\$xaml\s*=\s*@"\r?\n(.*?)\r?\n"@', text, re.S)
    assert m is not None
    ET.fromstring(m.group(1))

    # Verify balanced curly braces outside XAML & string literals are well-formed
    no_xaml = text[: m.start()] + text[m.end() :]
    opens = no_xaml.count("{")
    closes = no_xaml.count("}")
    assert opens == closes, f"Unbalanced braces in CosmicInstallerUI.ps1: {{={opens}, }}={closes}"

    assert "cosmic vllm" not in text.lower()
    assert "llama-server" not in text.lower()
    assert "strata" not in text.lower()
    assert "freetoken" not in text.lower()
    assert "ktransformers" not in text.lower()
    assert "Extracting bundled Python" not in text
    assert "Deploying hardware profiles" not in text
    assert "SetProcessDpiAwarenessContext" in text
    assert "ImageBrush" in text
    assert 'Programs\\Cosmic Factory' in text
    assert '"Cosmic Factory.exe"' in text
    assert 'Title="奇点工厂 · Cosmic Factory 安装向导"' in text
    assert 'Text="安装 奇点工厂"' in text
    assert 'Text="奇点工厂 已安装完成"' in text
    assert "奇点工厂.lnk" in text
    assert '"DisplayName" -Value "奇点工厂 · Cosmic Factory"' in text
    assert text.count("5d1e5b41-7084-51a2-99ea-6520e3745155") >= 2


def test_build_win_installer_supports_unsigned_local_dry_run_and_rejects_unflagged():
    mjs = INSTALLER_DIR / "build-win-installer.mjs"
    env_clean = {k: v for k, v in os.environ.items() if k not in ("COSMIC_ALLOW_UNSIGNED_INSTALLER", "COSMIC_SIGNED_STAGE")}

    # Without --unsigned-local / env override, must refuse to build unsigned release
    res_fail = subprocess.run(
        ["node", str(mjs)],
        cwd=str(DESKTOP_DIR),
        env=env_clean,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res_fail.returncode != 0
    assert "unsigned" in (res_fail.stderr + res_fail.stdout).lower()

    # With --unsigned-local --dry-run, succeeds and outputs 4.2.0 NSIS plan
    res_ok = subprocess.run(
        ["node", str(mjs), "--unsigned-local", "--dry-run"],
        cwd=str(DESKTOP_DIR),
        env=env_clean,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res_ok.returncode == 0, res_ok.stderr
    plan = json.loads(res_ok.stdout)
    assert plan["ok"] is True
    assert plan["dryRun"] is True
    assert plan["unsignedLocal"] is True
    assert plan["version"] == "4.2.0"
    assert plan["outExe"].endswith("CosmicFactory-Windows-4.2.0-x64-Setup.exe")
    assert "-DAPP_VERSION=4.2.0" in plan["nsisArgs"]


def test_windows_release_unifies_dir_and_custom_installer():
    cjs = (WIN_RELEASE_DIR / "windows-release.cjs").read_text(encoding="utf-8")
    assert "'--win', 'dir', '--x64'" in cjs
    assert "build-win-installer.mjs" in cjs
    assert "signWindowsExecutable" in cjs
    assert "verifyPair(" in cjs


def test_audit_debrand_static_and_customer_payloads():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import audit_debrand

    assert audit_debrand.audit_desktop_src() == []
    assert audit_debrand.audit_desktop_electron() == []
    assert audit_debrand.audit_windows_installer() == []
    assert audit_debrand.audit_simulated_payloads() == []
    assert audit_debrand.audit_live_api_payloads() == []
    assert audit_debrand.main() == 0

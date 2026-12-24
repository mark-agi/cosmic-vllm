"""Private, non-root Linux installer for the optional Volta compatibility layer."""

from __future__ import annotations

import ctypes
import errno
import hashlib
import os
import platform
import shutil
import signal
import stat
import subprocess
import tarfile
import tempfile
import time
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path


_PACKAGE = "volta-forever-0.1.7-linux-x86_64"
_URL = f"https://github.com/nbald/volta-forever/releases/download/v0.1.7/{_PACKAGE}.tar.gz"
_SHA256 = "236527f0356dcfa29661da6550acaa8324194525f87e3e14911af2464f7d773d"
_SIZE = 26_574_178
_PATH = "/usr/bin:/bin:/usr/local/bin"
_EXISTS = "已存在 Cosmic Volta 兼容组件目录或链接，已保留原内容。"


class _Failure(ValueError):
    """Only fixed, public error messages may pass through the install boundary."""


class _ReleaseRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        url = urllib.parse.urlsplit(newurl)
        if url.scheme != "https" or url.netloc not in {
            "github.com", "release-assets.githubusercontent.com", "objects.githubusercontent.com",
        }:
            raise _Failure("安装包下载地址校验失败。")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _download(dest: Path) -> None:
    digest = hashlib.sha256()
    size = 0
    deadline = time.monotonic() + 300
    opener = urllib.request.build_opener(_ReleaseRedirect())
    with opener.open(_URL, timeout=30) as response, dest.open("xb") as output:
        while chunk := response.read1(256 * 1024):
            if time.monotonic() > deadline:
                raise _Failure("安装包下载超时，请检查网络后重试。")
            size += len(chunk)
            if size > _SIZE:
                raise _Failure("安装包长度异常。")
            digest.update(chunk)
            output.write(chunk)
    if size != _SIZE or digest.hexdigest() != _SHA256:
        raise _Failure("安装包完整性校验失败，请重新下载。")


def _unpack(archive: Path, package: Path) -> None:
    package.mkdir(mode=0o700)
    remaining = 128 * 1024 * 1024
    with tarfile.open(archive, "r:gz") as tar:
        for index, member in enumerate(tar):
            parts = member.name.split("/")
            remaining -= member.size
            if (index >= 128 or remaining < 0 or parts[0] != _PACKAGE
                    or any(p in {"", ".", ".."} or "\\" in p for p in parts)):
                raise _Failure("安装包目录或大小异常。")
            target = package.joinpath(*parts[1:])
            # The release has exactly one alias. Recreate it after all writes.
            if member.issym() and parts[1:] == ["bin", "volta-forever"] and member.linkname == "vf":
                continue
            if member.isdir():
                target.mkdir(mode=0o700, exist_ok=True)
            elif member.isfile():
                with tar.extractfile(member) as src, target.open("xb") as out:
                    shutil.copyfileobj(src, out)
                target.chmod(0o700 if member.mode & 0o111 else 0o600)
            else:
                raise _Failure("安装包中包含不支持的文件类型。")
    if ((package / "VERSION").read_bytes().strip() != b"0.1.7 184a917"
            or not os.access(package / "bin/vf", os.X_OK)):
        raise _Failure("兼容组件版本或启动文件不匹配。")
    (package / "bin/volta-forever").symlink_to("vf")


def _run(package: Path, command: str, timeout: int) -> None:
    # Isolate caches and temporary files, and do not inherit VF, loader or Python overrides.
    env = {key: value for key, value in os.environ.items()
           if key.lower() in {"https_proxy", "no_proxy"}}
    env.update(PATH=_PATH, HOME=str(package.parent), TMPDIR=str(package.parent),
               PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", LC_ALL="C")
    proc = subprocess.Popen(
        [str(package / "bin/vf"), command], cwd=package, env=env, start_new_session=True,
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        status = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        # fetch can spawn aria2c, tar and xz. Reap the group before removing staging.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=10)
        raise _Failure("下载 NVIDIA 运行库超时。" if command == "fetch" else "Cosmic Volta 兼容组件自检超时。") from None
    if status:
        if command == "fetch":
            raise _Failure("NVIDIA 运行库下载或校验失败，请检查网络与可用空间。")
        raise _Failure("Cosmic Volta 兼容组件自检未通过，请检查显卡驱动和系统环境。")


def _publish(package: Path, target: Path) -> None:
    # Unlike os.rename, RENAME_NOREPLACE also protects a concurrently created empty directory.
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    at_fdcwd, no_replace = -100, 1
    if rename(at_fdcwd, os.fsencode(package), at_fdcwd, os.fsencode(target), no_replace):
        if ctypes.get_errno() == errno.EEXIST:
            raise _Failure(_EXISTS)
        raise _Failure("无法安全启用组件，请检查目录权限和文件系统兼容性。")


def _preflight(root: Path) -> None:
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise _Failure("Cosmic Volta 兼容组件只支持 Linux x86_64。")
    if not os.geteuid() or not os.getuid():
        raise _Failure("请以普通用户运行奇点工厂。")
    libc, version = platform.libc_ver()
    if libc != "glibc" or tuple(map(int, version.split(".")[:2])) < (2, 34):
        raise _Failure("本组件需要 glibc 2.34 或更高版本。")
    if not all(shutil.which(tool, path=_PATH) for tool in ("python3", "xz", "tar")):
        raise _Failure("请先准备系统工具 python3、xz 和 tar。")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o022:
        raise _Failure("请选择当前用户独占写入的本地运行库目录。")
    if os.path.lexists(root / "volta"):
        raise _Failure(_EXISTS)
    if shutil.disk_usage(root).free < 3 * 1024**3:
        raise _Failure("安装 Cosmic Volta 兼容组件需要至少 3 GiB 可用空间。")


def install_volta(
    root: Path, progress: Callable[[int, str], None], recheck: Callable[[], None],
) -> None:
    """The caller checks local authorization, V100 and R580 twice (doctor only warns)."""
    failure = "请确认当前设备和驱动仍符合安装条件。"
    try:
        recheck()
        root = root.absolute()
        failure = "无法准备运行库目录，请检查系统环境和写入权限。"
        _preflight(root)
        with tempfile.TemporaryDirectory(prefix=".volta-", dir=root) as temp:
            archive, package = Path(temp) / "vf.tar.gz", Path(temp) / _PACKAGE
            progress(5, "下载并校验 Cosmic Volta 兼容组件")
            failure = "无法下载兼容组件，请检查网络和可用空间。"
            _download(archive)
            progress(25, "检查并解压兼容组件")
            failure = "无法解压兼容组件，请检查可用空间。"
            _unpack(archive, package)
            archive.unlink()
            progress(35, "从 NVIDIA 下载并验证 CUDA 12.9.2 运行库")
            failure = "无法运行兼容组件，请检查本地目录执行权限。"
            _run(package, "fetch", 1800)
            for name in ("libcublas.so.12", "libcublasLt.so.12", "libnvJitLink.so.12"):
                path = (package / "cuda-12.9.2/lib" / name).resolve()
                if not path.is_relative_to(package.resolve()) or not path.is_file() or not path.stat().st_size:
                    raise _Failure("NVIDIA 运行库不完整，未启用组件。")
            progress(90, "检查 Cosmic Volta 兼容组件和本地运行库")
            _run(package, "doctor", 60)
            progress(98, "重新确认本机设备和安装条件")
            failure = "设备、驱动或安装条件已变化，未启用组件。"
            recheck()
            failure = "无法在本机安全启用 Cosmic Volta 兼容组件。"
            _publish(package, root / "volta")
    except _Failure:
        raise
    except Exception:
        # Network URLs, subprocess diagnostics and callback errors may contain secrets.
        raise ValueError(failure) from None


def volta_component_ready(vf_bin: str | None) -> bool:
    """Return True when the managed Cosmic Volta compatibility binary is installed and executable."""
    if not vf_bin:
        return False
    p = Path(vf_bin)
    return p.is_file() and os.access(p, os.X_OK)

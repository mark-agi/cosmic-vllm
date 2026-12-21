"""Regression checks for managed Linux GGUF libraries and installer readiness."""
import hashlib
import io
import zipfile
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest import mock

from cosmicvllm import runtimes as rt


class RuntimeReadinessTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dest = self.root / "standard"
        self.dest.mkdir()
        self.exe = self.dest / "llama-server"
        self.exe.write_bytes(b"fixture")
        rt._managed_linux_core_verified.cache_clear()

    def test_scoped_linux_linker_cache(self):
        (self.dest / "libllama.so.1.2.3").touch()
        with mock.patch.object(rt.sys, "platform", "linux"), mock.patch.object(rt.os, "access", return_value=True), mock.patch.object(rt.subprocess, "run") as run:
            rt._restore_linux_sonames(self.dest)
        self.assertEqual(run.call_args.args[0], ["/sbin/ldconfig", "-n", str(self.dest.resolve())])

    def test_no_linux_linker_on_other_platforms(self):
        (self.dest / "libllama.so.1.2.3").touch()
        with mock.patch.object(rt.sys, "platform", "win32"), mock.patch.object(rt.subprocess, "run") as run:
            rt._restore_linux_sonames(self.dest)
        run.assert_not_called()

    def test_flatten_then_restore(self):
        archive = self.root / "core.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            member = tarfile.TarInfo("core/libllama.so.1.2.3")
            member.size = 3
            tar.addfile(member, io.BytesIO(b"ELF"))
        with mock.patch.object(rt, "_restore_linux_sonames") as restore:
            rt._extract_archive_flat(archive, self.dest)
        restore.assert_called_once_with(self.dest)
        self.assertEqual((self.dest / "libllama.so.1.2.3").read_bytes(), b"ELF")

    def test_missing_binary_never_ready(self):
        self.assertFalse(rt.gguf_core_ready(None))
        self.assertFalse(rt.gguf_core_ready(str(self.root / "missing")))

    def test_existing_partial_binary_retried_on_library_change(self):
        with mock.patch.object(rt.sys, "platform", "linux"), mock.patch.object(rt, "_runtime_root", return_value=self.root), mock.patch.object(rt, "_verify_llama_binary", side_effect=[False, True]) as verify:
            self.assertFalse(rt.gguf_core_ready(str(self.exe)))
            self.assertFalse(rt.gguf_core_ready(str(self.exe)))
            ts = self.dest.stat().st_mtime_ns + 2000000000
            os.utime(self.dest, ns=(ts, ts))
            self.assertTrue(rt.gguf_core_ready(str(self.exe)))
            self.assertEqual(verify.call_count, 2)

    def test_directory_repair_precedes_redownload(self):
        cfg = mock.Mock()
        cfg.resolved_binaries.return_value = {"llamacpp": str(self.exe)}
        with mock.patch.object(rt.sys, "platform", "linux"), mock.patch.object(rt, "gguf_core_ready", side_effect=[False, True]), mock.patch.object(rt, "_restore_linux_sonames") as fix, mock.patch.object(rt, "_download_latest_llama_release") as fetch:
            rt._ensure_base_core_locked(self.root, "standard", cfg)
        fix.assert_called_once_with(self.dest)
        fetch.assert_not_called()

    def test_invalid_repair_still_requests_real_install(self):
        cfg = mock.Mock()
        cfg.resolved_binaries.return_value = {"llamacpp": str(self.exe)}
        with mock.patch.object(rt.sys, "platform", "linux"), mock.patch.object(rt, "gguf_core_ready", return_value=False), mock.patch.object(rt, "_restore_linux_sonames"), mock.patch.object(rt, "_download_latest_llama_release") as fetch:
            rt._ensure_base_core_locked(self.root, "standard", cfg)
        fetch.assert_called_once_with(self.dest, "standard")

    def test_failed_staged_download_preserves_original(self):
        def fail(path, engine, **kwargs):
            self.assertNotEqual(path, self.dest)
            path.mkdir()
            (path / "llama-server").write_bytes(b"partial")
            raise OSError("transfer interrupted")
        with mock.patch.object(rt.sys, "platform", "linux"), mock.patch.object(rt, "_fetch_llama_release", side_effect=fail):
            with self.assertRaises(OSError):
                rt._download_latest_llama_release(self.dest, "standard")
        self.assertEqual(self.exe.read_bytes(), b"fixture")
        self.assertEqual(list(self.root.iterdir()), [self.dest])

    def _new_build(self, path, engine, **kwargs):
        self.assertTrue(kwargs["fresh_attempts"])
        path.mkdir()
        (path / "llama-server").write_bytes(b"candidate")
        (path / "libggml.so.1.2.0").write_bytes(b"new")

    def test_clean_publish_preserves_open_mapped_inode(self):
        old_lib = self.dest / "libggml.so.1.1.1"
        old_lib.write_bytes(b"running")
        with old_lib.open("rb") as running, mock.patch.object(rt.sys, "platform", "linux"), mock.patch.object(rt, "_fetch_llama_release", side_effect=self._new_build), mock.patch.object(rt, "_verify_llama_binary", side_effect=[True,False]):
            self.assertEqual(rt._download_latest_llama_release(self.dest, "standard"), str(self.exe))
            self.assertEqual(running.read(), b"running")
        self.assertFalse(old_lib.exists())
        self.assertEqual(self.exe.read_bytes(), b"candidate")
        self.assertEqual(list(self.root.iterdir()), [self.dest])

    def test_repaired_while_in_flight_is_not_replaced(self):
        with mock.patch.object(rt.sys, "platform", "linux"), mock.patch.object(rt, "_fetch_llama_release", side_effect=self._new_build), mock.patch.object(rt, "_verify_llama_binary", return_value=True):
            rt._download_latest_llama_release(self.dest, "standard")
        self.assertEqual(self.exe.read_bytes(), b"fixture")
        self.assertFalse((self.dest / "libggml.so.1.2.0").exists())

    def test_failed_directory_switch_rolls_back(self):
        replace=os.replace
        def guarded(src, dst):
            if src.name == "candidate":
                raise OSError("destination busy")
            return replace(src,dst)
        with mock.patch.object(rt.sys, "platform", "linux"), mock.patch.object(rt, "_fetch_llama_release", side_effect=self._new_build), mock.patch.object(rt, "_verify_llama_binary", side_effect=[True,False]), mock.patch.object(rt.os, "replace", side_effect=guarded):
            with self.assertRaises(OSError):
                rt._download_latest_llama_release(self.dest, "standard")
        self.assertEqual(self.exe.read_bytes(), b"fixture")
        self.assertEqual(list(self.root.iterdir()), [self.dest])

    def test_mirror_failure_cannot_contaminate_next_attempt(self):
        path = self.root / "candidate"
        path.mkdir()
        mirrors = rt.COSMIC_CORE_LINUX_MIRRORS[:2]
        valid = b"checked"
        pin = (mirrors[0].rsplit("/", 1)[1], len(valid), hashlib.sha256(valid).hexdigest())

        def download(url, archive, **kwargs):
            if url == mirrors[0]:
                (path / "leftover.so").touch()
                archive.write_bytes(b"corrupt")
                return
            self.assertFalse((path / "leftover.so").exists())
            archive.write_bytes(valid)

        def extract(archive, dest, *, verified_stream):
            self.assertEqual(verified_stream.read(), valid)
            (dest / "llama-server").write_bytes(b"next")

        with mock.patch.multiple(rt, IS_MACOS=False, IS_WINDOWS=False, COSMIC_CORE_LINUX_MIRRORS=mirrors), \
                mock.patch.dict(rt._CORE_PINS, linux=pin), mock.patch.object(rt, "_broadcast_shared_core_state"), \
                mock.patch.object(rt, "_download_stream", side_effect=download), \
                mock.patch.object(rt, "_extract_archive_flat", side_effect=extract) as unpack, \
                mock.patch.object(rt, "_verify_llama_binary", return_value=True):
            self.assertEqual(rt._download_from_cosmic_cdn(path, "standard", fresh_attempts=True), str(path / "llama-server"))
        unpack.assert_called_once()
        self.assertEqual(list(path.iterdir()), [path / "llama-server"])


class OfficialCoreIntegrityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for patch in (
            mock.patch.multiple(rt, IS_MACOS=False, IS_WINDOWS=False),
            mock.patch.object(rt, "_broadcast_shared_core_state"),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def test_nine_official_urls_are_pinned_for_correct_platform(self):
        for mac, win, urls, size in [
            (True, False, rt.COSMIC_CORE_MAC_MIRRORS, 17018542),
            (False, True, rt.COSMIC_CORE_WIN_MIRRORS, 775825820),
            (False, False, rt.COSMIC_CORE_LINUX_MIRRORS, 810967471),
        ]:
            with mock.patch.multiple(rt, IS_MACOS=mac, IS_WINDOWS=win):
                self.assertEqual(len(set(urls)), 3)
                pins = {rt._core_pin(url) for url in urls}
                self.assertEqual(len(pins), 1)
                self.assertEqual(pins.pop()[0], size)

    def test_reject_unknown_sources_protocol_and_wrong_platform(self):
        good = rt.COSMIC_CORE_LINUX_MIRRORS[0]
        for url in [good + "?changed", good.replace("https:", "http:"), good.replace("xn--api-o99fw79b.com", "example.invalid"), rt.COSMIC_CORE_MAC_MIRRORS[1]]:
            with self.subTest(url=url), self.assertRaises(RuntimeError):
                rt._core_pin(url)

    def test_invalid_or_missing_pin_never_downloads(self):
        for pins in [{}, {"linux": ("cosmic-core-linux-cuda128-x64.tar.gz", 12, "")}]:
            with mock.patch.dict(rt._CORE_PINS, pins, clear=True), mock.patch.object(rt, "_download_stream") as fetch:
                with self.assertRaises(RuntimeError):
                    rt._fetch_llama_release(self.root, "standard")
                fetch.assert_not_called()

    def test_corruption_never_unpacks_executes_or_falls_back_to_an_unpinned_source(self):
        original = self.root / "llama-server"
        original.write_bytes(b"keep working")
        pin = ("cosmic-core-linux-cuda128-x64.tar.gz", 4096, hashlib.sha256(b"A" * 4096).hexdigest())
        def corrupt(url, archive, **kwargs):
            archive.write_bytes(b"B" * 4096)
        with mock.patch.dict(rt._CORE_PINS, linux=pin), mock.patch.object(rt, "_download_stream", side_effect=corrupt) as fetch, \
                mock.patch.object(rt, "_extract_archive_flat") as unpack, mock.patch.object(rt, "_verify_llama_binary") as execute, \
                mock.patch.object(rt, "open_url_resilient") as upstream:
            with self.assertRaisesRegex(RuntimeError, "完整性"):
                rt._fetch_llama_release(self.root, "standard")
            self.assertEqual(fetch.call_count, 3)
            unpack.assert_not_called()
            execute.assert_not_called()
            upstream.assert_not_called()
        self.assertEqual(original.read_bytes(), b"keep working")
        self.assertEqual(list(self.root.iterdir()), [original])

    def test_transport_errors_do_not_fall_back_to_a_moving_release(self):
        with mock.patch.object(rt, "_download_stream", side_effect=OSError("offline")), \
                mock.patch.object(rt, "open_url_resilient") as upstream:
            with self.assertRaises(RuntimeError):
                rt._fetch_llama_release(self.root, "standard")
            upstream.assert_not_called()

    def test_short_long_and_empty_payloads(self):
        for value in [b"", b"abc", b"abcde"]:
            with self.subTest(value=value), self.assertRaises(RuntimeError):
                rt._verify_core_archive(io.BytesIO(value), 4, hashlib.sha256(value).hexdigest())

    def test_digest_spans_multiple_blocks_and_rewinds(self):
        exact = bytes(1024 * 1024 + 11)
        stream = io.BytesIO(exact)
        rt._verify_core_archive(stream, len(exact), hashlib.sha256(exact).hexdigest())
        self.assertEqual(stream.tell(), 0)

    @staticmethod
    def _response(url, content, headers):
        stream = io.BytesIO(content)
        stream.headers = headers
        stream.geturl = lambda: url
        return stream

    def test_wrong_declared_size_redirect_and_unbounded_content_rejected(self):
        url = rt.COSMIC_CORE_LINUX_MIRRORS[0]
        for final, headers in [(url, {"Content-Length": "3090"}), (url, {}), ("https://example.invalid/redirect", {})]:
            path = self.root / "tmp"
            with self.subTest(final=final, headers=headers), mock.patch.object(rt, "open_url_resilient", return_value=self._response(final, b"x" * 2200, headers)):
                with self.assertRaises(OSError):
                    rt._download_stream(url, path, core_size=2048)
                self.assertLessEqual(path.stat().st_size, 2048)

    def test_zip_and_tar_from_checked_descriptor_not_a_reopened_path(self):
        for win in [True, False]:
            content = io.BytesIO()
            if win:
                with zipfile.ZipFile(content, "w") as archive:
                    archive.writestr("sub/llama-server.exe", b"fixture")
            else:
                with tarfile.open(fileobj=content, mode="w:gz") as archive:
                    info = tarfile.TarInfo("sub/llama-server")
                    info.size = 7
                    archive.addfile(info, io.BytesIO(b"fixture"))
            data = content.getvalue()
            content.seek(0)
            rt._verify_core_archive(content, len(data), hashlib.sha256(data).hexdigest())
            different = self.root / ("name.zip" if win else "name.tar.gz")
            different.write_bytes(b"invalid content at the original pathname")
            with mock.patch.object(rt, "_restore_linux_sonames"):
                rt._extract_archive_flat(different, self.root, verified_stream=content)
            self.assertEqual((self.root / ("llama-server.exe" if win else "llama-server")).read_bytes(), b"fixture")

    def test_other_downloads_retain_their_existing_call_contract(self):
        dest = self.root / "unrelated"
        with mock.patch.object(rt, "open_url_resilient", return_value=self._response("https://elsewhere.invalid", bytes(2048), {})):
            rt._download_stream("https://example.invalid", dest)
        self.assertEqual(dest.stat().st_size, 2048)


if __name__ == "__main__":
    unittest.main()

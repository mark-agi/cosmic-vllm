"""One-click GGUF selection must never mix or truncate a split model."""
import unittest

from cosmicvllm.hub import parse_quant, pick_recommended_file


HW = {"total_vram_gib": 16, "ram": {"total_gib": 32}}


def weight(path: str, gib: int = 2) -> dict:
    return {"name": path.rsplit("/", 1)[-1], "path": path, "format": "gguf", "size_bytes": gib * 1024**3}


def shard(folder: str, index: int, total: int = 2, gib: int = 2) -> dict:
    return weight(f"{folder}/model-{index:05d}-of-{total:05d}.gguf", gib)


class GGUFSelectionTests(unittest.TestCase):
    def test_directories_stay_separate_and_group_bytes_are_scored(self):
        small = [shard("NVFP4", i) for i in (1, 2)]
        large = [shard("FP8", i, gib=8) for i in (1, 2)]
        files = [large[1], small[1], large[0], small[0]]
        self.assertEqual(pick_recommended_file(files, HW), small)
        self.assertEqual(pick_recommended_file(files, HW, large[1]["path"]), large)
        self.assertEqual(pick_recommended_file(files, HW, small[0]["name"]), [])

    def test_partial_directories_cannot_complete_each_other(self):
        files = [shard("nv", 1), shard("fp8", 2)]
        self.assertEqual(pick_recommended_file(files, HW), [])

    def test_shard_totals_do_not_merge_even_in_same_directory(self):
        expected = [shard("a", 1), shard("a", 2)]
        files = [shard("a", 3, 3), *expected]
        self.assertEqual(pick_recommended_file(files, HW), expected)
        self.assertEqual(pick_recommended_file(files, HW, files[0]["name"]), [])

    def test_missing_duplicate_and_out_of_range_indices(self):
        fallback = weight("other-Q8_0.gguf", 10)
        for total, indices in [(3, [1, 3]), (2, [1, 1]), (2, [1, 2, 2]),
                               (2, [0, 1]), (2, [1, 3]), (0, [0])]:
            with self.subTest(total=total, indices=indices):
                parts = [shard("a", n, total) for n in indices]
                self.assertEqual(pick_recommended_file(parts, HW), [])
                self.assertEqual(pick_recommended_file(parts + [fallback], HW), [fallback])
                self.assertEqual(pick_recommended_file(parts + [fallback], HW, parts[0]["path"]), [])

    def test_explicit_shard_resolves_whole_variant_or_fails_closed(self):
        first, last = shard("v1", 1), shard("v1", 2)
        files = [last, weight("other-Q4_K_M.gguf"), first]
        for pref in (last["name"], first["path"].upper(), "v1/model-"):
            self.assertEqual(pick_recommended_file(files, HW, pref), [first, last])
        self.assertEqual(pick_recommended_file(files, HW, shard("v2", 1)["path"]), [])
        self.assertEqual(pick_recommended_file(files, HW, shard("v1", 3, 3)["name"]), [])

    def test_no_path_and_no_name_fallbacks(self):
        for field in ("name", "path"):
            files = [shard("v1", n) for n in (1, 2)]
            for part in files:
                del part[field]
            self.assertEqual(pick_recommended_file(files[::-1], HW, "model-00001-of-00002.gguf"), files)

    def test_unsplit_and_safetensors_behaviour(self):
        q4, q8 = weight("m-Q4_K_M.gguf", 6), weight("m-Q8_0.gguf", 10)
        self.assertEqual(pick_recommended_file([q8, q4], HW), [q4])
        self.assertEqual(pick_recommended_file([q4, q8], HW, q8["name"]), [q8])
        self.assertEqual(pick_recommended_file([q4, q8], HW, "Q8_0"), [q8])
        self.assertEqual(pick_recommended_file([q4, q8], HW, "stale.gguf"), [q4])
        st = [{"name": f"model-{n:05d}-of-00002.safetensors", "format": "safetensors"} for n in (1, 2)]
        self.assertEqual(pick_recommended_file(st[::-1], HW), st)

    def test_fp4_labels_are_distinct(self):
        for quant in ("FP4", "NVFP4", "MXFP4", "MXFP4_MOE", "FP8", "Q4_K_M", "Q8_0"):
            self.assertEqual(parse_quant("model-" + quant.lower() + ".gguf"), quant)

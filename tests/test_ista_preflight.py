import pytest
from cosmicvllm import library

first = "Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf"
second = first.replace("00001", "00002")
header = b"GGUF" + (3).to_bytes(4, "little") + (1).to_bytes(8, "little") * 2


@pytest.mark.parametrize("bad", [None, b"", header, b"<html>" + bytes(22), b"GGUF" + bytes(24)])
def test_no_false_complete_or_stale_launch(monkeypatch, tmp_path, bad):
    monkeypatch.setitem(library._ISTA_MAIN_BYTES, "Q4_K_S", 26)
    monkeypatch.setattr(library, "_ISTA_TABLE_BYTES", (28, 30))
    a, b = tmp_path / first, tmp_path / second
    a.write_bytes(header + b"ok")
    if bad is not None:
        b.write_bytes(bad)
    assert not library.scan_library([str(tmp_path)], {})[0]["complete_shards"]
    with pytest.raises(ValueError, match="2/2"):
        library.check_ista_launch(str(a))
    b.write_bytes(header + b"xxxx")
    library.check_ista_launch(str(a))
    assert library.scan_library([str(tmp_path)], {})[0]["complete_shards"]
    a.write_bytes(header)
    with pytest.raises(ValueError, match="1/2"):
        library.check_ista_launch(str(b))


def test_known_sizes_and_non_ista(tmp_path):
    assert library._ISTA_MAIN_BYTES["Q4_K_S"] == 20_924_383_520
    assert 21_760_487_616 in library._ISTA_TABLE_BYTES
    library.check_ista_launch(str(tmp_path / "different-00001-of-00002.gguf"))

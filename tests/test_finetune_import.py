from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from cosmicvllm.finetune import _normalize_dataset_rows, _parse_xlsx_rows, convert_and_save_dataset


def workbook(rows):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as book:
        book.writestr("xl/worksheets/sheet1.xml", "<worksheet><sheetData>" + rows + "</sheetData></worksheet>")
    return buf.getvalue()


class TestFinetuneImport(unittest.TestCase):
    def test_sparse_excel_maps_by_reference_not_position(self):
        sheet = workbook("""
        <row><c r="A1" t="inlineStr"><is><t>问题</t></is></c><c r="B1" t="inlineStr"><is><t>备注</t></is></c>
             <c r="C1" t="inlineStr"><is><t>回答</t></is></c><c r="AA1" t="inlineStr"><is><t>来源</t></is></c></row>
        <row><c r="A2" t="inlineStr"><is><t>2+2?</t></is></c><c r="C2"><v>4</v></c><c r="AA2"><v>2026</v></c></row>""")
        row = _parse_xlsx_rows(sheet)[0]
        self.assertEqual((row["问题"], row["备注"], row["回答"], row["来源"]), ("2+2?", "", "4", "2026"))
        result = _normalize_dataset_rows([row], "sft")
        self.assertEqual(result[0]["messages"][-1]["content"], "4")

    def test_excel_implicit_and_sparse_header(self):
        sheet = workbook('<row><c><v>prompt</v></c><c r="D1"><v>answer</v></c></row>'
                         '<row><c><v>q</v></c><c><v>unrelated</v></c><c r="D2"><v>0</v></c></row>')
        self.assertEqual(_parse_xlsx_rows(sheet)[0]["answer"], "0")

    def test_same_second_does_not_replace_another_upload(self):
        with tempfile.TemporaryDirectory() as tmp, patch("cosmicvllm.finetune.time.strftime", return_value="0101-000000"):
            def upload(answer):
                raw = f"问题,回答\nwho?,{answer}\n".encode()
                return convert_and_save_dataset(Path(tmp), "example.csv", base64.b64encode(raw).decode())
            a, b = upload("one"), upload("two")
            self.assertNotEqual(a["train_file"], b["train_file"])
            for rec, answer in ((a, "one"), (b, "two")):
                data = json.loads(Path(rec["train_file"]).read_text())
                self.assertEqual(data["messages"][-1]["content"], answer)

    def test_mixed_headers_and_zero_labels(self):
        records = [{" QUESTion ": "x", " ANSWER ": 0, "Role": "n"}]
        self.assertEqual(_normalize_dataset_rows(records, "sft")[0]["messages"][-1]["content"], "0")
        self.assertEqual(_normalize_dataset_rows([{"prompt": "test", "answer": 0}], "grpo")[0]["solution"], "0")

    def test_missing_cells_are_not_synthesized_into_preference_targets(self):
        rows = [{"问题": "q", "回答": "ok", "差回答": ""}]
        self.assertEqual(_normalize_dataset_rows(rows, "dpo"), [])
        self.assertEqual(_normalize_dataset_rows([{"prompt":"q","chosen":"ok","rejected":""}], "dpo"), [])

    def test_bad_csv_extra_column_has_actionable_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = base64.b64encode(b"prompt,answer\nq,unquoted,comma\n").decode()
            with self.assertRaisesRegex(ValueError, "2"):
                convert_and_save_dataset(Path(tmp), "sample.csv", raw)

    def test_malformed_paradigm_does_not_create_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = base64.b64encode(b"prompt,answer\nq,ok\n").decode()
            with self.assertRaises(ValueError):
                convert_and_save_dataset(Path(tmp), "sample.csv", raw, "bad/label")
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_kto_keeps_boolean_labels_including_explicit_false(self):
        messages = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}]
        rows = [{"messages": messages, "label": False}, {"问题": "Q", "回答": "A", "反馈": "赞"},
                {"prompt": "Q", "response": "A", "label": 0}, {"prompt": "Q", "response": "A", "label": "unknown"}]
        out = _normalize_dataset_rows(rows, "kto")
        self.assertEqual(out, [{"messages": messages, "label": label} for label in (False, True, False)])
        self.assertTrue(all(type(item["label"]) is bool for item in out))

    def test_kto_examples_do_not_overwrite_dpo(self):
        from cosmicvllm.finetune import create_paradigm_sample_dataset
        with tempfile.TemporaryDirectory() as tmp:
            kto = create_paradigm_sample_dataset(Path(tmp), "kto")
            dpo = create_paradigm_sample_dataset(Path(tmp), "dpo")
            self.assertNotEqual(kto["data_dir"], dpo["data_dir"])
            rows = [json.loads(line) for line in Path(kto["train_file"]).read_text().splitlines()]
            self.assertEqual({r["label"] for r in rows}, {True, False})

    def test_missing_negative_is_counted_and_reused_validation_disclosed(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = base64.b64encode(b"prompt,answer,bad\nq,a,\nq2,a2,b2\n").decode()
            rec = convert_and_save_dataset(Path(tmp), "data.csv", raw, "dpo")
            self.assertEqual((rec["train_samples"], rec["skipped_samples"]), (1, 1))
            self.assertIn("复用", rec["message"])

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
from fastapi.testclient import TestClient
from cosmicvllm.api import create_app


class EmptyCompletionTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        (root / "config.json").write_text(json.dumps({
            "cosmic_account": {"logged_in": True, "site": "global", "account_id": "fixture"},
        }))
        hw_patch = patch("cosmicvllm.api.get_hardware_snapshot", return_value={})
        sync_patch = patch("cosmicvllm.api.sync_local_vllm_usage_to_cloud", return_value=None)
        hw_patch.start()
        sync_patch.start()
        self.addCleanup(hw_patch.stop)
        self.addCleanup(sync_patch.stop)
        self.client = TestClient(create_app(data_dir=root), client=("127.0.0.1", 50000))
        self.addCleanup(self.client.close)

    def request(self, choices, status=200):
        slot = {"status": "ready", "engine_id": "standard", "backend_url": "http://127.0.0.1:11990", "served_model_id": "fixture"}
        resp = httpx.Response(status, json={"choices": choices} if status == 200 else {"error": {"message": "busy"}})
        with patch("cosmicvllm.api.RuntimeSupervisor.resolve_slot", return_value=slot), \
                patch.object(httpx.AsyncClient, "post", new=AsyncMock(return_value=resp)) as proxy:
            response = self.client.post("/v1/chat/completions", json={
                "model": "fixture", "stream": False, "messages": [{"role": "user", "content": "hello"}],
            })
            proxy.assert_awaited_once()
            return response

    def test_empty_stop_is_not_success(self):
        result = self.request([{"finish_reason": "stop", "message": {"role": "assistant", "content": "  "}}])
        self.assertEqual(result.status_code, 502)
        self.assertEqual(result.json()["error"]["type"], "empty_completion")

    def test_empty_list(self):
        self.assertEqual(self.request([]).status_code, 502)

    def test_alternative_outputs(self):
        for msg in ({"content": "0"}, {"tool_calls": [{"id": "call"}]}, {"function_call": {"name": "f"}},
                    {"audio": {"data": "fixture"}}, {"content": [{"type": "text", "text": "ok"}]},
                    {"refusal": "declined"}, {"reasoning_content": "fixture"}):
            with self.subTest(msg=msg):
                choices = [{"finish_reason": "stop", "message": msg}]
                result = self.request(choices)
                self.assertEqual(result.status_code, 200)
                self.assertEqual(result.json()["choices"], choices)

    def test_filtered_or_truncated(self):
        for reason in ("content_filter", "length"):
            self.assertEqual(self.request([{"finish_reason": reason, "message": {"content": None}}]).status_code, 200)

    def test_multiple_choices(self):
        self.assertEqual(self.request([{"finish_reason": "stop","message": {"content": ""}},
                                       {"finish_reason": "stop","message": {"content": "ok"}}]).status_code, 200)

    def test_error_propagation(self):
        self.assertEqual(self.request([], 429).status_code, 429)

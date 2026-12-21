"""Public search must distinguish unavailable, empty and valid results."""
import json
from unittest.mock import patch

from fastapi.testclient import TestClient
import pytest

from cosmicvllm import hub
from cosmicvllm.api import create_app


@pytest.fixture
def client(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({
        "api_keys": [], "api_key": "", "cosmic_account": {"logged_in": True},
    }))
    with patch("cosmicvllm.api.get_hardware_snapshot", return_value={}):
        app = create_app(data_dir=tmp_path)
        yield TestClient(app, client=("127.0.0.1", 50980))


@pytest.mark.parametrize("name", ["github", "modelscope", "huggingface"])
@pytest.mark.parametrize("error", [TimeoutError, ValueError, OSError])
def test_search_failure(client, name, error):
    with patch("cosmicvllm.api.search_" + name, side_effect=error("https://qa.invalid?access_token=qa-value")):
        r = client.get("/api/hub/search", params={"source": name, "q": "qa-sensitive-query"})
    assert r.status_code == 502
    assert "qa-" not in r.text and "items" not in r.json()
    assert "重试" in r.json()["detail"]


def test_reject_unknown_source(client):
    with patch("cosmicvllm.api.search_huggingface") as third_party:
        assert client.get("/api/hub/search?source=unrecognized").status_code == 400
        third_party.assert_not_called()


@pytest.mark.parametrize("name,empty", [
    ("github", {"items": []}),
    ("modelscope", {"Success": True, "Data": {"Model": {"Models": []}}}),
    ("huggingface", []),
])
@pytest.mark.parametrize("success", [True, False])
def test_empty_list_is_not_an_upstream_error(client, name, empty, success):
    body = empty if success else {"Success": False, "message": "qa-unauthorized"}
    with patch.object(hub, "open_url_resilient") as upstream, \
            patch.object(hub, "_hf_fetch_json_parallel", return_value=(body, "https://qa.invalid")):
        upstream.return_value.__enter__.return_value.read.return_value = json.dumps(body).encode()
        r = client.get("/api/hub/search", params={"source": name, "q": "empty"})
    if success:
        assert r.status_code == 200
        assert r.json()["items"] == []
    else:
        assert r.status_code == 502
        assert "qa-unauthorized" not in r.text


def test_github_failure_does_not_invent_results_or_licenses(client):
    with patch.object(hub, "open_url_resilient", side_effect=TimeoutError("qa-only")):
        r = client.get("/api/hub/search?source=github&q=gguf&page=2")
    assert r.status_code == 502 and "items" not in r.json()
    assert "qa-only" not in r.text

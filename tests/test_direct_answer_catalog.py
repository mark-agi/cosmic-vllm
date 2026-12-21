import json
from unittest.mock import patch

from fastapi.testclient import TestClient
import pytest

from cosmicvllm.api import create_app
from cosmicvllm.supervisor import RuntimeSupervisor

NAME = 'Qwen3.6-35B-A3B-UD-Q4_K_XL'


@pytest.mark.parametrize('model,slots,direct', [
    (NAME, [('standard', 'llama.cpp')], True),
    ('qwen/QWEN3.6-35B-A3B', [('standard', 'llama.cpp')], True),
    ('Qwen2.5-35B-A3B', [('standard', 'llama.cpp')], False),
    ('Qwen3.6-35B-A3Beta', [('standard', 'llama.cpp')], False),
    (NAME, [('standard', None)], False),
    (NAME, [('standard', 'MLX')], False),
    (NAME, [('cosmic_compress', 'llama.cpp')], False),
    (NAME, [('standard', 'llama.cpp'), ('cosmic_compress', 'Strata')], False),
    (NAME, [('standard', 'FreeToken'), ('standard', 'llama.cpp')], False),
    (NAME, [('standard', 'llama.cpp'), ('standard', 'llama.cpp')], True),
])
def test_catalog_direct_answer(tmp_path, model, slots, direct):
    (tmp_path / 'config.json').write_text(json.dumps({
        'api_key': '', 'api_keys': [], 'cosmic_account': {'logged_in': True},
    }))
    app = create_app(data_dir=tmp_path)
    client = TestClient(app, client=('127.0.0.1', 50103))
    ready = [dict(served_model_id=model, engine_id=engine, backend_name=name, slot_id=str(i))
             for i, (engine, name) in enumerate(slots)]
    ready.append(dict(served_model_id='other', engine_id='standard', backend_name='llama.cpp'))
    with patch.object(RuntimeSupervisor, 'ready_slots', return_value=ready):
        res = client.get('/v1/models')
    assert res.status_code == 200
    rows = res.json()['data']
    assert [m['id'] for m in rows] == [model, 'other']
    assert rows[0]['cosmic_direct_answer'] is direct
    assert rows[1]['cosmic_direct_answer'] is False
    assert rows[0]['owned_by'] == 'cosmicvllm:' + slots[0][0]
    assert 'backend_name' not in rows[0]

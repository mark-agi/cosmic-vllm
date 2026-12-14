import hashlib
import io
import json
import time
from copy import deepcopy
import pytest
from fastapi.testclient import TestClient
from cosmicvllm import api

HOST = 'https://cosmicagi.cn/downloads/'
DATA = b'fixture'
SHA = hashlib.sha256(DATA).hexdigest()
ENTRY = dict(url=HOST+'verified.exe', filename='verified.exe', sha256=SHA, kind='nsis', mirrors=[HOST+'mirror.exe'])

@pytest.fixture()
def scenario(tmp_path, monkeypatch):
    state = dict(asset=deepcopy(ENTRY), data=DATA, calls=[])
    monkeypatch.setenv('COSMICVLLM_EDITION','windows')
    monkeypatch.delenv('COSMICVLLM_UPDATE_URL',raising=False)
    def fake_open(request, timeout):
        url = request.full_url
        api._check_update_url(url)
        state['calls'].append(url)
        if url.endswith('.json'):
            if state.get('offline'): raise ConnectionError('offline')
            return io.BytesIO(json.dumps(dict(version='9.9.9',platforms={'win32-x64':state['asset']})).encode())
        response=io.BytesIO(state['data'])
        response.headers={'Content-Length':str(len(state['data']))}
        return response
    monkeypatch.setattr(api,'_open_update',fake_open)
    client=TestClient(api.create_app(data_dir=tmp_path), client=("127.0.0.1", 50000))
    state.update(client=client,root=tmp_path,request=dict(download_url=ENTRY['url'],filename=ENTRY['filename'],version='9.9.9',sha256=SHA,mirrors=ENTRY['mirrors']))
    return state

@pytest.mark.parametrize('url',[
    'http://cosmicagi.cn/downloads/a.exe','https://example.org/downloads/a.exe','https://user@cosmicagi.cn/downloads/a.exe',
    'https://cosmicagi.cn:8443/downloads/a.exe','https://cosmicagi.cn/downloads/../a.exe','https://cosmicagi.cn/random/a.exe',
    'https://cosmicagi.cn/downloads/dir%2fa.exe','https://cosmicagi.cn/downloads/a.exe#link','https://cosmicagi.cn/downloads/a.exe?q=1'
])
def test_reject_unknown_source(url):
    with pytest.raises(ValueError):api._check_update_url(url)

@pytest.mark.parametrize('change',[{'sha256':''},{'sha256':'0'*63},{'sha256':'x'*64},{'filename':'file.deb'},
    {'filename':'../bin.exe'},{'url':HOST+'asset.dmg'},{'mirrors':['http://cosmicagi.cn/downloads/old.exe']}])
def test_invalid_manifest(scenario,change):
    scenario['asset'].update(change)
    assert scenario['client'].get('/api/app/update-check').status_code==502
    assert scenario['client'].post('/api/app/update-download',json=scenario['request']).status_code==400
    assert not any(x.endswith('.exe') for x in scenario['calls'])

@pytest.mark.parametrize('change',[{'sha256':''},{'sha256':'e'*64},{'filename':'other.exe'},{'download_url':HOST+'other.exe'},
    {'mirrors':[]},{'version':'1.0.0'}])
def test_prevent_unapproved_download(scenario,change):
    client=scenario['client']
    assert client.get('/api/app/update-check').json()['has_update']
    assert client.post('/api/app/update-download',json={**scenario['request'],**change}).status_code==400
    assert not any(x.endswith('.exe') for x in scenario['calls'])

def test_offline_is_not_up_to_date(scenario):
    client=scenario['client']
    assert client.get('/api/app/update-check').json()['has_update']
    scenario['offline']=True
    info=client.get('/api/app/update-check').json()
    assert info['offline'] and '无法确认' in info['message']
    assert client.post('/api/app/update-download',json=scenario['request']).status_code==400

def test_redirect_is_rejected():
    with pytest.raises(ValueError):api._NoUpdateRedirect().redirect_request(None,None,302,'',{},HOST+'other.exe')

@pytest.mark.parametrize('changed',[True,False])
def test_redownload_and_final_hash(scenario,changed):
    client=scenario['client']
    p=scenario['root']/'updates'/'verified.exe'
    p.parent.mkdir(exist_ok=True)
    p.write_bytes(b'old')
    if changed:scenario['data']=b'not verified'
    assert client.get('/api/app/update-check').json()['has_update']
    assert client.post('/api/app/update-download',json=scenario['request']).status_code==200
    for _ in range(100):
        state=client.get('/api/app/update-status').json()
        if state['status']!='downloading':break
        time.sleep(0.01)
    assert state['status']==('error' if changed else 'ready')
    assert state['sha256_verified']==(not changed)
    assert state['sha256']==SHA
    assert p.read_bytes()==(b'old' if changed else DATA)
    assert not list(p.parent.glob('*.part'))

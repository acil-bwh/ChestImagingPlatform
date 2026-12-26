import functools
import hashlib
import http.server
import subprocess
import sys
import threading

import pytest

from cip_python.dcnn.logic import DeepLearningModelsManager

CONTENT = b'model' * 1000


@pytest.fixture
def manager(tmp_path, monkeypatch):
    """Manager with one small model in a local server"""
    pytest.importorskip('requests')
    server_folder = tmp_path / 'server'
    server_folder.mkdir()
    (server_folder / 'good.h5').write_bytes(CONTENT)
    (server_folder / 'cut.h5').write_bytes(CONTENT[:-1])
    sha256 = hashlib.sha256(CONTENT).hexdigest()
    monkeypatch.setattr(DeepLearningModelsManager, '_MODELS_',
                        {name: (name + '.h5', sha256) for name in ('good', 'cut', 'missing')})
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path / 'cache'))
    monkeypatch.setenv('NO_PROXY', '127.0.0.1')
    monkeypatch.delenv('CIP_DCNN_MODELS_PATH', raising=False)
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(server_folder))
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield DeepLearningModelsManager('http://127.0.0.1:%d/' % server.server_port)
    server.shutdown()
    server.server_close()


def test_download_once(manager, tmp_path):
    assert manager.find_model('good') is None
    path = manager.get_model('good')
    assert path == str(tmp_path / 'cache' / 'cip' / 'models' / 'good.h5')
    assert open(path, 'rb').read() == CONTENT
    (tmp_path / 'server' / 'good.h5').unlink()
    assert manager.get_model('good') == path


@pytest.mark.parametrize('key', ['cut', 'missing'])
def test_failed_download_leaves_no_file(manager, tmp_path, key):
    with pytest.raises(RuntimeError, match='CIP_DCNN_MODELS_PATH'):
        manager.get_model(key)
    assert list((tmp_path / 'cache' / 'cip' / 'models').iterdir()) == []


def test_models_folder(manager, tmp_path, monkeypatch):
    folder = tmp_path / 'mine'
    folder.mkdir()
    monkeypatch.setenv('CIP_DCNN_MODELS_PATH', str(folder))
    (folder / 'good.h5').write_bytes(CONTENT)
    assert manager.get_model('good') == str(folder / 'good.h5')
    (folder / 'good.h5').write_bytes(b'other')
    with pytest.raises(RuntimeError, match='damaged'):
        manager.get_model('good')


def test_unknown_model(manager):
    with pytest.raises(ValueError):
        manager.get_model('unknown')


def test_utils_without_git():
    code = "import sys; sys.modules['git'] = None; from cip_python.dcnn.logic import Utils; Utils.now()"
    subprocess.run([sys.executable, '-c', code], check=True)

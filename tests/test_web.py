import io
import time
import zipfile

import pytest

from mapforge import paths
from mapforge.web import create_app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("MAPFORGE_HOME", str(tmp_path))
    return create_app().test_client()


def finish(c, r):
    assert r.status_code == 200, r.json
    for _ in range(600):
        j = c.get(f"/api/job/{r.json['job']}").json
        if j["done"]:
            return j
        time.sleep(0.05)
    raise AssertionError("終わらない")


def test_whole_flow(client, wav):
    c = client
    s = finish(c, c.post("/api/song", data=wav().read_bytes(), headers={"X-Filename": "%E5%A4%9C.wav"}))[
        "result"
    ]
    assert s["title"] == "夜"
    url = f"/api/song/{s['id']}"
    assert c.get(f"{url}/osz").status_code == 400  # まだ譜面がない
    m = finish(c, c.post(f"{url}/make", json={"engine": "rule", "stars": [2.3, 3.5]}))["result"]
    assert len(m) == 2 and all(x["objects"] for x in m)
    n = finish(c, c.post(f"{url}/redo", json={"index": 1, "start": 10_000, "end": 20_000}))["result"]
    assert n["objects"] != m[1]["objects"]
    z = zipfile.ZipFile(io.BytesIO(c.get(f"{url}/osz").data))
    assert "audio.mp3" in z.namelist() and sum(x.endswith(".osu") for x in z.namelist()) == 2
    assert c.post(f"{url}/tempo", json={"bpm": 86, "offset": 400}).json["bpm"] == 86


def test_errors_are_readable(client):
    r = finish(client, client.post("/api/song", data=b"nope" * 99, headers={"X-Filename": "x.mp3"}))
    assert "読めない" in r["error"]
    assert client.post("/api/song/none/make", json={}).status_code == 404
    assert client.post("/api/style", data={"name": ""}).status_code == 400


def test_other_sites_cannot_call_it(client):
    assert client.get("/api/status", headers={"Host": "evil.example"}).status_code == 403
    assert client.post("/api/song", headers={"Origin": "http://evil.example"}).status_code == 403


def test_style_name_cannot_escape(client, tmp_path):
    client.post("/api/style", data={"name": "../../x"})
    assert not list(tmp_path.parent.glob("x.style.npz"))
    with pytest.raises(FileNotFoundError):
        paths.find_style("ない")

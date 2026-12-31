"""ブラウザの画面。自分のPCの中だけで動く (127.0.0.1)。"""

from __future__ import annotations

import io
import random
import shutil
import threading
import time
import traceback
import uuid
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from urllib.parse import unquote

import numpy as np
from flask import Flask, abort, jsonify, request, send_file

from . import ai, audio, check, generate, paths, style
from .cli import build_one, package
from .osufile import curve_path, safe_name

MAX_UPLOAD = 300 * 1024 * 1024


@dataclass
class Job:
    text: str = "順番を待っています"
    done: bool = False
    error: str = ""
    result: object = None


@dataclass
class Session:
    song: generate.Song
    mp3: Path
    results: list[generate.Result] = field(default_factory=list)
    engines: list[tuple[str, generate.Options]] = field(default_factory=list)


@lru_cache(4)
def _load_style(path: str, stamp: float) -> style.Style:
    return style.Style.load(Path(path))


def get_style(name: str) -> style.Style | None:
    if paths.default_missing(name):
        return None
    p = paths.find_style(safe_name(name))
    return _load_style(str(p), p.stat().st_mtime)


def style_names() -> list[str]:
    return sorted(p.name.removesuffix(".style.npz") for p in paths.styles().glob("*.style.npz"))


def song_json(sid: str, s: Session) -> dict:
    song = s.song
    n = 1200
    cut = np.linspace(0, len(song.features.loud), n + 1).astype(int)
    loud = 10 ** (song.features.loud / 20)
    wave = np.array([loud[a : max(a + 1, b)].max() for a, b in zip(cut[:-1], cut[1:], strict=True)])
    t = song.tempo
    return {
        "id": sid, "title": song.title, "artist": song.artist, "duration": song.features.duration * 1000,
        "bpm": round(t.bpm, 3), "offset": round(t.segments[0].time * 1000), "div": song.div,
        "segments": [[g.time * 1000, g.beat_length * 1000] for g in t.segments],
        "steady": t.steady, "kiai": [[a * 1000, b * 1000] for a, b in song.kiai],
        "wave": np.round(wave / (wave.max() + 1e-9), 3).tolist(),
    }  # fmt: skip


def map_json(r: generate.Result) -> dict:
    b = r.beatmap
    objs = []
    for o in b.objects:
        d = {"t": o.time, "x": o.x, "y": o.y, "e": o.end, "nc": o.new_combo, "h": o.hitsound}
        if o.kind == "slider":
            d |= {
                "p": [[round(x, 1), round(y, 1)] for x, y in curve_path(o, 8)],
                "s": o.slides,
                "eh": o.edge_sounds,
            }
        elif o.kind == "spinner":
            d["spin"] = True
        objs.append(d)
    return {
        "name": b.version, "stars": round(r.stars, 2), "target": r.target, "pp": round(check.max_pp(b)),
        "ar": b.ar, "od": b.od, "cs": b.cs, "issues": r.issues, "objects": objs,
        "borrowed": round(r.borrowed, 2),
    }  # fmt: skip


def number(v: object, lo: float, hi: float, name: str) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        abort(400, f"{name}は数字で入れてください")
    if not lo <= x <= hi:
        abort(400, f"{name}は {lo:g}〜{hi:g} の範囲で入れてください")
    return x


def create_app() -> Flask:
    app = Flask(__name__, static_folder="static", static_url_path="/static")
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD
    base = paths.home() / "ui"
    base.mkdir(parents=True, exist_ok=True)
    for old in base.iterdir():  # 1日以上前の作業ファイルだけ片付ける。同時に開いた別の画面は壊さない
        if time.time() - old.stat().st_mtime > 86400:
            shutil.rmtree(old, ignore_errors=True)
    root = base / uuid.uuid4().hex[:8]
    root.mkdir()
    sessions: dict[str, Session] = {}
    jobs: dict[str, Job] = {}
    pool = ThreadPoolExecutor(1)  # GPU とCPUを取り合わないよう1つずつ

    def start(fn) -> dict:
        jid, job = uuid.uuid4().hex, Job()
        jobs[jid] = job

        def run() -> None:
            try:
                job.result = fn(job)
            except (RuntimeError, ValueError, FileNotFoundError) as e:
                job.error = str(e)
            except Exception as e:
                traceback.print_exc()
                job.error = f"予期しないエラーです: {type(e).__name__}: {e}"
            job.done = True

        pool.submit(run)
        return {"job": jid}

    def session(sid: str) -> Session:
        return sessions.get(sid) or abort(404, "曲が見つかりません。もう一度読み込んでください")

    @app.before_request
    def local_only():
        """他のサイトからこの画面のAPIを叩かれないようにする。"""
        if request.host.split(":")[0] not in ("127.0.0.1", "localhost"):
            abort(403)
        origin = request.headers.get("Origin")
        if origin and origin.split("://")[-1] != request.host:
            abort(403)

    @app.errorhandler(400)
    @app.errorhandler(404)
    @app.errorhandler(413)
    def oops(e):
        text = "ファイルが大きすぎます（300MBまで）" if e.code == 413 else e.description
        return jsonify(error=text), e.code

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/api/status")
    def status():
        return jsonify(ai=ai.ready(), styles=style_names())

    @app.get("/api/job/<jid>")
    def job(jid: str):
        j = jobs.get(jid) or abort(404, "処理が見つかりません")
        return jsonify(text=j.text, done=j.done, error=j.error, result=j.result if j.done else None)

    @app.post("/api/song")
    def upload():
        name = safe_name(Path(unquote(request.headers.get("X-Filename", "song"))).name)
        sid = uuid.uuid4().hex
        d = root / sid
        d.mkdir()
        src = d / f"source{Path(name).suffix[:8]}"
        src.write_bytes(request.get_data())

        def work(j: Job):
            j.text = "曲を聴いて、BPMと拍を調べています"
            song = generate.analyze(src)
            if song.title == src.stem:
                song.title = Path(name).stem
            s = Session(song, audio.to_mp3(src, d / "audio.mp3"))
            sessions[sid] = s
            return song_json(sid, s)

        return jsonify(start(work))

    @app.get("/api/song/<sid>/audio")
    def get_audio(sid: str):
        return send_file(session(sid).mp3.resolve(), mimetype="audio/mpeg")

    @app.post("/api/song/<sid>/tempo")
    def tempo(sid: str):
        s, q = session(sid), request.get_json()
        bpm = number(q.get("bpm"), 30, 400, "BPM") if q.get("bpm") is not None else None
        off = number(q.get("offset"), -5000, 1e7, "1拍目") if q.get("offset") is not None else None
        div = q.get("div") if q.get("div") in (3, 4) else None
        s.song = s.song.with_tempo(bpm, off, div)
        return jsonify(song_json(sid, s))

    @app.post("/api/song/<sid>/make")
    def make(sid: str):
        s, q = session(sid), request.get_json()
        engine = q.get("engine") if q.get("engine") in ("rule", "style", "ai") else "style"
        stars = [number(x, 1, 9, "★") for x in (q.get("stars") or [])][:8]
        if not stars:
            abort(400, "難易度を1つ以上選んでください")
        density = number(q.get("density", 1), 0.5, 1.6, "ノーツの量")
        s.song.title = str(q.get("title") or s.song.title)[:200]
        s.song.artist = str(q.get("artist") or s.song.artist)[:200]
        name = str(q.get("style") or "default")

        def work(j: Job):
            st = get_style(name) if engine == "style" else None
            opt = generate.Options(engine=engine, style=st, seed=random.randrange(1 << 30), density=density)
            out = []
            for i, x in enumerate(sorted(stars)):
                head = f"★{x:g} を作っています（{i + 1}/{len(stars)}）"
                j.text = head

                def log(t: str, head: str = head) -> None:
                    j.text = f"{head} {t}"

                out.append(build_one(s.song, x, engine, opt, log))
            s.results, s.engines = out, [(engine, opt)] * len(out)
            return [map_json(r) for r in out]

        return jsonify(start(work))

    @app.post("/api/song/<sid>/redo")
    def redo(sid: str):
        s, q = session(sid), request.get_json()
        i = int(number(q.get("index"), 0, max(0, len(s.results) - 1), "難易度"))
        if not s.results:
            abort(400, "先に譜面を作ってください")
        end = s.song.features.duration * 1000
        a, b = number(q.get("start"), 0, end, "開始"), number(q.get("end"), 0, end + 1, "終了")
        if b - a < 500:
            abort(400, "0.5秒以上の範囲を選んでください")

        def work(j: Job):
            j.text = "選んだ範囲を作り直しています"
            engine, opt = s.engines[i]
            old, seed = s.results[i], random.randrange(1 << 30)
            if engine == "ai":
                new = ai.make_map(
                    s.song,
                    old.target,
                    seed,
                    lambda t: setattr(j, "text", t),
                    retry=False,
                    start_ms=a,
                    end_ms=b,
                )
            else:
                new = generate.make_map(s.song, old.target, generate.replace(opt, seed=seed))
            s.results[i] = generate.splice(s.song, old, new, a, b)
            return map_json(s.results[i])

        return jsonify(start(work))

    @app.get("/api/song/<sid>/osz")
    def osz(sid: str):
        s = session(sid)
        if not s.results:
            abort(400, "先に譜面を作ってください")
        p = package(s.song, s.results, root / sid)
        return send_file(io.BytesIO(p.read_bytes()), "application/octet-stream", True, p.name)

    @app.post("/api/style")
    def learn():
        name = safe_name(request.form.get("name", ""))
        files = request.files.getlist("files")
        if not request.form.get("name", "").strip() or name == "default":
            abort(400, "手本の名前を入れてください（default 以外）")
        d = root / f"style-{uuid.uuid4().hex}"
        d.mkdir()
        for k, f in enumerate(files):
            ext = Path(f.filename or "").suffix.lower()
            if ext in (".osz", ".osu"):
                f.save(d / f"{k}{ext}")

        def work(j: Job):
            j.text = "譜面の形を覚えています"
            try:
                maps = style.collect([d])
                made = style.build((check.stars(m), m) for m in maps)
                made.save(paths.styles() / f"{name}.style.npz")
            finally:
                shutil.rmtree(d, ignore_errors=True)
            return {"name": name, "maps": len(made.slider_ratio), "styles": style_names()}

        return jsonify(start(work))

    return app


def serve(port: int = 7270, open_browser: bool = True) -> None:
    app = create_app()
    url = f"http://127.0.0.1:{port}/"
    print(f"{url} で開いています（終了は Ctrl+C）")
    if open_browser:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    app.run("127.0.0.1", port, threaded=True)


__all__ = ["create_app", "serve"]

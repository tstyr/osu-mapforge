import numpy as np
import pytest

from mapforge import check, rhythm
from mapforge.generate import Options, make_map, splice
from mapforge.osufile import parse
from mapforge.style import Style, build


@pytest.fixture(scope="module")
def style(song):
    """配布できる手本はないので、ルール版の譜面から小さな手本を作る。"""
    maps = [make_map(song, x, Options("rule", seed=k)).beatmap for k in (1, 2) for x in (2.2, 3.4, 4.5)]
    return build((check.stars(m), parse(m.dumps())) for m in maps)


@pytest.mark.parametrize("engine", ["rule", "style"])
@pytest.mark.parametrize("target", [1.8, 3.0, 4.5])
def test_map_is_playable_and_near_target(song, style, engine, target):
    r = make_map(song, target, Options(engine, style))
    assert r.issues == []
    assert r.stars == pytest.approx(target, abs=0.3)
    again = parse(r.beatmap.dumps())  # ファイルにしても同じ結果か
    assert check.problems(again, song.features.duration * 1000) == []
    assert check.stars(again) == pytest.approx(r.stars, abs=0.01)


def test_notes_follow_the_drums(song):
    """合成曲の打点は1拍と半拍だけ。ノーツもそこに集まるはず。"""
    r = make_map(song, 3.4, Options("rule"))
    b = song.tempo.segments[0]
    t = np.array([o.time for o in r.beatmap.objects]) / 1000
    half = b.beat_length / 2
    off = np.abs((t - b.time + half / 2) % half - half / 2)
    assert (off < 0.01).mean() > 0.9


def test_style_engine_works_without_a_style(song):
    r = make_map(song, 3.4, Options("style", None))
    assert r.issues == [] and r.borrowed == 0


def test_same_seed_same_map_and_seed_changes_it(song, style):
    a, b, c = (make_map(song, 3.4, Options("style", style, seed=s)).beatmap.dumps() for s in (5, 5, 6))
    assert a == b != c


def test_splice_only_touches_the_range(song, style):
    a, b = (make_map(song, 3.4, Options("style", style, seed=s)) for s in (1, 2))
    r = splice(song, a, b, 20_000, 30_000)
    key = lambda m, inside: [
        (o.time, o.x, o.y) for o in m.beatmap.objects if (o.end >= 20_000 and o.time <= 30_000) == inside
    ]  # noqa: E731
    assert key(r, False) == key(a, False)
    assert key(r, True) != key(a, True)
    assert r.issues == []


def test_style_uses_borrowed_shapes_and_survives_saving(song, style, tmp_path):
    style.save(tmp_path / "x.style.npz")
    s = Style.load(tmp_path / "x.style.npz")
    # 手本が6譜面だけなので、合う形が無くルールで補う所も多い
    assert make_map(song, 3.4, Options("style", s)).borrowed > 0.2


def test_label_keeps_chosen_hits(song):
    g = rhythm.make_grid(song.tempo, 0, song.end)
    m = rhythm.Listener(song.features, g, 4.0)
    hits = m.choose(200)
    lab = m.label(hits, np.random.default_rng(0))
    assert (rhythm.is_hit(lab) == hits).all()
    # スライダーは必ず閉じる
    assert (lab == rhythm.HEAD).sum() == (lab == rhythm.TAIL).sum()

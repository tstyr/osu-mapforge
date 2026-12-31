import math
import zipfile

import pytest

from mapforge import check
from mapforge.osufile import (
    Beatmap,
    HitObject,
    TimingPoint,
    curve_path,
    fit_inside,
    parse,
    read_osz,
    write_osz,
)


def sample() -> Beatmap:
    bm = Beatmap(
        title="夜に", artist="誰か", timing=[TimingPoint(100, 500), TimingPoint(2100, -50, uninherited=False)]
    )
    bm.objects = [
        HitObject(100, 100, 100, new_combo=True),
        HitObject(
            600,
            200,
            100,
            "slider",
            end_time=1100,
            curve="L",
            points=[(340, 100)],
            length=140,
            edge_sounds=[0, 8],
        ),
        HitObject(
            2100, 100, 200, "slider", end_time=2350, curve="P", points=[(170, 150), (240, 200)], length=140
        ),
    ]
    return bm


def test_roundtrip_keeps_everything():
    a = sample()
    b = parse(a.dumps())
    assert (b.title, b.artist) == ("夜に", "誰か")
    assert [(o.time, o.x, o.y, o.kind, o.points, o.end_time) for o in a.objects] == [
        (o.time, o.x, o.y, o.kind, o.points, o.end_time) for o in b.objects
    ]
    assert b.objects[1].edge_sounds == [0, 8]


def test_sv_changes_slider_duration():
    b = parse(sample().dumps())
    assert b.slider_duration(b.objects[1]) == pytest.approx(500)
    assert b.slider_duration(b.objects[2]) == pytest.approx(250)


@pytest.mark.parametrize(
    "curve,points",
    [("L", [(300, 100)]), ("P", [(150, 40), (200, 100)]), ("B", [(150, 40), (200, 160), (300, 100)])],
)
def test_curve_path_has_requested_length(curve, points):
    p = curve_path(HitObject(0, 100, 100, "slider", curve=curve, points=points, length=95), 2)
    assert sum(math.dist(a, b) for a, b in zip(p, p[1:])) == pytest.approx(95, abs=1)


def test_checker_accepts_good_and_catches_bad():
    good = parse(sample().dumps())
    assert check.problems(good, 60_000) == []
    for change, word in (
        (lambda b: setattr(b.objects[0], "x", 600), "画面外"),
        (lambda b: setattr(b.objects[0], "time", 131), "拍に乗っていない"),
        (lambda b: setattr(b.objects[1], "length", 300), "スライダーの長さ"),
        (lambda b: setattr(b.objects[2], "time", 1000), "重なる"),
        (lambda b: b.objects.clear(), "ノーツがありません"),
    ):
        b = parse(sample().dumps())
        change(b)
        assert any(word in p for p in check.problems(b, 60_000)), word
    assert any("終わった後" in p for p in check.problems(good, 2200))


def test_fit_inside_moves_slider_back():
    o = HitObject(0, 480, 370, "slider", curve="L", points=[(540, 420)], length=70)
    fit_inside(o)
    assert all(-0.01 <= x <= 512.01 and -0.01 <= y <= 384.01 for x, y in curve_path(o))


def test_osz_roundtrip(tmp_path):
    audio = tmp_path / "a.mp3"
    audio.write_bytes(b"x")
    p = write_osz(tmp_path / "m.osz", [sample()], {"audio.mp3": audio})
    assert read_osz(p)[0].title == "夜に"
    assert all(n.isascii() for n in zipfile.ZipFile(p).namelist())

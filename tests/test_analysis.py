import pytest

from mapforge.generate import analyze


def error_ms(found: float, true: float, beat: float) -> float:
    """拍の何本目かは問わず、位置のずれだけを見る。"""
    return ((found - true + beat / 2) % beat - beat / 2) * 1000


@pytest.mark.parametrize("bpm,offset", [(128, 0.25), (172, 0.4), (199.5, 0.61)])
def test_tempo_and_phase(wav, bpm, offset):
    s = analyze(wav(f"t{bpm}", bpm, offset, 40))
    assert s.tempo.bpm == pytest.approx(bpm, abs=0.03)
    # 合成音は立ち上がりが鋭いので、実際の曲向けの補正 (約25ms) がそのまま差になる。
    # 補正が二重に入ると 50ms を超えるため、ここで検出できる
    assert -45 < error_ms(s.tempo.segments[0].time, offset, 60 / bpm) < 0


def test_manual_values_win(song):
    s = song.with_tempo(86, 1234)
    assert (s.tempo.bpm, round(s.tempo.segments[0].time * 1000)) == (86, 1234)


def test_triplets(wav):
    assert analyze(wav("tri", 120, 0.3, 40, triple=True)).div == 3


def test_tempo_change(wav, tmp_path):
    import numpy as np
    import soundfile as sf

    a, r = sf.read(wav("first", 120, 0.3, 40))
    b, _ = sf.read(wav("second", 165, 0.3, 40))
    sf.write(tmp_path / "x.wav", np.concatenate([a[: 38 * r], b]), r)
    t = analyze(tmp_path / "x.wav").tempo
    assert len(t.segments) > 1
    # 半分・倍の速さで捉えても譜面は成り立つので、オクターブ違いは許す
    for found, true in ((t.segments[0].bpm, 120), (t.segments[-1].bpm, 165)):
        assert min(abs(found * k - true) for k in (0.5, 1, 2)) < 2


def test_silence_is_rejected(tmp_path):
    import numpy as np
    import soundfile as sf

    sf.write(tmp_path / "s.wav", np.zeros(44100 * 2), 44100)
    with pytest.raises(ValueError, match="短すぎ"):
        analyze(tmp_path / "s.wav")

# osu-mapforge

好きな曲を入れると、osu! の譜面 (`.osz`) を作るツールです。BPMと拍を自動で調べ、曲に合うリズムでノーツを置き、目標の★に合わせます。すべて自分のPCの中で動きます。

## 使い方

```powershell
winget install astral-sh.uv      # 初回だけ
uv sync
uv run mapforge ui               # ブラウザで画面が開く
```

1. 曲を画面に落とす（mp3 / ogg / wav / flac / m4a など）
2. 「拍の音を鳴らす」で、拍が曲と合っているか聴く。ずれていたら `÷2` `×2` `裏拍へ` `±5` で直す
3. 作り方と★を選んで「譜面を作る」
4. 気に入らない所は、下の帯をドラッグして「選んだ範囲を作り直す」
5. 「.osz を保存」して、osu! で開く

**2 がいちばん大事です。** 拍がずれていると、どの作り方でも遊びにくい譜面になります。

コマンドでも使えます。

```powershell
uv run mapforge make 曲.mp3 --stars 2.3 3.5 5
uv run mapforge make 曲.mp3 --engine ai --stars 4.5 -v
uv run mapforge make 曲.mp3 --bpm 174 --offset 1234
```

## 3つの作り方

| | 仕組み | 必要なもの | 時間の目安 |
|---|---|---|---|
| **A ルール** `rule` | 打点の強さと拍の重みで位置を選び、三角・四角・往復などの図形で配置 | なし | 数秒 |
| **B 手本** `style`（標準） | 実譜面で学習した小型モデルが叩く位置を選び、人が作った譜面から同じリズムの形を探してつなぐ | 手本 | 数秒 |
| **C AI** `ai` | 公開モデル [Mapperatorinator](https://github.com/OliBomby/Mapperatorinator) V32 が全体を作る | NVIDIA GPU 推奨、約7GB | GTX 1070 で3分44秒の曲が約3分 |

### 手本を作る（B）

手本は他の人の譜面の形を含むため、リポジトリには入っていません。無くても B は動きますが、配置はルールで補います。どちらかで用意してください。

```powershell
# 好きな譜面から（画面の「増やす」からもできる）
uv run mapforge learn "C:\...\osu!\Songs\好きな譜面" --name mystyle

# いろいろな作者の譜面 約1,700枚から標準の手本を作る（約1GBを取得）
uv run python scripts/fetch_reference.py
uv run python scripts/build_style.py
```

### AIを使えるようにする（C）

```powershell
uv run mapforge ai-setup
```

本体とは別の環境に入ります。PyTorch は GTX 10 シリーズでも動く CUDA 12.6 版です。

## 精度

`scripts/evaluate.py` で、実際の譜面 411 曲と比べた結果です。

| 項目 | 結果 |
|---|---|
| 曲だけを渡したとき、叩く位置が人の譜面と一致する度合い（B、F1、±20ms、40曲） | ★2.2 で 0.53、★3.5 で 0.64、★5 で 0.71、★6.2 で 0.77 |
| 同じく、拍とノーツ数は正解を渡して位置選びだけを比べた場合（83曲） | B 0.69 / A 0.60 / 拍だけで選ぶ 0.57 |
| 参考: 作者も譜面セットも違い、★が近い人の譜面同士（23曲172組、±12ms） | 平均 0.59、中央 0.71 |
| 目標の★とのずれ（B、160譜面） | 中央 0.04、9割が 0.14 以内 |
| BPMと表拍の両方が正しい曲（テンポ一定、判定器の学習に使っていない曲） | 83〜87% |
| 途中でテンポが変わる曲で、拍が合う割合 | 約 49% |
| 拍の位置のずれ（拍が合った曲） | 中央 2ms、9割が ±12ms 以内 |

リズムの比較は、リズムモデルの学習に使っていない曲で行っています。

外れの多くは「BPMが倍・半分」か「表と裏が逆」で、画面のボタン1つで直せます。テンポが途中で変わる曲は、BPMを手で入れて一定として扱うか、osu! のエディタで赤線を直してください。

一致度は「人の譜面と同じ場所を叩くか」だけを見た数字で、面白さを測ったものではありません。

## 知っておくこと

- できた譜面を遊んでも公式の pp は入りません。画面の pp は「もし対象だったら」の計算値です。
- 公開するときは、自動生成したことを書いてください（タグには自動で入ります）。曲の権利にも注意してください。
- スピナー、1/6・1/8 の細かいリズム、4拍子以外の小節は作りません（AIを除く）。
- osu!standard 専用です。

## 中身

```
src/mapforge/
  analysis.py    打点、BPM、拍、小節の頭
  rhythm.py      どこを叩くか（A: ルール / B: 学習モデル）
  placement.py   どこに置くか（A: 図形 / B: 手本の形をつなぐ）
  style.py       手本
  generate.py    全体の流れと★合わせ
  ai.py          C の呼び出し
  check.py       できた譜面の検査（画面外、重なり、拍ずれ、長さ）
  web.py static/ 画面
scripts/         参考譜面の取得、学習、評価
```

`data/rhythm.npz` は、公開データセット [project-riz/osu-beatmaps](https://huggingface.co/datasets/project-riz/osu-beatmaps)（研究目的、osu! 利用規約）の一部で学習した重みです。譜面や音源そのものは含みません。

リズムモデルを学習し直すとき:

```powershell
uv run python scripts/prepare_rhythm.py
.local\venv-ai\Scripts\python scripts/train_rhythm.py   # PyTorch が要るので AI 用の環境で
uv run python scripts/evaluate.py rhythm
```

テスト: `uv run pytest -n 4`

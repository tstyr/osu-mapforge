# osu-mapforge

好きな曲を入れると、osu! と osu!mania の譜面 (`.osz`) を作るツールです。BPMと拍を自動で調べ、曲に合うリズムでノーツを置き、目標の★に合わせます。すべて自分のPCの中で動きます。

- Rust 製の exe 1つ（約17MB）。Python も ffmpeg も要りません（動画を書き出すときだけ、専用の道具を自動で取得します）
- AIは DirectX 12 対応のGPUなら NVIDIA / AMD / Intel を問わず動く作りです（[確認状況](#gpuの確認状況)）

## 使い方

[Releases](https://github.com/tstyr/osu-mapforge/releases/latest) から `mapforge-windows-x64.zip` を落として展開し、`mapforge.exe` をダブルクリックすると、ブラウザに画面が開きます。署名のない exe なので、Windows の警告が出たら「詳細情報」→「実行」を押してください。

1. 曲を画面に落とす（mp3 / ogg / wav / flac / m4a / opus、30分まで）
2. 「拍の音を鳴らす」で、拍が曲と合っているか聴く。ずれていたら `÷2` `×2` `裏拍へ` `±5` で直す
3. 作り方と★を選んで「譜面を作る」。作り方を変えて「追加する」と、1つのセットに混ぜられます。いらない難易度は左下の × で消せます
4. 気に入らない所は、下の帯をドラッグして「選んだ範囲を作り直す」
5. 「.osz を保存」して、osu! で開く。曲名とアーティスト名は、保存する直前まで直せます。「譜面の作者」には、osu! にログインしている名前が入ります。変えると、次からどの曲にもその名前を使います
6. 「オートの動画を保存」で、選んでいる難易度をオートで遊ぶ動画（720p、60fps）も作れます（osu! の譜面だけ）

曲と譜面は自動で残り、次に起動したときに「前の続き」から開けます。同じ曲を入れ直しても続きになります。AIの譜面は1つできるたびに残すので、途中で閉じても消えません。

**2 がいちばん大事です。** 拍がずれていると、どの作り方でも遊びにくい譜面になります。

コマンドでも使えます。

```powershell
mapforge make 曲.mp3 --stars 2.3 3.5 5
mapforge make 曲.mp3 --engine ai --stars 4.5
mapforge make 曲.mp3 --keys 4 --stars 2.3 3.5
mapforge make 曲.mp3 --stars 2.3 3.5 --also 4 7   # osu! の譜面と一緒に 4K と 7K も
mapforge make 曲.mp3 --bpm 174 --offset 1234
mapforge make 曲.mp3 --title-ascii "My Song" --background 絵.png --creator 自分の名前
mapforge video 譜面.osz Insane --skin スキン.osk
```

### 英字の名前と背景

osu! の譜面には英字の曲名欄もあるので、日本語の曲名は読みをローマ字にして入れます。漢字の読みは Windows の機能で付けていて、間違うことがあります（例: 紅蓮華 → Beni Renge）。読めない字があるときは空欄にします。画面の「英字の名前と背景」で直してください。

背景は、曲に埋め込まれた画像があればそれを使います。同じ所で好きな画像に変えたり、外したりできます。

### osu!mania

「作り方」の上で osu!mania に切り替えると、4〜10鍵の譜面を作れます。osu! の譜面と同じセットに混ぜられます。

osu! の譜面を作るときに「osu!mania も作る」の 4K・7K にチェックを付けると、選んだ難易度ごとにその鍵数の譜面も続けて作ります。作り方がAIなら 4K・7K もAIで、それ以外はルールで作ります（osu!mania 用のAIを入れるまでは、AIを選んでいてもルールです）。

- 作り方はルールとAIの2つです。手本は osu! の譜面専用です
- AIは osu!mania 用のモデルを使うので、最初の1回だけ、さらに約0.9GBのダウンロードが必要です（コマンドなら `mapforge ai-setup --mania`）
- 「長押しの量」で長押しの割合を選べます（コマンドなら `--holds 0.3`）。AIには希望として伝えるだけで、その通りになるとは限りません
- osu!mania の譜面を作った曲は、v0.3.0 以前の mapforge では開けません。「×で消すと作り直せます」と出ますが、消さずに新しい版で開いてください
- 動画にはできません。使っている danser が osu!mania に対応していないためです

まだ始めたばかりの機能で、人の譜面とは比べていません。確かめたのは、★が狙いにどれだけ合うか、ノーツが拍に乗っているか、同じ鍵のノーツが重ならないかです。遊んで楽しいかは分かっていません。

### オートの動画

最初の1回だけ、[danser-go](https://github.com/Wieku/danser-go)（約35MB、ffmpeg 入り）を公式の配布元から取得します。

- スキンは、画面で `.osk` を選ぶと次からもそれを使います（コマンドなら `--skin スキン.osk`）
- 画質を保ったまま小さくなるよう、圧縮はGPUではなくCPU（H.264、libx264）で行います。i7-6700 で、3分の曲に1〜2分、30MBほどです

## 3つの作り方

| | 仕組み | 必要なもの | 時間の目安 |
|---|---|---|---|
| **A ルール** `rule` | 打点の強さと拍の重みで位置を選び、三角・四角・往復などの図形で配置 | なし | 1秒未満 |
| **B 手本** `style`（標準） | 実譜面で学習した小型モデルが叩く位置を選び、人が作った譜面から同じリズムの形を探してつなぐ | 手本 | 1秒未満 |
| **C AI** `ai` | 公開モデル [Mapperatorinator](https://github.com/OliBomby/Mapperatorinator) V32 が全体を作る | 約0.9GBのダウンロード | GTX 1070 で曲の長さの0.6〜2倍（3分44秒の曲で3分） |

### 手本を作る（B）

手本は他の人の譜面の形を含むため、配布物には入っていません。無くても B は動きますが、配置はルールで補います。

- 画面の「増やす」から `.osz` / `.osu` を選ぶ。osu! (stable / lazer) が入っていれば「osu! の譜面から覚える」1つで済みます
- コマンドなら `mapforge learn`（入っている osu! の譜面から）、または `mapforge learn "C:\...\好きな譜面" --name mystyle`

### AIを使えるようにする（C）

画面で「AI」を選んで「AIを使えるようにする」を押すか、`mapforge ai-setup` を実行します。途中で止めても続きから再開します。

- GPUは専用メモリが最も多いものを自動で選びます。変えるときは `mapforge gpus` で番号を見て `mapforge ui --gpu 1`
- 始める前に決まった計算をさせ、答えが正しいかを確かめます。`mapforge ai-test` で、正しく動くかと速さをいつでも確認できます
- GPUのメモリは最大で約 3.7GB 使います。2分使わなければ空けます
- GPUで動かせないとき、答えが正しくないとき、途中で計算に失敗したときは、自動でCPUに切り替えます（かなり遅くなります。`--gpu` で番号を指定したときは切り替えません）
- `onnxruntime.dll` を読み込めないと出たら、[Visual C++ 再頒布可能パッケージ](https://aka.ms/vs/17/release/vc_redist.x64.exe) を入れてください

### GPUの確認状況

| | |
|---|---|
| NVIDIA GTX 1070 | 動作確認済み。元の PyTorch 版と同じ入力で、得点と選ぶ単語が一致 |
| CPU (i7-6700) | 動作確認済み。60秒の曲で約5分 |
| **AMD / Intel** | **実機では未確認**。同じ DirectML 経由で、メーカー専用の機能は使っていません |

## 精度

`cargo run --release --example corpus` で、実際の譜面 411 曲と比べた結果です。

| 項目 | 結果 |
|---|---|
| 拍とノーツ数は正解を渡し、叩く位置選びだけを比べた一致度（F1、学習に使っていない83曲） | B 0.68 / A 0.59 / 拍だけで選ぶ 0.57 |
| 参考: 作者も譜面セットも違い、★が近い人の譜面同士（旧版で測定） | 平均 0.59、中央 0.71 |
| 目標の★とのずれ（A・B、144譜面） | 中央 0.03〜0.06、9割が 0.31 以内 |
| BPMと表拍の両方が正しい曲 | 86% |
| 　倍・半分・裏拍の違いを許した場合（画面のボタン1つで直せる） | 96% |
| 途中でテンポが変わる曲で、拍が合う割合 | 約 49% |
| 拍の位置のずれ（拍が合った曲） | 中央 2ms |

C（AI）の★は A・B ほど正確には合わず、同じ曲でも作るたびに変わります。65秒に切った4曲で5つの難易度を3回ずつ作ると、ずれは平均 0.24、最大 0.89 でした。「★が狙いに近くなるまで作り直す」（コマンドは `--careful`）を付けると、同じ条件の20譜面で平均 0.27 が 0.12 になり、すべて 0.3 以内に収まりました。時間は平均1.5倍、最大で4回分です。26秒ほどの短い曲ではそこまで合わず、最大 0.59 ずれました。0.7 を超えて外れたときは画面に注意が出ます。★6 前後が上限の目安です。

同じ曲で続けて難易度を作るときは、前の難易度の結果を参考にするので、2つ目からは速くなります（書く単語の数でおよそ半分）。曲の前後や途中の無音には、AIがノーツを置いても取り除きます。

osu!mania の★は、ルールだと5曲・4鍵と7鍵・5つの難易度の50譜面中47枚が狙いの 0.15 以内でした。残りは4鍵の ★5.8 で、5曲中3曲が ★5 前後で頭打ちになりました（画面に注意が出ます）。AIだと、65秒に切った3曲・4鍵と7鍵・3つの難易度の18譜面で、ずれは平均 0.33、最大 0.94 でした。測ったのは ★2.3〜4.7 です。遅い曲（110BPM）の4鍵で ★5.8 を頼むと ★4.1 で止まりました。★3.4 の依頼では高めに出やすく、気になるときは「★が狙いに近くなるまで作り直す」を使ってください。

テンポが途中で変わる曲は、BPMを手で入れて一定として扱うか、osu! のエディタで赤線を直してください。一致度は「人の譜面と同じ場所を叩くか」だけを見た数字で、面白さを測ったものではありません。

## 知っておくこと

- できた譜面を遊んでも公式の pp は入りません。画面の pp は「もし対象だったら」の計算値です。
- 公開するときは、説明欄に自動生成したことを書いてください（難易度名とタグには入りません）。作者名が osu! のユーザー名と違うと投稿できません。投稿用の番号（BeatmapSetID）は、投稿するときに osu! が自動で付けます。osu! の規約では、生成ツールで作った譜面は Ranked にできません。曲の権利にも注意してください。
- スピナー、1/6・1/8 の細かいリズム、4拍子以外の小節は作りません（AIを除く）。
- 対応しているのは osu! (standard) と osu!mania です。taiko と catch は作れません。
- 読み込んだ曲の写しと作った譜面は `%LOCALAPPDATA%\mapforge\songs` に残ります。画面の「前の続き」の × で、曲ごと消せます。譜面を作らなかった曲は、新しい5曲だけ残します。

## 開発

```powershell
cargo build --release      # target/release/mapforge.exe
cargo test
uv run scripts/licenses.py THIRD-PARTY.txt   # 配布物に入れるライセンス文
```

開発中（`target/` の下で動かしたとき）は、AIモデルや手本をリポジトリの `.local/` に置きます。配布した exe では `%LOCALAPPDATA%\mapforge` です。環境変数 `MAPFORGE_HOME` で変えられます。

```
src/
  audio.rs       音声の読み込みと変換
  analysis.rs    打点、BPM、拍、小節の頭
  rhythm.rs      どこを叩くか（A: ルール / B: 学習モデル）
  placement.rs   どこに置くか（A: 図形 / B: 手本の形をつなぐ）
  style.rs       手本
  generate.rs    A・B の流れと★合わせ
  mania.rs       osu!mania の譜面をルールで作る
  ai/            C: 導入、GPU選び、モデル実行、生成ループ、譜面への組み立て
  check.rs       できた譜面の検査（画面外、重なり、拍ずれ、長さ）
  project.rs     1曲ぶんの作業と .osz へのまとめ
  store.rs       曲と譜面を手元に残す
  roman.rs       曲名のローマ字化
  background.rs  背景画像
  video.rs       オートの動画（danser を動かす）
  web.rs         画面のサーバー（画面そのものは assets/ui/）
examples/        評価と、AI部分の確認
scripts/         参考譜面の取得、学習、AIモデルの ONNX への書き出し（ここだけ Python）
```

リズムモデルを学習し直すとき:

```powershell
uv run scripts/fetch_reference.py                         # 約1GB
cargo run --release --example corpus -- style             # 標準の手本
cargo run --release --example corpus -- train-data
uv run scripts/train_rhythm.py                            # data/rhythm.npz
cargo run --release --example corpus -- rhythm
```

## 使っているもの

- `data/rhythm.npz` は、公開データセット [project-riz/osu-beatmaps](https://huggingface.co/datasets/project-riz/osu-beatmaps)（研究目的、osu! 利用規約）の一部で学習した重みです。譜面や音源そのものは含みません。
- AIモデル: [Mapperatorinator](https://github.com/OliBomby/Mapperatorinator)（OliBomby、MIT）。重みは導入時に [Hugging Face](https://huggingface.co/OliBomby/Mapperatorinator-v32) から取得し、手元で変換します。`src/ai/` のトークン処理と後処理は、同プロジェクトの処理を Rust に移したものです（[ライセンス](assets/ai/LICENSE.Mapperatorinator)）。
- 実行環境: ONNX Runtime（MIT）と DirectML。導入時に公式の配布物から取得します。
- 動画: [danser-go](https://github.com/Wieku/danser-go)（Wieku、GPL-3.0）。mapforge には含めず、使うときに公式の配布物を取得して、別のプログラムとして動かします。同梱の ffmpeg は GPLv3、音声ライブラリ BASS は非商用に限り無料、スキンは Haskorion の Redd Glass HD が元です。

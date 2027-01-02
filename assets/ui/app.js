"use strict";
const $ = (id) => document.getElementById(id);
const COLORS = ["#ff8caa", "#78c8ff", "#ffd76e", "#96ebaa"];
// 足すときに入れる★と、★ごとの色
const PRESETS = [1.7, 2.3, 3.4, 4.7, 5.8];
const tint = (x) => x < 2 ? "#96ebaa" : x < 2.7 ? "#78c8ff" : x < 4 ? "#ffd76e" : x < 5.3 ? "#ff8caa" : "#c9a4ff";
const MODES = [["osu", "osu!"], ["taiko", "taiko"], ["catch", "catch"], ...[4, 5, 6, 7, 8, 9, 10].map((k) => [`${k}k`, `mania ${k}K`])];
const modeName = (m) => MODES.find((x) => x[0] === m)[1];
const isMania = (m) => /^\d+k$/.test(m);
const rulesOf = (m) => isMania(m) ? "mania" : m; // どのAIを使うか
let song = null, maps = [], cur = 0, sel = null, busy = false, aiReady = {}, videoReady = false, making = false;

// ---- 通信 ------------------------------------------------------------------
async function api(path, opt) {
  const r = await call(path, opt);
  return r.json();
}
async function call(path, opt) {
  const r = await fetch(path, opt).catch(() => { throw new Error("mapforge につながりません。黒い画面を閉じていたら、もう一度起動してください"); });
  if (r.ok) return r;
  if (r.status === 413) throw new Error(TOO_BIG);
  const j = await r.json().catch(() => ({}));
  throw new Error(j.error || `エラー (${r.status})`);
}
const TOO_BIG = "ファイルが大きすぎます（合計 300MB まで）";
const checkSize = (files) => { if ([...files].reduce((n, f) => n + f.size, 0) > 299 * 2 ** 20) throw new Error(TOO_BIG); };
const json = (body) => ({ method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
const post = (path, body) => api(path, json(body));
async function wait(started, out = $("busyText")) {
  for (;;) {
    const j = await api(`/api/job/${started.job}`);
    out.textContent = j.text;
    if (j.done) { if (j.error) throw new Error(j.error); return j.result; }
    await new Promise((r) => setTimeout(r, 350));
  }
}
// 操作は1つずつ順に行う。拍の修正のような短い処理では画面を無効にしない
// （入力欄を確定した直後のクリックが消えてしまうため）
let tail = Promise.resolve();
function during(text, fn, quick) {
  if (busy && !quick) return tail;
  if (!quick) { observing = null; busy = true; $("busyText").textContent = text; $("busy").hidden = false; sync(); }
  tail = tail.then(async () => {
    $("error").hidden = true;
    try { await fn(); } catch (e) { $("error").textContent = e.message; $("error").hidden = false; if (quick && song) setSong(song); }
    if (!quick) { busy = false; $("busy").hidden = true; }
    sync();
  });
  return tail;
}
const checked = (name) => document.querySelector(`[name=${name}]:checked`).value;
// 作るもの: 遊び方ごとの★の一覧。数は自由
let sets = [{ mode: "osu", stars: [2.3, 3.4, 4.7] }];
const total = () => sets.reduce((n, s) => n + s.stars.length, 0);
// 難易度が1つもない行は、作らないものとして扱う
const wanted = () => sets.filter((s) => s.stars.length);
const shown = () => total() ? wanted() : sets;
// 選んだ遊び方に要るAIのうち、まだ入っていないもの
const needAi = () => [...new Set(wanted().map((s) => rulesOf(s.mode)))].filter((r) => !aiReady[r]);
function sync() {
  const on = !!song && !busy;
  for (const id of ["timing", "how"]) $(id).disabled = !on;
  for (const id of ["title", "artist", "titleAscii", "artistAscii", "backPick", "backClear", "level"]) $(id).disabled = !on;
  $("other").hidden = !song; $("other").disabled = busy;
  for (const b of $("names").querySelectorAll(".drop-map")) b.disabled = busy;
  $("remakeOne").hidden = !maps.length;
  $("remakeOne").disabled = busy;
  $("redo").hidden = !maps.length;
  $("redo").disabled = busy || !sel;
  $("redo").title = sel ? "選んだ範囲だけ作り直します" : "下の帯をドラッグして範囲を選ぶと押せます";
  $("rcOpen").hidden = !maps.length;
  $("rcOpen").disabled = busy;
  $("get").hidden = !maps.length || busy;
  $("video").hidden = !maps.length || busy || maps[cur]?.mode !== "osu"; // 動画の道具が対応していない
  $("remake").hidden = !maps.length || song?.stale; $("make").textContent = !maps.length ? `譜面を${total()}個作る` : song.stale ? `今の拍で${total()}個作り直す` : `${total()}個追加する`; $("make").disabled = $("remake").disabled = !total();
  $("app").dataset.state = song || busy ? "ready" : "empty";
  $("score").hidden = !song;
  const eng = checked("engine"), std = shown().some((s) => s.mode === "osu"), want = wanted(), need = needAi();
  const byRule = want.filter((s) => s.mode !== "osu" && (eng === "style" || eng === "ai" && need.includes(rulesOf(s.mode))));
  $("styleHow").hidden = !std; $("styleRow").hidden = eng !== "style";
  $("holdsRow").hidden = !shown().some((s) => isMania(s.mode));
  $("byRule").hidden = !byRule.length;
  $("byRule").textContent = `${byRule.map((s) => modeName(s.mode)).join("、")} は${eng === "ai" ? "、AIを入れるまでは" : ""}ルールで作ります。`;
  $("aiSize").textContent = `最初の1回だけ、${need.map((r) => r === "osu" ? "osu!" : r).join("、")} 用に約 ${(0.9 * need.length).toFixed(1)}GB のダウンロードが必要です。`;
  $("aiSetup").hidden = eng !== "ai" || !need.length;
  $("carefulRow").hidden = eng !== "ai";
  $("cleanRow").hidden = eng !== "ai" || !std;
  // 1つもAIで作れないなら、先にAIを入れてもらう
  document.querySelector(".actions").hidden = eng === "ai" && want.length > 0 && (need.includes("osu") || byRule.length === want.length);
  $("densityRow").hidden = eng === "ai"; // AIは量の指示を受け付けない
  $("addSet").hidden = sets.length === MODES.length;
  $("stop").hidden = !making;
}

// ---- 曲 --------------------------------------------------------------------
const ctx = new (window.AudioContext || window.webkitAudioContext)();
const gain = ctx.createGain(); gain.connect(ctx.destination); gain.gain.value = 0.6;
let buffer = null, node = null, playing = false, startedAt = 0, pausedAt = 0, nextTick = 0;
const now = () => playing ? (ctx.currentTime - startedAt) * 1000 : pausedAt;

function load(file) {
  return during("曲を読み込んでいます", async () => {
    stop(); checkSize([file]);
    const s = await wait(await api("/api/song", { method: "POST", headers: { "X-Filename": encodeURIComponent(file.name) }, body: file }));
    await show(s);
  });
}
// 曲と譜面の全部を受け取って表示する
async function show(v) {
  const raw = await (await call(`/api/song/${v.song.id}/audio`)).arrayBuffer();
  buffer = await ctx.decodeAudioData(raw);
  sel = null; pausedAt = 0; song = null;
  setAll(v); setNames(v.song); setBack(v.song.background);
  $("more").open = !song.title_ascii || !song.artist_ascii;
}
const NAMES = [["title", "title"], ["artist", "artist"], ["titleAscii", "title_ascii"], ["artistAscii", "artist_ascii"]];
// v.added があれば、いま作った中で一番難しいものを選ぶ。なければ選んでいたものを保つ
function setAll(v) {
  const pick = v.added?.at(-1) ?? maps[cur]?.id;
  maps = v.maps.map(number); cur = maps.findIndex((m) => m.id === pick); if (cur < 0) cur = Math.max(0, maps.length - 1);
  setSong(v.song);
}
// sent: 送ったときの入力。その後に打ち直された欄は、上書きしない
function setNames(n, sent) {
  Object.assign(song, { title: n.title, artist: n.artist, title_ascii: n.title_ascii, artist_ascii: n.artist_ascii });
  for (const [id, k] of NAMES) if (!sent || $(id).value === sent[k]) $(id).value = n[k];
  $("moreText").textContent = `英字の名前と背景: ${n.artist_ascii || "（未入力）"} - ${n.title_ascii || "（未入力）"}`;
}
function setBack(on) {
  song.background = on; $("backImage").hidden = $("backClear").hidden = !on; $("backNone").hidden = on;
  if (on) $("backImage").src = `/api/song/${song.id}/background?${Date.now()}`; else $("backImage").removeAttribute("src");
}
const rename = () => during("名前を変えています", async () => {
  const q = Object.fromEntries(NAMES.map(([id, k]) => [k, $(id).value]));
  try { setNames(await post(`/api/song/${song.id}/names`, q), q); } catch (e) { setNames(song); throw e; }
}, true);
// 作者名は曲ごとではなく、ずっと同じものを使う
$("creator").onchange = () => during("作者名を覚えています", async () => { $("creator").value = (await post("/api/creator", { name: $("creator").value })).creator; }, true);

async function listSongs() {
  const all = await api("/api/songs");
  $("recent").hidden = !all.length;
  $("songs").replaceChildren(...all.map((s) => {
    const li = document.createElement("li"), open = document.createElement("button"), del = document.createElement("button"), t = document.createElement("b"), d = document.createElement("small");
    t.textContent = s.title; d.textContent = `${s.artist}、${s.stars.length ? s.stars.map((x) => `★${x.toFixed(1)}`).join(" ") : "譜面なし"}`;
    open.type = del.type = "button"; open.className = "open"; open.append(t, d); del.textContent = "×"; del.title = "消す"; del.setAttribute("aria-label", `${s.title} を消す`);
    open.onclick = () => during("前の続きを開いています", async () => show(await api(`/api/song/${s.id}`)));
    del.onclick = () => { if (confirm(`「${s.title}」と、作った譜面${s.stars.length}個を消します。元には戻せません。`)) during("消しています", async () => { await api(`/api/song/${s.id}`, { method: "DELETE" }); await listSongs(); }); };
    li.append(open, del); return li;
  }));
}
function setSong(s) {
  song = s;
  $("bpm").value = s.bpm; $("offset").value = s.offset; $("triple").checked = s.div === 3;
  $("tempoNote").textContent = s.segments.length > 1
    ? `途中でテンポが変わる曲です（${s.segments.length}区間）。BPMを書き換えると一定の速さとして扱います。`
    : "拍の音を鳴らして、曲と合っているか聴いてみてください。";
  if (s.stale) $("tempoNote").textContent = "拍を変えました。今ある譜面は前の拍のままです。作り直すと入れ替わります。";
  $("level").checked = s.levels; $("levelText").textContent = s.louder ? `${Math.abs(s.louder)}dB ${s.louder > 0 ? "上げました" : "下げました"}` : s.levels ? "ちょうどよい音量です" : "";
  listMaps();
}
$("level").onchange = () => during("音量を変えています", async () => {
  const at = now(); stop();
  try { setSong(await post(`/api/song/${song.id}/level`, { on: $("level").checked })); } catch (e) { $("level").checked = song.levels; throw e; }
  buffer = await ctx.decodeAudioData(await (await call(`/api/song/${song.id}/audio`)).arrayBuffer()); pausedAt = at;
});
// ボタンの分は、順番が来てから今の値で計算する（続けて押した分も全部効くように）
const setTempo = (q) => during("拍を直しています", async () => {
  setSong(await post(`/api/song/${song.id}/tempo`, { div: $("triple").checked ? 3 : 4, ...(typeof q === "function" ? q() : q) }));
}, true);
const manual = () => ({ bpm: +$("bpm").value, offset: +$("offset").value });

// ---- 再生 ------------------------------------------------------------------
function play() {
  if (!buffer || playing) return;
  ctx.resume();
  if (pausedAt >= buffer.duration * 1000 - 50) pausedAt = 0;
  node = ctx.createBufferSource(); node.buffer = buffer; node.connect(gain);
  startedAt = ctx.currentTime + 0.03 - pausedAt / 1000;
  node.start(ctx.currentTime + 0.03, pausedAt / 1000);
  node.onended = () => { if (playing && now() >= buffer.duration * 1000 - 100) { stop(); } };
  playing = true; nextTick = pausedAt; $("play").textContent = "停止";
}
function stop() {
  if (playing) { pausedAt = Math.max(0, now()); playing = false; node.onended = null; node.stop(); }
  $("play").textContent = "再生";
}
function seek(ms) { const p = playing; stop(); pausedAt = Math.max(0, Math.min(ms, buffer.duration * 1000 - 60)); if (p) play(); }

const HIT_KINDS = ["normal", "whistle", "finish", "clap"];
let hitBuf = {}, hitVer = 0;
async function loadHits(hasSkin) {
  const ver = ++hitVer;
  if (!hasSkin) { hitBuf = {}; return; }
  const next = {};
  await Promise.all(HIT_KINDS.map(async (k) => {
    try {
      const r = await fetch(`/api/skin/hit/${k}`);
      if (!r.ok) return;
      next[k] = await ctx.decodeAudioData(await r.arrayBuffer());
    } catch {}
  }));
  if (ver === hitVer) hitBuf = next;
}
const noise = ctx.createBuffer(1, ctx.sampleRate * 0.12, ctx.sampleRate);
{ const d = noise.getChannelData(0); for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1; }
function hit(at, kind) {
  const g = ctx.createGain(); g.connect(ctx.destination);
  if (kind !== "tick" && kind !== "bar" && hitBuf[kind]) {
    const o = ctx.createBufferSource();
    o.buffer = hitBuf[kind];
    o.connect(g);
    g.gain.setValueAtTime(kind === "finish" ? 0.6 : 0.5, at);
    o.start(at);
    return;
  }
  const o = kind === "tick" || kind === "bar" ? ctx.createOscillator() : ctx.createBufferSource();
  if (o.buffer !== undefined) {
    o.buffer = noise; const f = ctx.createBiquadFilter(); f.type = "bandpass";
    f.frequency.value = kind === "clap" ? 1700 : kind === "finish" ? 6000 : kind === "whistle" ? 3200 : 900; f.Q.value = 0.8;
    o.connect(f); f.connect(g);
  } else { o.frequency.value = kind === "bar" ? 1760 : 1175; o.connect(g); }
  const len = kind === "finish" ? 0.12 : 0.05;
  g.gain.setValueAtTime(kind === "clap" ? 0.5 : 0.35, at); g.gain.exponentialRampToValueAtTime(0.001, at + len);
  o.start(at); o.stop(at + len);
}
function playHit(at, h, taiko) {
  if (taiko) { hit(at, (h & 2 || h & 8) ? "clap" : h & 4 ? "finish" : "normal"); return; }
  if (Object.keys(hitBuf).length) {
    hit(at, "normal");
    if (h & 2 && hitBuf.whistle) hit(at, "whistle");
    if (h & 4 && hitBuf.finish) hit(at, "finish");
    if (h & 8 && hitBuf.clap) hit(at, "clap");
    return;
  }
  hit(at, h & 4 ? "finish" : h & 8 ? "clap" : "normal");
}
function schedule() {
  if (!playing) return;
  const end = now() + 120, from = nextTick; if (end <= from) return; nextTick = end;
  const at = (t) => Math.max(ctx.currentTime, startedAt + t / 1000);
  if ($("metro").checked) song.segments.forEach(([t0, b], i) => {
    const stopAt = i + 1 < song.segments.length ? song.segments[i + 1][0] - b * 0.3 : Infinity;
    for (let k = Math.ceil((from - t0) / b); t0 + k * b < Math.min(end, stopAt); k++)
      if (i === 0 || k >= 0) hit(at(t0 + k * b), ((k % 4) + 4) % 4 === 0 ? "bar" : "tick");
  });
  const m = maps[cur];
  if (m && $("hits").checked) for (let i = lower(m.objects, from - 6000); i < m.objects.length; i++) {
    const o = m.objects[i]; if (o.t >= end) break;
    if (o.t >= from) playHit(at(o.t), o.p && o.eh?.length ? o.eh[0] : o.h, m.mode === "taiko");
    if (o.p) for (let k = 1; k <= o.s; k++) { const t = o.t + (o.e - o.t) * k / o.s; if (t >= from && t < end) playHit(at(t), (o.eh || [])[k] || 0, m.mode === "taiko"); }
  }
}
function lower(a, t) { let lo = 0, hi = a.length; while (lo < hi) { const m = (lo + hi) >> 1; if (a[m].t < t) lo = m + 1; else hi = m; } return lo; }

// ---- プレイフィールド ---------------------------------------------------------
const field = $("field"), fx = field.getContext("2d");
function fit(c, g, h) {
  const d = devicePixelRatio || 1, w = c.clientWidth; h = h || c.clientHeight;
  if (c.width !== Math.round(w * d) || c.height !== Math.round(h * d)) { c.width = Math.round(w * d); c.height = Math.round(h * d); }
  g.setTransform(d, 0, 0, d, 0, 0); return [w, h];
}
function drawField() {
  const [W, H] = fit(field, fx); fx.clearRect(0, 0, W, H);
  if (!song) return;
  const m = maps[cur], t = now();
  if (m?.mode === "taiko") return drawTaiko(m, t, W, H);
  if (m?.mode === "catch") return drawCatch(m, t, W, H);
  if (m?.keys) return drawKeys(m, t, W, H);
  const s = Math.min(W / 620, H / 480), ox = (W - 512 * s) / 2, oy = (H - 384 * s) / 2;
  fx.translate(ox, oy); fx.scale(s, s);
  fx.strokeStyle = "#3d3670"; fx.lineWidth = 1.5; fx.strokeRect(0, 0, 512, 384);
  if (!m) { fx.fillStyle = "#c9c5ec"; fx.font = "17px 'BIZ UDPGothic','Yu Gothic UI',sans-serif"; fx.textAlign = "center"; fx.fillText("★を決めて「譜面を作る」を押してください", 256, 196); return; }
  const pre = m.ar < 5 ? 1200 + 120 * (5 - m.ar) : 1200 - 150 * (m.ar - 5), R = 54.4 - 4.48 * m.cs;
  const a = lower(m.objects, t - 6000), z = lower(m.objects, t + pre);
  for (let i = z - 1; i >= a; i--) {
    const o = m.objects[i]; if (o.e < t - 180) continue;
    const c = COLORS[o.ci % 4], inn = Math.min(1, (o.t - pre + 0 - t) / -(pre * 0.5));
    let al = Math.max(0, inn); if (t > o.e) al = Math.max(0, 1 - (t - o.e) / 180);
    fx.globalAlpha = al;
    if (o.p) {
      fx.lineCap = fx.lineJoin = "round"; fx.beginPath(); o.p.forEach(([x, y], k) => k ? fx.lineTo(x, y) : fx.moveTo(x, y));
      fx.strokeStyle = "#fff"; fx.lineWidth = R * 2; fx.stroke(); fx.strokeStyle = "#332b66"; fx.lineWidth = R * 1.76; fx.stroke();
      if (o.s > 1) { const q = o.p[o.p.length - 1]; fx.fillStyle = "#fff"; fx.font = `${R}px sans-serif`; fx.textAlign = "center"; fx.textBaseline = "middle"; fx.fillText("↺", q[0], q[1]); }
      if (t >= o.t && t <= o.e) { const q = ball(o, t); fx.beginPath(); fx.arc(q[0], q[1], R * 1.5, 0, 7); fx.strokeStyle = "#ffd76e"; fx.lineWidth = 4; fx.stroke(); fx.beginPath(); fx.arc(q[0], q[1], R * 0.8, 0, 7); fx.fillStyle = c; fx.fill(); }
    }
    if (o.spin) { fx.beginPath(); fx.arc(256, 192, 150, 0, 7); fx.strokeStyle = c; fx.lineWidth = 8; fx.stroke(); continue; }
    if (t <= o.t || !o.p) {
      const grow = t > o.t ? 1 + (t - o.t) / 180 * 0.35 : 1;
      fx.beginPath(); fx.arc(o.x, o.y, R * grow * 0.93, 0, 7); fx.fillStyle = c; fx.fill(); fx.strokeStyle = "#fff"; fx.lineWidth = R * 0.13; fx.stroke();
      if (t <= o.t) {
        fx.fillStyle = "#fff"; fx.font = `700 ${R * 0.9}px 'BIZ UDPGothic',sans-serif`; fx.textAlign = "center"; fx.textBaseline = "middle"; fx.fillText(o.n, o.x, o.y + 1);
        fx.beginPath(); fx.arc(o.x, o.y, R * (1 + 3 * Math.max(0, (o.t - t) / pre)), 0, 7); fx.strokeStyle = c; fx.lineWidth = 3; fx.stroke();
      }
    }
  }
  fx.globalAlpha = 1;
  const p = cursor(m, t); if (p) { fx.beginPath(); fx.arc(p[0], p[1], 8, 0, 7); fx.fillStyle = "#fff"; fx.fill(); fx.strokeStyle = "#ff8caa"; fx.lineWidth = 3; fx.stroke(); }
}
// osu!taiko: ノーツが右から流れてくる
function drawTaiko(m, t, W, H) {
  const h = Math.min(150, H * 0.36, W * 0.26), y = H * 0.46, x0 = Math.max(h * 0.62, W * 0.16), pre = (W - x0) / h * 210, X = (at) => x0 + (at - t) / pre * (W - x0), small = h * 0.22, large = h * 0.35;
  fx.fillStyle = "#1b1638"; fx.fillRect(0, y - h / 2, W, h);
  fx.fillStyle = "#3d3670"; fx.fillRect(0, y - h / 2, W, 2); fx.fillRect(0, y + h / 2 - 2, W, 2);
  song.segments.forEach(([t0, b], i) => { // 小節の線
    const from = Math.max(i ? t0 : -Infinity, t - x0 / (W - x0) * pre), to = Math.min(t + pre, song.segments[i + 1]?.[0] ?? Infinity);
    for (let k = Math.ceil((from - t0) / (b * 4)); t0 + k * b * 4 < to; k++) fx.fillRect(X(t0 + k * b * 4) - 1, y - h / 2, 2, h);
  });
  const ring = (r) => { fx.beginPath(); fx.arc(x0, y, r, 0, 7); fx.stroke(); };
  fx.strokeStyle = "#8d87b8"; fx.lineWidth = 2; ring(small); ring(large);
  const colorOf = (o) => o.p ? "#ffc531" : o.spin ? "#ff9d2e" : o.h & 10 ? "#5cb8ea" : "#f0503c";
  const note = (x, r, c, mark) => {
    fx.beginPath(); fx.arc(x, y, r, 0, 7); fx.fillStyle = "#fff"; fx.fill(); fx.beginPath(); fx.arc(x, y, r * 0.84, 0, 7); fx.fillStyle = c; fx.fill();
    fx.fillStyle = "#fff"; fx.font = `700 ${r * 0.95}px 'BIZ UDPGothic','Yu Gothic UI',sans-serif`; fx.textAlign = "center"; fx.textBaseline = "middle"; fx.fillText(mark, x, y + r * 0.05);
  };
  // 手前のノーツが上になるよう、遠いものから描く
  for (let i = lower(m.objects, t + pre * 1.1) - 1, a = lower(m.objects, t - 60000); i >= a; i--) {
    const o = m.objects[i], r = o.h & 4 ? large : small, c = colorOf(o);
    if (t >= o.t && t < o.e + 140) { // 叩いた合図
      const go = Math.max(0, t - (o.e > o.t && t < o.e ? t : o.e)) / 140;
      fx.globalAlpha = 1 - go; fx.strokeStyle = c; fx.lineWidth = 5; ring(r * (1.15 + go * 0.5)); fx.globalAlpha = 1;
    }
    if (o.e <= t) continue;
    if (o.p) { // 連打
      const a = X(o.t), b = X(o.e); fx.lineCap = "round";
      for (const [k, style] of [[2, "#fff"], [1.68, c]]) { fx.beginPath(); fx.moveTo(a, y); fx.lineTo(b, y); fx.strokeStyle = style; fx.lineWidth = r * k; fx.stroke(); }
      note(a, r, c, "連");
    } else if (o.spin) { // でんでんは、終わるまで判定枠に留まる
      const x = Math.max(x0, X(o.t)); note(x, r, c, "風");
      if (t >= o.t) { fx.beginPath(); fx.arc(x, y, large * 1.1, -Math.PI / 2, -Math.PI / 2 + (o.e - t) / (o.e - o.t) * Math.PI * 2); fx.strokeStyle = c; fx.lineWidth = 6; fx.stroke(); }
    } else note(X(o.t), r, c, o.h & 10 ? "カ" : "ド");
  }
  fx.lineCap = "butt";
}
// osu!catch: 果物が上から落ちてくる
function drawCatch(m, t, W, H) {
  const s = Math.min(W / 580, H / 420), top = (W - 512 * s) / 2, line = H / s - 50, half = 53.375 * (1.7 - 0.14 * m.cs);
  const pre = m.ar < 5 ? 1200 + 120 * (5 - m.ar) : 1200 - 150 * (m.ar - 5), R = 54.4 - 4.48 * m.cs, all = m.fall ??= pour(m, half);
  const size = { fruit: R, drop: R * 0.45, tiny: R * 0.24, banana: R * 0.6 }, a = lower(all, t - 260);
  fx.translate(top, 0); fx.scale(s, s);
  fx.fillStyle = "#1b1638"; fx.fillRect(0, 0, 512, H / s); fx.fillStyle = "#3d3670"; fx.fillRect(-1.5, 0, 1.5, H / s); fx.fillRect(512, 0, 1.5, H / s);
  for (let i = lower(all, t + pre) - 1; i >= a; i--) {
    const o = all[i], r = size[o.kind], late = t - o.t, y = line - r * 0.6 + late / pre * (line + R);
    if (late > 0) { // 取ったものは皿の上ではじけ、バナナはそのまま落ちる
      fx.globalAlpha = Math.max(0, 1 - late / 200); fx.beginPath();
      if (o.kind === "banana") { banana(o.x, y, r); } else if (o.kind !== "tiny") { fx.arc(o.x, line - r * 0.6, r * (1 + late / 300), 0, 7); fx.strokeStyle = o.hyper ? "#ff3d5e" : COLORS[o.ci % 4]; fx.lineWidth = 3; fx.stroke(); }
      fx.globalAlpha = 1; continue;
    }
    if (o.kind === "banana") { banana(o.x, y, r); continue; }
    if (o.hyper) { fx.beginPath(); fx.arc(o.x, y, r * 1.22, 0, 7); fx.fillStyle = "#ff3d5e"; fx.fill(); }
    fx.beginPath(); fx.arc(o.x, y, r * 0.93, 0, 7); fx.fillStyle = COLORS[o.ci % 4]; fx.fill();
    if (o.kind !== "tiny") { fx.strokeStyle = "#fff"; fx.lineWidth = r * 0.13; fx.stroke(); }
  }
  const [x, hyper] = plate(all, t);
  fx.fillStyle = hyper ? "#ff3d5e" : "#f3f2fb"; fx.beginPath(); fx.roundRect(x - half, line, half * 2, 9, 4.5); fx.fill();
  fx.beginPath(); fx.moveTo(x - half * 0.72, line + 11); fx.lineTo(x + half * 0.72, line + 11); fx.quadraticCurveTo(x + half * 0.5, line + 34, x, line + 34); fx.quadraticCurveTo(x - half * 0.5, line + 34, x - half * 0.72, line + 11); fx.fill();
}
function banana(x, y, r) { fx.beginPath(); fx.ellipse(x, y, r, r * 0.5, -0.6, 0, 7); fx.fillStyle = "#ffe14d"; fx.fill(); }
// 受け皿に落ちてくるものの列。粒の出方とハイパーダッシュの条件は src/catch.rs と同じ
function pour(m, half) {
  const out = [], put = (o, t, x, kind) => out.push({ t, x: Math.max(0, Math.min(512, x)), kind, ci: o.ci });
  for (const o of m.objects) {
    if (o.spin) {
      let gap = o.e - o.t; while (gap > 100) gap /= 2;
      if (gap > 0) for (let t = o.t, k = 1; t <= o.e; t += gap, k++) put(o, t, (k * 0.618 + o.t * 0.37) % 1 * 512, "banana");
      continue;
    }
    if (!o.p) { put(o, o.t, o.x, "fruit"); continue; }
    const beat = o.b, span = (o.e - o.t) / o.s, marks = [[o.t, "fruit"]];
    for (let k = 0; k < o.s; k++) {
      const ticks = []; for (let d = beat; d < span - 10; d += beat) ticks.push(o.t + k * span + (k % 2 ? span - d : d));
      marks.push(...ticks.sort((a, b) => a - b).map((t) => [t, "drop"])); if (k + 1 < o.s) marks.push([o.t + (k + 1) * span, "fruit"]);
    }
    marks.push([Math.max((o.t + o.e) / 2, o.e - 36)], [o.e, "fruit"]);
    marks.forEach(([t, kind], i) => {
      const from = i ? marks[i - 1][0] : t, since = Math.trunc(t) - Math.trunc(from); let gap = since; while (gap > 100) gap /= 2;
      if (since > 80) for (let k = 1; k * gap < since - 0.01; k++) put(o, from + k * gap, ball(o, from + k * gap)[0], "tiny");
      if (kind) put(o, t, ball(o, t)[0], kind);
    });
  }
  out.sort((a, b) => a.t - b.t);
  let last = null, dir = 0, excess = half;
  for (const o of out) {
    if (o.kind === "tiny" || o.kind === "banana") continue;
    if (last) {
      const d = o.x > last.x ? 1 : -1, left = Math.trunc(o.t) - Math.trunc(last.t) - 1000 / 240 + (d === dir ? excess : half) - Math.abs(o.x - last.x);
      last.hyper = left < 0; excess = left < 0 ? half : Math.min(left, half); dir = d;
    }
    last = o;
  }
  return out;
}
// 受け皿の x と、ハイパーダッシュ中か。次に間に合うように、歩き以上の速さで動く
function plate(all, t) {
  const k = lower(all, t + 0.01), ok = (o) => o && o.kind !== "banana"; let i = k - 1, j = k;
  while (i >= 0 && !ok(all[i])) i--; while (j < all.length && !ok(all[j])) j++;
  const a = all[i], b = all[j]; if (!a || !b) return [(a || b)?.x ?? 256, false];
  const far = Math.abs(b.x - a.x), speed = Math.max(0.5, far / Math.max(1, b.t - a.t)), left = Math.min(far, (b.t - t) * speed);
  return [b.x - Math.sign(b.x - a.x) * left, !!a.hyper];
}
// osu!mania: ノーツが鍵に向かって落ちてくる
function drawKeys(m, t, W, H) {
  const k = m.keys, w = Math.min(64, W * 0.9 / k), x0 = (W - w * k) / 2, line = H - Math.min(90, H * 0.2), pre = 620, Y = (at) => line - (at - t) / pre * line;
  const color = (c) => k % 2 && c === (k - 1) / 2 ? "#ffd76e" : Math.min(c, k - 1 - c) % 2 ? "#78c8ff" : "#f3f2fb";
  fx.fillStyle = "#1b1638"; fx.fillRect(x0, 0, w * k, H);
  fx.fillStyle = "#3d3670"; for (let c = 0; c <= k; c++) fx.fillRect(x0 + c * w - 0.75, 0, 1.5, H);
  const down = Array(k).fill(0), h = Math.max(10, w * 0.3);
  for (let i = lower(m.objects, t - 60000); i < m.objects.length; i++) {
    const o = m.objects[i]; if (o.t > t + pre) break;
    if (t >= o.t) down[o.c] = Math.max(down[o.c], t < o.e ? 1 : 1 - (t - o.e) / 140);
    if (o.e <= t) continue;
    const x = x0 + o.c * w + 3, y = Math.min(line, Y(o.t));
    fx.fillStyle = color(o.c);
    if (o.hold) { const top = Y(o.e); fx.globalAlpha = t >= o.t ? 0.75 : 0.45; fx.fillRect(x + w * 0.1, top, w * 0.8 - 6, y - top); fx.globalAlpha = 1; }
    fx.beginPath(); fx.roundRect(x, y - h, w - 6, h, 4); fx.fill();
  }
  for (let c = 0; c < k; c++) {
    fx.fillStyle = "#37306a"; fx.beginPath(); fx.roundRect(x0 + c * w + 3, line + 8, w - 6, H - line - 18, 8); fx.fill();
    if (down[c] > 0) { fx.globalAlpha = down[c]; fx.fillStyle = color(c); fx.fill(); fx.globalAlpha = 1; }
  }
  fx.fillStyle = "#ff8caa"; fx.fillRect(x0, line, w * k, 4);
}
function ball(o, t) {
  let u = (t - o.t) / Math.max(1, o.e - o.t) * o.s; const k = Math.min(o.s - 1, Math.floor(u)); u -= k; if (k % 2) u = 1 - u;
  const f = Math.max(0, Math.min(1, u)) * (o.p.length - 1), i = Math.min(o.p.length - 2, Math.floor(f)), a = o.p[i], b = o.p[i + 1] || a;
  return [a[0] + (b[0] - a[0]) * (f - i), a[1] + (b[1] - a[1]) * (f - i)];
}
function cursor(m, t) {
  const i = lower(m.objects, t + 0.01) - 1, o = m.objects[i], n = m.objects[i + 1];
  if (!o) return n ? [n.x, n.y] : null;
  if (t < o.e) return o.p ? ball(o, t) : [o.x, o.y];
  const e = o.p ? ball(o, o.e) : [o.x, o.y]; if (!n) return e;
  let u = (t - o.e) / Math.max(1, n.t - o.e); u = u * u * (3 - 2 * u); return [e[0] + (n.x - e[0]) * u, e[1] + (n.y - e[1]) * u];
}

// ---- 曲全体の帯 ---------------------------------------------------------------
const strip = $("strip"), sx = strip.getContext("2d");
function drawStrip() {
  if (!song) return;
  const h = 52 + Math.max(1, maps.length) * 26; if (strip.style.height !== h + "px") strip.style.height = h + "px";
  const [W] = fit(strip, sx, h), X = (t) => t / song.duration * W;
  sx.clearRect(0, 0, W, h);
  for (const [a, b] of song.kiai) { sx.fillStyle = "#ffd76e88"; sx.fillRect(X(a), 0, X(b) - X(a), h); }
  sx.fillStyle = "#262048"; const n = song.wave.length;
  for (let x = 0; x < W; x += 3) { const v = song.wave[Math.min(n - 1, Math.floor(x / W * n))] * 42; sx.fillRect(x, 27 - v / 2, 2, Math.max(1, v)); }
  maps.forEach((m, i) => {
    const y = 52 + i * 26; if (i === cur) { sx.fillStyle = "#26204818"; sx.fillRect(0, y, W, 26); }
    for (const o of m.objects) { sx.fillStyle = i === cur ? "#262048" : "#8d87b8"; const x = X(o.t), long = o.p || o.hold, w = long ? Math.max(1.2, X(o.e) - x) : 1.2; sx.fillRect(x, y + (long ? 10 : 6), w, long ? 6 : 14); }
  });
  if (sel) { sx.fillStyle = "#5b4be033"; sx.fillRect(X(sel[0]), 0, X(sel[1]) - X(sel[0]), h); sx.fillStyle = "#5b4be0"; sx.fillRect(X(sel[0]) - 1, 0, 2, h); sx.fillRect(X(sel[1]) - 1, 0, 2, h); }
  sx.fillStyle = "#e8386d"; sx.fillRect(X(now()) - 1, 0, 2.5, h);
}
const timeAt = (e) => { const r = strip.getBoundingClientRect(); return Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)) * song.duration; };
let drag = null;
strip.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, t: timeAt(e), moved: false }; strip.setPointerCapture(e.pointerId); });
strip.addEventListener("pointermove", (e) => { if (!drag) return; if (Math.abs(e.clientX - drag.x) > 4) drag.moved = true; if (drag.moved) { const t = timeAt(e); sel = [Math.min(t, drag.t), Math.max(t, drag.t)]; sync(); } });
strip.addEventListener("pointerup", (e) => { if (!drag) return; if (!drag.moved) { sel = null; seek(timeAt(e)); } else if (sel[1] - sel[0] < 500) sel = null; else seek(sel[0]); drag = null; sync(); });
strip.addEventListener("keydown", (e) => { const d = { ArrowLeft: -2000, ArrowRight: 2000 }[e.key]; if (d && buffer) { e.preventDefault(); seek(now() + d); } if (e.key === "Escape") { sel = null; sync(); } });

function number(m) { let n = 0, c = -1; for (const o of m.objects) { if (o.nc || c < 0) { n = 0; c++; } o.n = ++n; o.ci = c; } return m; }
function listMaps() {
  $("names").replaceChildren(...maps.map((m, i) => {
    const row = document.createElement("div"), b = document.createElement("button"), x = document.createElement("button"), h = document.createElement("span");
    b.type = x.type = "button"; b.setAttribute("aria-pressed", i === cur); b.title = `${m.name}（${m.how}、狙い ★${m.target}）`; h.textContent = m.how;
    x.className = "drop-map"; x.textContent = "×"; x.title = "この譜面を消す"; x.setAttribute("aria-label", `${m.name} を消す`); x.disabled = busy;
    x.onclick = () => { if (confirm(`${m.name} ★${m.stars.toFixed(2)} を消します。元には戻せません。`)) during("消しています", async () => setAll(await api(`/api/song/${song.id}/map/${m.id}`, { method: "DELETE" }))); };
    const s = document.createElement("span"); s.textContent = m.name; const v = document.createElement("span"); v.textContent = `★${m.stars.toFixed(2)}`;
    b.append(s, h, v); b.onclick = () => { cur = i; listMaps(); sync(); }; row.append(b, x); return row;
  }));
  const m = maps[cur];
  $("info").textContent = m ? `${m.objects.length}ノーツ、${m.keys ? `長押し${Math.round(m.objects.filter((o) => o.hold).length / (m.objects.length || 1) * 100)}%、` : m.mode === "taiko" ? "" : `AR${m.ar}、`}OD${m.od}、${{ osu: "全部300", taiko: "全部良", catch: "全部取る" }[m.mode] ?? "全部MAX"}なら${m.pp}pp相当${m.issues.length ? `。注意 ${m.issues.length}件: ${m.issues[0]}` : ""}` : "";
}
const mmss = (t) => `${Math.floor(t / 60000)}:${String(Math.floor(t / 1000) % 60).padStart(2, "0")}`;
// 止まっているときは、何か変わったときだけ描く（AIの作成中に CPU と GPU を取り合わない）
let drawn = [];
function frame() {
  schedule();
  const look = [now(), song, maps, maps[cur], cur, ...(sel || [0, 0]), field.clientWidth, field.clientHeight, strip.clientWidth, devicePixelRatio];
  if (look.some((v, i) => v !== drawn[i])) {
    drawn = look; drawField(); drawStrip();
    if (song) $("clock").textContent = `${mmss(now())} / ${mmss(song.duration)}`;
  }
  requestAnimationFrame(frame);
}
setInterval(schedule, 50); // 裏のタブでも音が途切れないように

// ---- 操作 ------------------------------------------------------------------
function listSets(focus) {
  const el = (tag, set) => Object.assign(document.createElement(tag), set);
  $("sets").replaceChildren(...sets.map((s, i) => {
    const row = el("div", { className: "set" }), pick = el("select"), name = modeName(s.mode);
    row.setAttribute("role", "group"); row.setAttribute("aria-label", `${name} の難易度`);
    pick.append(...MODES.filter(([m]) => m === s.mode || !sets.some((x) => x.mode === m)).map(([m, n]) => new Option(n, m, false, m === s.mode)));
    pick.setAttribute("aria-label", "遊び方"); pick.onchange = () => { s.mode = pick.value; setsChanged(); };
    const pills = s.stars.map((x, k) => {
      const p = el("span", { className: "pill" }), n = el("input", { type: "number", min: 1, max: 9, step: 0.1, value: x }), del = el("button", { type: "button", textContent: "×", title: "この難易度をやめる" });
      n.setAttribute("aria-label", `${name} の★`); del.setAttribute("aria-label", `${name} ★${x} をやめる`); const look = () => { p.style.setProperty("--c", tint(s.stars[k])); n.style.width = `${Math.max(3, n.value.length) + 0.4}ch`; }; look();
      n.oninput = () => { if (n.value) s.stars[k] = +n.value; look(); };
      n.onchange = () => { if (!n.value) n.value = s.stars[k]; };
      del.onclick = () => { s.stars.splice(k, 1); setsChanged(); };
      p.append(n, del); if (focus === s && k === s.stars.length - 1) setTimeout(() => { n.focus(); n.select(); }); return p;
    });
    const add = el("button", { type: "button", className: "add", textContent: "＋", title: "難易度を足す" }); add.setAttribute("aria-label", `${name} の難易度を足す`);
    add.onclick = () => { const top = Math.max(0, ...s.stars); s.stars.push(PRESETS.find((x) => x > top) ?? Math.min(9, Math.round(top * 10 + 5) / 10)); setsChanged(s); };
    const drop = el("button", { type: "button", className: "drop-set", textContent: "消す", title: `${name} を作らない`, hidden: sets.length < 2 }); drop.setAttribute("aria-label", `${name} の行を消す`);
    drop.onclick = () => { sets.splice(i, 1); setsChanged(); };
    row.append(pick, ...pills, add, drop); return row;
  }));
}
// 手本は osu! の譜面専用。osu! を作らない間だけルールに替え、戻したら元に戻す
let instead = false;
const engine = (v) => { document.querySelector(`[name=engine][value=${v}]`).checked = true; };
function setsChanged(focus) {
  if (!shown().some((s) => s.mode === "osu")) { if (checked("engine") === "style") { instead = true; engine("rule"); } } else if (instead) { instead = false; if (checked("engine") === "rule") engine("style"); }
  listSets(focus); sync();
}
$("addSet").onclick = () => { const s = { mode: MODES.find(([m]) => !sets.some((x) => x.mode === m))[0], stars: [...sets[sets.length - 1].stars] }; sets.push(s); setsChanged(); };
$("file").onchange = (e) => { if (e.target.files[0]) load(e.target.files[0]); e.target.value = ""; };
addEventListener("dragover", (e) => { e.preventDefault(); $("drop").classList.add("over"); });
addEventListener("dragleave", () => $("drop").classList.remove("over"));
addEventListener("drop", (e) => {
  e.preventDefault(); $("drop").classList.remove("over"); const all = e.dataTransfer.files; if (!all.length) return;
  if ($("learn").open) $("learnFiles").files = all; else if (song && all[0].type.startsWith("image/")) setBackground(all[0]); else load(all[0]);
});
$("play").onclick = () => (playing ? stop() : play());
addEventListener("keydown", (e) => { if (e.code === "Space" && song && !/INPUT|SELECT|BUTTON|A/.test(e.target.tagName)) { e.preventDefault(); playing ? stop() : play(); } });
$("vol").oninput = (e) => { gain.gain.value = +e.target.value; };
$("density").oninput = (e) => { const v = +e.target.value; $("densityOut").textContent = v === 1 ? "標準" : `×${v}`; };
$("bpm").onchange = () => setTempo({ bpm: +$("bpm").value });
$("half").onclick = () => setTempo(() => ({ ...manual(), bpm: +$("bpm").value / 2 }));
$("double").onclick = () => setTempo(() => ({ ...manual(), bpm: +$("bpm").value * 2 }));
$("offset").onchange = () => setTempo(manual());
$("earlier").onclick = () => setTempo(() => ({ ...manual(), offset: +$("offset").value - 5 }));
$("later").onclick = () => setTempo(() => ({ ...manual(), offset: +$("offset").value + 5 }));
$("flip").onclick = () => setTempo(() => ({ ...manual(), offset: Math.round(+$("offset").value + 30000 / +$("bpm").value) }));
$("triple").onchange = () => setTempo(manual());
document.querySelectorAll("[name=engine]").forEach((r) => { r.onchange = () => { instead = false; sync(); }; });
$("holds").oninput = (e) => { const v = +e.target.value; $("holdsOut").textContent = v < 0 ? "おまかせ" : v ? `${v}%` : "なし"; };
// 途中でやめられる作業
const long = (fn) => during("始めています", async () => {
  making = true; $("stop").disabled = false; sync();
  try { await fn(); } finally { making = false; }
});
$("stop").onclick = () => { $("stop").disabled = true; post("/api/stop", {}); };
$("aiGo").onclick = () => long(async () => { try { await wait(await post("/api/ai", { rules: needAi() })); } finally { await status(); } });
for (const id of ["title", "artist", "titleAscii", "artistAscii"]) $(id).onchange = rename;
$("other").onclick = () => during("曲を閉じています", async () => {
  stop(); song = buffer = null; maps = []; cur = 0; sel = null;
  for (const id of ["title", "artist", "titleAscii", "artistAscii"]) $(id).value = "";
  await listSongs();
});
$("backPick").onclick = () => $("backFile").click();
$("backFile").onchange = (e) => { const f = e.target.files[0]; e.target.value = ""; if (f) setBackground(f); };
const setBackground = (f) => during("背景を入れています", async () => { checkSize([f]); await api(`/api/song/${song.id}/background`, { method: "POST", body: f }); setBack(true); });
$("backClear").onclick = () => during("背景を外しています", async () => { await api(`/api/song/${song.id}/background`, { method: "DELETE" }); setBack(false); });
const make = (replace) => long(async () => {
  const holds = +$("holds").value;
  const q = { sets, holds: holds < 0 ? null : holds / 100, engine: checked("engine"), style: $("style").value, density: +$("density").value, careful: $("careful").checked, clean: $("clean").checked, replace };
  let v;
  // 失敗しても、途中までできた譜面は残っている
  try { v = await wait(await post(`/api/song/${song.id}/make`, q)); } catch (e) { setAll(await api(`/api/song/${song.id}`)); throw e; }
  sel = null; setAll(v); if (v.trouble) throw new Error(v.trouble);
});
$("make").onclick = () => make(false);
$("remake").onclick = () => { if (confirm(`今ある${maps.length}個の譜面を、新しく作るものと入れ替えます。`)) make(true); };
$("get").onclick = () => during("まとめています", async () => {
  const r = await call(`/api/song/${song.id}/osz`, { method: "POST" }), url = URL.createObjectURL(await r.blob());
  save(url, decodeURIComponent((r.headers.get("Content-Disposition") || "").split("filename*=UTF-8''")[1] || "map.osz"));
  setTimeout(() => URL.revokeObjectURL(url), 60000);
});
function save(url, name = "") { const a = document.createElement("a"); a.href = url; a.download = name; a.click(); }
$("video").onclick = () => {
  const m = maps[cur]; $("shootWhat").textContent = `${m.name} ★${m.stars.toFixed(2)}、720p・60fps。3分の曲で1〜2分かかります。`;
  $("toolNote").hidden = videoReady; $("skinError").hidden = true; $("shoot").showModal();
};
$("shootCancel").onclick = () => $("shoot").close();
$("shootForm").onsubmit = () => long(async () => {
  try { save(`/api/video/${(await wait(await post(`/api/song/${song.id}/video/${maps[cur].id}`, {}))).video}`); } finally { await status(); }
});
async function setSkin(opt) {
  $("skinError").hidden = true; $("shootGo").disabled = true;
  try { await api("/api/skin", opt); await status(); } catch (e) { $("skinError").textContent = e.message; $("skinError").hidden = false; }
  $("shootGo").disabled = false;
}
$("skinPick").onclick = () => $("skinFile").click();
$("skinFile").onchange = (e) => { const f = e.target.files[0]; e.target.value = ""; if (f) setSkin({ method: "POST", headers: { "X-Filename": encodeURIComponent(f.name) }, body: f }); };
$("skinClear").onclick = () => setSkin({ method: "DELETE" });
$("remakeOne").onclick = () => {
  const m = maps[cur];
  if (!m || !confirm(`${m.name} ★${m.stars.toFixed(2)}（${m.how}）を作り直します。元の譜面は入れ替わります。`)) return;
  long(async () => setAll(await wait(await post(`/api/song/${song.id}/map/${m.id}/remake`, {}))));
};
$("redo").onclick = () => long(async () => {
  maps[cur] = number(await wait(await post(`/api/song/${song.id}/redo`, { map: maps[cur].id, start: sel[0], end: sel[1] }))); listMaps();
});
function renderRc(rep) {
  $("rcSummary").textContent = rep.errors || rep.warnings
    ? `要修正 ${rep.errors}件 / 注意 ${rep.warnings}件 / 自動修正できる項目 ${rep.fixable}件`
    : "技術的な問題は見つかりませんでした";
  $("rcFix").disabled = !rep.fixable;
  const makeList = (items) => {
    const ul = document.createElement("ul"); ul.className = "rc-list";
    for (const f of items) {
      const li = document.createElement("li"), badge = document.createElement("span"), msg = document.createElement("span");
      badge.className = `rc-badge ${f.severity}`; badge.textContent = f.severity === "error" ? "要修正" : "注意";
      msg.textContent = f.message; li.append(badge, msg);
      if (f.fixable) { const fx = document.createElement("span"); fx.className = "rc-fixtag"; fx.textContent = "自動修正可"; li.append(fx); }
      ul.append(li);
    }
    return ul;
  };
  const blocks = [];
  if (rep.set_findings.length) {
    const sec = document.createElement("section"), h = document.createElement("h3");
    h.textContent = "セット全体"; sec.append(h, makeList(rep.set_findings)); blocks.push(sec);
  }
  for (const m of rep.maps) {
    const sec = document.createElement("section"), h = document.createElement("h3");
    h.textContent = `${m.name}（★${m.stars.toFixed(2)}、プレイ時間 ${mmss(m.drain_ms)}）`;
    sec.append(h);
    if (m.findings.length) sec.append(makeList(m.findings));
    else { const ok = document.createElement("p"); ok.className = "rc-ok"; ok.textContent = "OK"; sec.append(ok); }
    blocks.push(sec);
  }
  $("rcBody").replaceChildren(...blocks);
}
$("rcOpen").onclick = async () => {
  $("rcError").hidden = $("rcResult").hidden = true; $("rcFix").disabled = true;
  $("rcSummary").textContent = "確認しています…"; $("rcBody").replaceChildren();
  $("rc").showModal();
  try { renderRc(await api(`/api/song/${song.id}/check`)); }
  catch (e) { $("rcSummary").textContent = ""; $("rcError").textContent = e.message; $("rcError").hidden = false; }
};
$("rcClose").onclick = () => $("rc").close();
$("rcFix").onclick = async () => {
  $("rcError").hidden = true; $("rcFix").disabled = true;
  try {
    const r = await post(`/api/song/${song.id}/fix`, {});
    setAll(r.view); setNames(r.view.song);
    renderRc(r.report);
    $("rcResult").textContent = r.actions.length ? `修正しました:\n${r.actions.join("\n")}` : "自動修正できる項目はありませんでした";
    $("rcResult").hidden = false;
  } catch (e) { $("rcError").textContent = e.message; $("rcError").hidden = false; }
};
$("learnOpen").onclick = () => { $("learnError").hidden = true; $("learn").showModal(); };
$("learnCancel").onclick = () => $("learn").close();
$("learnForm").onsubmit = async (e) => {
  e.preventDefault(); const f = new FormData(); f.append("name", $("learnName").value); for (const x of $("learnFiles").files) f.append("files", x);
  learn(() => { checkSize($("learnFiles").files); return api("/api/style", { method: "POST", body: f }); });
};
$("songsGo").onclick = () => learn(() => post("/api/style/songs", {}));
async function learn(start) {
  const go = [$("learnGo"), $("songsGo")]; go.forEach((b) => { b.disabled = true; });
  $("learnError").hidden = true; $("learnText").textContent = "始めています"; $("learnText").hidden = false;
  try { const r = await wait(await start(), $("learnText")); setStyles(r.styles, r.name); $("learn").close(); }
  catch (err) { $("learnError").textContent = err.message; $("learnError").hidden = false; }
  go.forEach((b) => { b.disabled = false; }); $("learnText").hidden = true;
}
// pick がなければ、標準、osu! の譜面、最初の1つ、の順に選ぶ
function setStyles(list, pick) {
  const all = [...list, ""], first = [pick, "default", "osu!の譜面", ...all].find((n) => all.includes(n));
  const label = (n) => ({ default: "標準（いろいろな作者）", "": "手本なし（配置はルールで補う）" })[n] ?? n;
  $("style").replaceChildren(...all.map((n) => new Option(label(n), n, false, n === first)));
}
let observing = null;
function showObserved(a) {
  if (!a || busy) return;
  if (!observing) observing = { song: a.song };
  else if (a.song) observing.song = a.song;
  $("busyText").textContent = a.queued ? `${a.text}（待機 ${a.queued}件）` : a.text;
  $("busy").hidden = false;
  $("stop").hidden = false;
  $("stop").disabled = false;
}
async function syncActive() {
  if (busy) return;
  try {
    const { active } = await api("/api/active");
    if (active) {
      showObserved(active);
    } else if (observing) {
      const prev = observing;
      observing = null;
      if (!busy) { $("busy").hidden = true; $("stop").hidden = true; }
      await listSongs();
      if (song && (!prev.song || song.id === prev.song)) {
        try { setAll(await api(`/api/song/${song.id}`)); } catch {}
      }
    }
  } catch {}
}
async function status() {
  const s = await api("/api/status");
  if (document.activeElement !== $("creator")) $("creator").value = s.creator;
  aiReady = s.ai; videoReady = s.video; $("skinName").textContent = s.skin ?? "標準（danser に付いてくるもの）"; $("skinClear").hidden = !s.skin; loadHits(!!s.skin); setStyles(s.styles, $("style").options.length ? $("style").value : undefined); $("songsRow").hidden = !s.songs;
  $("aiNote").textContent = `AIが全部作る。1譜面に数分。${s.gpu ? `${s.gpu} を使用` : "CPUで動かす（かなり遅い）"}`;
  const showUrls = s.urls?.length && (location.hostname === "127.0.0.1" || location.hostname === "localhost");
  $("remote").hidden = !showUrls;
  if (showUrls) $("remote").textContent = `同じ Wi-Fi や Tailscale の別端末から開く: ${s.urls.join(" / ")}`;
  sync();
  if (s.active) showObserved(s.active);
}
status(); listSongs(); listSets(); sync(); frame();
setInterval(() => { if (!document.hidden) syncActive(); }, 1500);
document.addEventListener("visibilitychange", () => { if (!document.hidden) syncActive(); });

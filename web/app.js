// 画面の表示と対局の進行。
import { AI } from "./ai.js";
import { LEVELS } from "./levels.js";
import { PASS, replay } from "./rules.js";

const $ = id => document.getElementById(id);
const sqName = s => s === PASS ? "パス" : "abcdefgh"[s & 7] + ((s >> 3) + 1);
const COLOR_JA = { black: "黒", white: "白" };
const sleep = ms => new Promise(r => setTimeout(r, ms));

const ai = new AI();
let game = null;      // { human, level, state, evals: {手数: { black: 黒の勝率, exact: 黒から見た石差 }} }
let gen = 0;          // 新しい対局・待ったのたびに増やす。古い応答を捨てるための世代番号
let busy = true;      // true の間は人間の着手を受け付けない

function fail(e) {
  $("status").textContent = e.message;
  $("status").classList.add("error");
  $("note").textContent = "";
}
function say(text, note = "") {
  $("status").classList.remove("error");
  $("status").textContent = text;
  $("note").textContent = note;
}

// ---------------------------------------------------------------- 盤の表示
const cells = [];
function buildBoard() {
  for (let s = 0; s < 64; s++) {
    const c = document.createElement("button");
    c.type = "button";
    c.className = "cell";
    c.tabIndex = s === 0 ? 0 : -1;
    c.addEventListener("click", () => humanMove(s));
    c.addEventListener("keydown", e => {
      const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
      if (!d) return;
      e.preventDefault();
      const cx = (s & 7) + d[0], cy = (s >> 3) + d[1];
      if (cx < 0 || cx > 7 || cy < 0 || cy > 7) return;
      c.tabIndex = -1;
      cells[cy * 8 + cx].tabIndex = 0;
      cells[cy * 8 + cx].focus();
    });
    $("board").append(c);
    cells.push(c);
  }
  const add = (parent, cls, left, top, text = "") => {
    const e = document.createElement("span");
    e.className = cls; e.style.left = left + "%"; e.style.top = top + "%"; e.textContent = text; e.ariaHidden = "true";
    parent.append(e);
  };
  for (const a of [25, 75]) for (const b of [25, 75]) add($("board"), "star", a, b);
  for (let i = 0; i < 8; i++) {
    const p = 4.2 + 91.6 * (i + .5) / 8;
    add($("frame"), "coord", p, 2.1, "abcdefgh"[i]);
    add($("frame"), "coord", 2.1, p, i + 1);
  }
}

/** 局面を表示する。変わった石だけ動かし、最後の手から遠い石ほど遅れて裏返す。 */
function render() {
  const { state, human } = game, { moves } = state;
  const last = moves.findLast(m => m !== PASS) ?? -1;
  const canPlay = !busy && !state.over && state.turn === human;
  clearHints();
  cells.forEach((c, s) => {
    const color = state.board[s];
    let d = c.querySelector(".disc");
    if (!color) d?.remove();
    else if (!d) {
      d = document.createElement("span");
      d.className = `disc ${color} drop`;
      d.innerHTML = '<i class="b"></i><i class="w"></i>';
      c.append(d);
    } else if (!d.classList.contains(color)) {
      const dist = last < 0 ? 0 : Math.max(Math.abs((s & 7) - (last & 7)), Math.abs((s >> 3) - (last >> 3)));
      d.style.transitionDelay = `${dist * 45}ms`;
      d.className = `disc ${color}`;
    }
    const legal = canPlay && state.legal.includes(s);
    c.classList.toggle("legal", legal);
    c.classList.toggle("last", s === last);
    c.ariaDisabled = String(!legal);
    c.ariaLabel = `${sqName(s)} ${color ? COLOR_JA[color] : legal ? "打てます" : "空き"}`;
  });
  for (const col of ["black", "white"]) {
    $("n-" + col).textContent = state[col];
    $("who-" + col).textContent = col === human ? "あなた" : "AI " + LEVELS.find(l => l.id === game.level).name;
    $("p-" + col).classList.toggle("turn", !state.over && state.turn === col);
  }
  $("undo").disabled = undoIndex() < 0;
  $("hint").disabled = !canPlay;
  $("kifu").textContent = moves.length ? moves.map((m, i) => `${i + 1}.${sqName(m)}`).join(" ") : "まだ手がありません";
  $("kifu").scrollTop = $("kifu").scrollHeight;
  $("copy").disabled = !moves.length;
  view?.sync({ state, human, last, canPlay });
  renderEval();
}
function progress(p) {
  $("progress").style.transform = `scaleX(${p})`;
  $("progress").parentElement.classList.toggle("on", p > 0 && p < 1);
}

// ---------------------------------------------------------------- 形勢
function renderEval() {
  const show = $("show-eval").checked;
  $("eval-body").hidden = !show;
  if (!show) return;
  const pts = Object.entries(game.evals).map(([k, v]) => [+k, v]).sort((a, b) => a[0] - b[0]);
  const now = game.evals[game.state.moves.length];
  if (now) {
    const e = now.exact, side = now.black >= .5 ? "black" : "white";
    $("eval-text").textContent =
      e != null ? (e === 0 ? "引き分け" : `${COLOR_JA[e > 0 ? "black" : "white"]}の${Math.abs(e)}石勝ち`) + (game.state.over ? "" : "（読み切り）")
      : `${COLOR_JA[side]}の勝率 ${Math.round((side === "black" ? now.black : 1 - now.black) * 100)}%`;
  } else if (!pts.length) $("eval-text").textContent = "—";
  const X = k => 24 + 270 * Math.min(k, 60) / 60, Y = b => 4 + 76 * (1 - b);
  const xy = pts.map(([k, v]) => `${X(k).toFixed(1)},${Y(v.black).toFixed(1)}`);
  const end = pts.at(-1);
  $("graph").innerHTML = `<rect class="half-b" x="0" y="0" width="300" height="42"/><line class="mid" x1="0" x2="300" y1="42" y2="42"/>` +
    `<text x="5" y="24">黒</text><text x="5" y="68">白</text>` +
    `<polyline class="line" points="${xy.join(" ")}"/>` + (end ? `<circle class="dot" cx="${X(end[0])}" cy="${Y(end[1].black)}" r="3.5"/>` : "");
}
async function updateEval() {
  const g = gen, { evals, state } = game, n = state.moves.length, sign = state.turn === "black" ? 1 : -1;
  if (evals[n]) return;
  const exact = s => ({ exact: s, black: s > 0 ? 1 : s < 0 ? 0 : .5 });
  if (state.over) evals[n] = exact(state.score);
  else {
    try {
      const v = await ai.call("evaluate", { P: state.P, O: state.O });
      if (g !== gen) return;
      evals[n] = v.exact != null ? exact(sign * v.exact) : { exact: null, black: sign > 0 ? v.win : 1 - v.win };
    } catch { return; /* 形勢が出ないだけなので、対局は続ける */ }
  }
  renderEval();
}

// ---------------------------------------------------------------- 対局の進行
/** 手順 moves の局面にする。パスが補われたら、パスした側を返す。 */
function advance(moves) {
  game.state = replay(moves);
  const n = game.state.moves.length;
  return n > moves.length ? (n % 2 ? "black" : "white") : null;
}
function finish() {
  const { state, human } = game;
  const mine = human === "black" ? state.score : -state.score;
  say(mine > 0 ? "あなたの勝ちです" : mine < 0 ? "AI の勝ちです" : "引き分けです",
      `黒 ${state.black} 対 白 ${state.white}` + (state.black + state.white < 64 && state.score ? `（空きマスは勝った側に数えて ${Math.abs(state.score)}石差）` : ""));
}
async function proceed(passed = null) {
  const g = gen, { state, human } = game;
  const note = passed ? `${passed === human ? "あなた" : "AI"}は打てる場所がないのでパスしました。` : "";
  busy = state.over || state.turn !== human;
  render();
  updateEval();
  if (state.over) return finish();
  if (state.turn === human) return say("あなたの番です", note);
  say("AI が考えています…", note);
  try {
    let loaded = false;
    ai.ready.then(() => loaded = true, () => {});
    await Promise.resolve();
    if (!loaded) say("AI を読み込んでいます…", note);
    await ai.ready;
    if (g !== gen) return;
    if (!loaded) say("AI が考えています…", note);
    const [m] = await Promise.all([
      ai.call("move", { P: state.P, O: state.O, ply: state.moves.length, level: game.level }, p => g === gen && progress(p)),
      sleep(passed ? 1400 : 650),
    ]);
    if (g !== gen) return;
    progress(0);
    await proceed(advance([...state.moves, m]));
  } catch (e) {
    if (g !== gen) return;
    progress(0);
    fail(e);
  }
}
function humanMove(s) {
  const { state, human } = game;
  if (busy || state.over || state.turn !== human || !state.legal.includes(s)) return;
  proceed(advance([...state.moves, s]));
}
/** 手順 moves の局面に移る（新しい対局・待った）。 */
function goTo(moves) {
  gen++;
  ai.cancel();
  progress(0);
  advance(moves);
  for (const k of Object.keys(game.evals)) if (+k > game.state.moves.length) delete game.evals[k];
  proceed();
}
/** 直前に自分が打った手の番号（無ければ -1）。偶数番目が黒の手。 */
function undoIndex() {
  return game.state.moves.findLastIndex((m, i) => m !== PASS && i % 2 === (game.human === "black" ? 0 : 1));
}
function newGame() {
  const human = document.querySelector("input[name=color]:checked").value;
  const level = document.querySelector("input[name=level]:checked").value;
  try { localStorage.setItem("othello", JSON.stringify({ human, level })); } catch { /* 保存できなくても困らない */ }
  cells.forEach(c => c.querySelector(".disc")?.remove());
  game = { human, level, state: null, evals: {} };
  goTo([]);
}

// ---------------------------------------------------------------- ヒント
function clearHints() {
  document.querySelectorAll(".hint").forEach(h => h.remove());
  view?.hints([]);
  cells.forEach(c => c.classList.remove("hinted"));
}
async function showHints() {
  const g = gen, { state } = game;
  $("hint").disabled = true;
  try {
    const hints = await ai.call("hint", { P: state.P, O: state.O });
    if (g !== gen || state !== game.state) return;
    clearHints();
    view?.hints(hints.map(h => ({ move: h.move, best: h.best, text: h.score != null ? (h.score > 0 ? "+" : "") + h.score : h.win != null ? String(Math.round(h.win * 100)) : "—" })));
    for (const h of hints) {
      const e = document.createElement("span");
      e.className = "hint" + (h.best ? " best" : "");
      e.textContent = h.score != null ? (h.score > 0 ? "+" : "") + h.score : h.win != null ? Math.round(h.win * 100) : "—";
      cells[h.move].append(e);
      cells[h.move].classList.add("hinted");
    }
    $("note").textContent = hints[0].score != null ? "数字は、そこに打ったときの最終的な石差です。" : "数字は、そこに打ったときのあなたの勝率（%）です。";
  } catch (e) {
    if (g === gen && state === game.state) fail(e);
  } finally {
    if (g === gen && state === game.state) $("hint").disabled = false;
  }
}

// ---------------------------------------------------------------- 起動
$("start").onclick = () => { newGame(); $("frame").scrollIntoView({ block: "nearest", behavior: "smooth" }); };
$("undo").onclick = () => { const i = undoIndex(); if (i >= 0) goTo(game.state.moves.slice(0, i)); };
$("hint").onclick = showHints;
$("show-eval").onchange = renderEval;
$("copy").onclick = async () => {
  const text = game.state.moves.filter(m => m !== PASS).map(sqName).join("");
  try { await navigator.clipboard.writeText(text); $("copy").textContent = "コピーしました"; }
  catch { $("copy").textContent = "コピーできませんでした"; }
  setTimeout(() => $("copy").textContent = "コピー", 1500);
};

// 3D の盤。読み込めない・使えない時は、今までの盤のまま遊べる
let view = null;
import("./view3d.js").then(m => {
  view = m.create($("frame"), { pick: humanMove, lost: () => { view = null; document.body.classList.remove("g3d"); } });
  document.body.classList.add("g3d");
  $("angle").onclick = () => { $("angle").textContent = view?.toggle() ? "ななめから" : "真上から"; };
  if (game?.state) render();
}).catch(e => console.warn("3D の盤は使えません", e));

buildBoard();
let saved = {};
try { saved = JSON.parse(localStorage.getItem("othello")) || {}; } catch { /* 無ければ既定値 */ }
$("levels").innerHTML = LEVELS.map(l => `<label><input type="radio" name="level" value="${l.id}">${l.name}</label>`).join("");
const showLevelNote = () => $("level-note").textContent = LEVELS.find(l => l.id === document.querySelector("input[name=level]:checked").value).note;
$("levels").onchange = showLevelNote;
(document.querySelector(`input[name=level][value="${saved.level}"]`) || document.querySelector("input[name=level][value='3']")).checked = true;
if (saved.human === "white") document.querySelector("input[name=color][value=white]").checked = true;
showLevelNote();
newGame();
ai.ready.catch(e => fail(new Error(`AI を読み込めませんでした。ブラウザを最新版にするか、ページを再読み込みしてください。（${e.message}）`)));

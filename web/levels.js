// AI の強さの設定。
// depth: 従来型 AI が読む手数 / random: でたらめに打つ確率 / sims: 探索回数 / endgame: 完全読みに切り替える残りマス数
// vary: 序盤の手をばらつかせる（毎回同じ棋譜になるのを防ぐ）
export const LEVELS = [
  { id: "1", name: "入門", note: "ときどきでたらめに打つ", depth: 1, random: 0.3, vary: true },
  { id: "2", name: "初級", note: "3手先まで読む", depth: 3, vary: true },
  { id: "3", name: "中級", note: "1手20通り読む", sims: 20, vary: true },
  { id: "4", name: "上級", note: "1手100通り読む＋終盤10マス読み切り", sims: 100, endgame: 10, vary: true },
  { id: "5", name: "最強", note: "1手8000通り読む＋終盤18マス読み切り", sims: 8000, endgame: 18 },
];

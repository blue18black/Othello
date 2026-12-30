// WebAssembly の公開関数。
export { legalMoves, flips, finalScore } from "./bitboard";
export { alloc, nnInit, evaluate, policyPtr } from "./nn";
export { seed, setVirtualLoss, randomSym, reset, select, nodeP, nodeO, expand, run, rootVisits, rootCount, rootMove, rootPrior, rootN, rootW } from "./mcts";
export { solve, solvedMove, solvedNodes } from "./endgame";
export { classicMove, classicScore } from "./classic";

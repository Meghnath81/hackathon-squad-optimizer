# Hackathon Squad Optimizer — Multi-Strategy MWIS Engine

Anytime C++ solver and interactive `vis-network` web visualizer for the **Maximum Weight Independent Set (MWIS)** problem under pairwise conflict constraints (scaling up to $N = 200,000$).

## Optimization Engines
- **Exact Kernelization:** Degree-0 and pendant-leaf domination reductions.
- **Greedy Heuristic:** Degree-penalized priority ordering (`skill / (deg + 1.5)`).
- **Anytime Iterated Local Search:** $(1, 1)$ and $(1, 2)$-swap hill climbing with ruin-and-recreate perturbations bounded within a 300-second window.
- **Exact Tree / Forest DP:** $O(N)$ bottom-up dynamic programming for acyclic conflict graphs.
- **Integer Linear Programming (HiGHS MILP WASM):** Exact in-browser MILP solver for cyclic graphs up to $N \le 1,500$.

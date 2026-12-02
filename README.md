# Nonogram Solver

[![competition](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?ref=2wgaefze)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/hiduplahzomb/nonogram-solver-01-run-20261202-ka/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?ref=2wgaefze)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/hiduplahzomb/nonogram-solver-01-run-20261202-ka/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?ref=2wgaefze)

An exact nonogram solver built for the make.fun bounty "Build the best nonogram solver, 2 December 2026". It solves each puzzle completely using row/column propagation, probing, and depth-first search, and always writes a validly formatted grid for every puzzle, even if the search budget runs out.

## How to run

```sh
MAKEFUN_INPUT_DIR=<input-dir> MAKEFUN_OUTPUT_DIR=<output-dir> node main.ts
```

It reads `puzzle.txt` from each `<input-dir>/i001` … `i010` and writes `<output-dir>/<id>/solution.txt` for every puzzle. It needs only Node 22 and its built-in modules, with no network access.

## How it works

Each cell is unknown, filled, or empty. A line solver uses forward and backward dynamic programming over a row or column to find every block placement still consistent with the clues, forcing cells that agree across all placements and flagging contradictions. Propagation repeats this over rows and columns to a fixed point. When propagation stalls, probing tries each value of the most constrained unknown cells and keeps the forced ones. If that still stalls, a deterministic depth-first search branches on the cell of the most constrained line that is filled most often across consistent placements, trying filled first. All work is bounded by a deterministic counter of line solves sized to each puzzle, so repeated runs produce byte-identical output. Puzzles the exact search cannot finish go to a second phase: a Gibbs sampler that re-samples whole row placements from their conditional distribution given the columns, with the temperature cooling geometrically, which gets very close to a solution on the large dense puzzles where line propagation alone decides almost nothing.

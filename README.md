# Rubik's Cube Solver

[![make.fun](https://make.fun/badge/rubiks-cube-solver-01-run-20261129.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261129)
[![rank](https://make.fun/badge/rubiks-cube-solver-01-run-20261129/edmames/rubiks-cube-solver-makefun/rank.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261129)
[![reward](https://make.fun/badge/rubiks-cube-solver-01-run-20261129/edmames/rubiks-cube-solver-makefun/reward.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261129)

A deterministic two-phase Rubik's Cube solver in TypeScript for the [make.fun Rubik's Cube solver bounty](https://make.fun/bounty/rubiks-cube-solver-01-run-20261129). It reads each cube's 54-letter facelet string and writes a short half-turn-metric solution, using symmetry-reduced pruning tables generated at runtime and multi-axis search with fixed node budgets.

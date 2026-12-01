# Nonogram solver — make.fun nonogram-solver-01-run-20261202

A from-scratch nonogram solver in a single `main.ts` (Node 22, no dependencies).

Method: exact line solving by forward/backward dynamic programming over block
placements, constraint propagation to a fixed point, probing (trying each
unknown cell both ways and ruling out contradicting values, with agreement
cells forced), and depth-first search branching on the most-certain fill
marginal of the most constrained line. Fully deterministic: work is bounded
by counted line solves, never by the clock, so two executions write identical
bytes.

Practice-set score: 600,000 / 1,000,000 (6 of 10 puzzles solved; the house
baseline line-guess 1.0.0 scores 200,000).

# Nonogram solver — make.fun nonogram-solver-01-run-20261202

A from-scratch nonogram solver in a single `main.ts` (Node 22, no dependencies),
rebuilt fresh in a session started after the bounty opened on 2 Dec 2026.

Method: exact line solving by forward/backward dynamic programming over block
placements (forced cells plus fill marginals from a capped counting DP),
constraint propagation to a fixed point, probing (trying each unknown cell both
ways and ruling out contradicting values, with agreement cells forced), and
depth-first search branching over the placements of the most constrained line
(most-likely placement first by marginals), falling back to the most-certain
marginal cell when a line has too many placements to enumerate. Fully
deterministic: work is bounded by counted line solves, never by the clock, so
two executions write identical bytes.

Practice-set score: 600,000 / 1,000,000 (6 of 10 puzzles solved — i001–i006;
the house baseline line-guess 1.0.0 scores 200,000). Official kit grade-local
on the practice set: 19.9 s per execution of the 60 s wall budget, all 10
instances answered.

# Kuhn poker: solving the smallest real poker game

**Question.** Kuhn poker has three cards, one bet and a known solution. Does counterfactual regret minimisation (CFR) find that solution, and how much faster is the CFR+ variant?

**Answer.** Both find it. After 10,000 iterations, CFR+ is about 240 times harder to exploit than plain CFR (0.0000096 against 0.0023 chips per hand). Each CFR+ iteration walks the tree twice, so the gain per unit of work is about 120 times.

![Exploitability against iterations](convergence.png)

## The game

Each player antes one chip and gets one card from J, Q and K. Player 1 checks or bets one chip. Player 2 then checks, bets, calls or folds. The higher card wins at showdown. Player 1 expects to lose 1/18 of a chip per hand when both play perfectly.

## Results

| | Plain CFR | CFR+ | Theory |
|---|---:|---:|---:|
| Player 1 value | -0.055546 | -0.055556 | -0.055556 |
| Exploitability after 1,000 iterations | 0.0073 | 0.000087 | 0 |
| Exploitability after 10,000 iterations | 0.0023 | 0.0000096 | 0 |
| Largest gap from the textbook equilibrium | 0.011 | 0.00005 | 0 |

Exploitability is how much a perfect opponent could win from the strategy, averaged over both seats.

**The solver lands on a known equilibrium.** Kuhn has a family of equilibria indexed by alpha, the chance that player 1 bluffs with the Jack, anywhere from 0 to 1/3. Once alpha is set, every other choice is fixed: bet the King with 3 x alpha, call with the Queen with alpha + 1/3, and so on. CFR+ picked alpha = 0.223, and no probability is more than 0.00005 from that equilibrium.

**What the equilibrium says.** Player 2 bluffs with the Jack one time in three after a check, and calls with the Queen one time in three. These ratios make the opponent indifferent, so neither side can gain by changing.

## Method

- **Tree:** all 6 deals and 12 decision points, each with two actions.
- **CFR:** each decision point keeps a total of how much better each action would have done. The next strategy plays actions in proportion to their positive totals. The average strategy converges to equilibrium.
- **CFR+:** negative totals are reset to zero, later iterations count more in the average, and the players update in turn (Tammelin, 2014).
- **Evaluation:** each player has only 64 pure strategies, so the best response is found by trying all of them.

## Run

```bash
pip install matplotlib pytest   # matplotlib only for the chart
python kuhn_poker.py            # under two seconds
python kuhn_poker.py --play     # then play against the CFR+ strategy
pytest -q
```

The tests check payoffs, confirm that textbook equilibria have value -1/18 and zero exploitability, check that no random strategy beats the computed best response, and confirm that both solvers converge to the equilibrium family.

## Files

- `kuhn_poker.py`: solver, evaluation and play mode.
- `strategy.csv`, `training.csv`, `convergence.png`, `example_run.txt`: output of the default run.

## Limitations

Kuhn is tiny. [Leduc poker](https://github.com/advayaffs/leduc-poker-solver) is the next step up, with two betting rounds and a public card.

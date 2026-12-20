import itertools
import random

import pytest

from kuhn_poker import (ALL_DEALS, CARDS, FINISHED_HANDS, PokerSolver, equilibrium_alpha,
                        evaluate, expected_value, hand_payoff)


def equilibrium(alpha):
    """The textbook equilibrium for a given alpha, as P(second action)."""
    J, Q, K = CARDS
    second = {(J, ''): alpha, (Q, ''): 0, (K, ''): 3 * alpha,
              (J, 'cb'): 0, (Q, 'cb'): alpha + 1 / 3, (K, 'cb'): 1,
              (J, 'c'): 1 / 3, (Q, 'c'): 0, (K, 'c'): 1,
              (J, 'b'): 0, (Q, 'b'): 1 / 3, (K, 'b'): 1}
    return {key: [1 - p, p] for key, p in second.items()}


def test_payoffs():
    J, Q, K = CARDS
    assert hand_payoff((K, J), 'cc') == 1
    assert hand_payoff((J, K), 'bk') == -2
    assert hand_payoff((J, K), 'bf') == 1      # player 2 folded
    assert hand_payoff((K, J), 'cbf') == -1    # player 1 folded


@pytest.mark.parametrize('alpha', [0, 0.1, 1 / 3])
def test_known_equilibria_have_value_minus_one_eighteenth(alpha):
    value, exploitability = evaluate(equilibrium(alpha))
    assert value == pytest.approx(-1 / 18)
    assert exploitability == pytest.approx(0, abs=1e-12)


def test_best_response_beats_every_random_strategy():
    """A random mixed strategy must never beat the computed best response."""
    rng = random.Random(0)
    policy = equilibrium(0.2)
    policy[(0, '')] = [0.5, 0.5]           # a mistake: the Jack bluffs too often
    _, exploitability = evaluate(policy)
    keys = [k for k in policy if len(k[1]) % 2 == 1]
    # Recompute player 2's best value directly.
    best = max(-expected_value(policy, {**policy, **{k: [1 - c, c] for k, c in zip(keys, choice)}})
               for choice in itertools.product((0, 1), repeat=len(keys)))
    for _ in range(300):
        mixed = {**policy, **{k: (lambda p: [1 - p, p])(rng.random()) for k in keys}}
        assert -expected_value(policy, mixed) <= best + 1e-12
    assert exploitability > 0


@pytest.mark.parametrize('variant,limit', [('cfr', 0.01), ('cfr+', 1e-4)])
def test_solver_converges_to_the_equilibrium_family(variant, limit):
    solver = PokerSolver(variant)
    solver.train(2000, report_every=2000, verbose=False)
    value, exploitability = evaluate(solver.get_policy())
    alpha, gap = equilibrium_alpha(solver.get_policy())
    assert value == pytest.approx(-1 / 18, abs=1e-3)
    assert exploitability < limit
    assert 0 <= alpha <= 1 / 3 + 0.01
    assert gap < 0.05


def test_every_deal_and_history_is_covered():
    assert len(ALL_DEALS) == 6
    assert set(FINISHED_HANDS) == {'cc', 'bf', 'bk', 'cbf', 'cbk'}

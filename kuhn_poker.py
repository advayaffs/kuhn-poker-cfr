import csv
import itertools
import random


CARDS = (0, 1, 2)  # Jack, Queen, King
CARD_NAMES = ('J', 'Q', 'K')
ALL_DEALS = list(itertools.permutations(CARDS, 2))

FINISHED_HANDS = ('cc', 'bf', 'bk', 'cbf', 'cbk')
DECISION_POINTS = ('', 'c', 'b', 'cb')
ACTION_NAMES = {'c': 'check', 'b': 'bet', 'f': 'fold', 'k': 'call'}


def legal_actions(history):
    if history == 'b' or history == 'cb':
        return ('f', 'k')
    return ('c', 'b')


def hand_payoff(cards, history):
    """Return Player 1's net profit for a completed hand."""
    if history == 'bf':
        return 1
    if history == 'cbf':
        return -1

    pot_profit = 1 if history == 'cc' else 2
    if cards[0] > cards[1]:
        return pot_profit
    return -pot_profit


class DecisionNode:
    def __init__(self):
        self.regrets = [0.0, 0.0]
        self.strategy_total = [0.0, 0.0]

    def current_strategy(self):
        positive_regrets = [max(0.0, r) for r in self.regrets]
        total = sum(positive_regrets)

        if total == 0:
            return [0.5, 0.5]
        return [r / total for r in positive_regrets]

    def average_strategy(self):
        total = sum(self.strategy_total)
        if total == 0:
            return [0.5, 0.5]
        return [x / total for x in self.strategy_total]


class PokerSolver:
    """Full-tree CFR. variant='cfr+' floors regrets at zero and weights the
    average strategy by iteration number (Tammelin, 2014)."""

    def __init__(self, variant='cfr'):
        if variant not in ('cfr', 'cfr+'):
            raise ValueError("variant must be 'cfr' or 'cfr+'")
        self.variant = variant
        self.nodes = {}
        for card in CARDS:
            for history in DECISION_POINTS:
                self.nodes[(card, history)] = DecisionNode()

    def cfr(self, cards, history, reach_p1, reach_p2,
            regret_updates, strategy_updates):
        if history in FINISHED_HANDS:
            return hand_payoff(cards, history)

        player = len(history) % 2
        key = (cards[player], history)
        strategy = self.nodes[key].current_strategy()

        # Evaluate both possible actions before changing the strategy.
        action_values = []
        for i, action in enumerate(legal_actions(history)):
            next_p1 = reach_p1
            next_p2 = reach_p2

            if player == 0:
                next_p1 *= strategy[i]
            else:
                next_p2 *= strategy[i]

            result = self.cfr(cards, history + action, next_p1, next_p2,
                              regret_updates, strategy_updates)
            action_values.append(result)

        expected = 0.0
        for i in range(2):
            expected += strategy[i] * action_values[i]

        if player == 0:
            my_reach = reach_p1
            opponent_reach = reach_p2
            sign = 1
        else:
            my_reach = reach_p2
            opponent_reach = reach_p1
            sign = -1  # Payoffs above are always from Player 1's view.

        for i in range(2):
            regret = sign * (action_values[i] - expected)
            regret_updates[key][i] += opponent_reach * regret / 6
            strategy_updates[key][i] += my_reach * strategy[i] / 6

        return expected

    def train(self, iterations=10000, report_every=500, verbose=True):
        results = []

        for iteration in range(1, iterations + 1):
            # CFR updates both players at once. CFR+ alternates: player 1's
            # regrets change before player 2's are computed, which is part of
            # why it converges faster.
            groups = ((0, 1),) if self.variant == 'cfr' else ((0,), (1,))
            weight = iteration if self.variant == 'cfr+' else 1
            for players in groups:
                regret_updates = {key: [0.0, 0.0] for key in self.nodes}
                strategy_updates = {key: [0.0, 0.0] for key in self.nodes}

                # Kuhn Poker only has six possible deals, so check all of them.
                for cards in ALL_DEALS:
                    self.cfr(cards, '', 1.0, 1.0, regret_updates, strategy_updates)

                for key, node in self.nodes.items():
                    if len(key[1]) % 2 not in players:
                        continue
                    for i in range(2):
                        node.regrets[i] += regret_updates[key][i]
                        if self.variant == 'cfr+':
                            node.regrets[i] = max(0.0, node.regrets[i])
                        node.strategy_total[i] += weight * strategy_updates[key][i]

            early = iteration in (1, 2, 5, 10, 20, 50, 100, 200)
            if early or iteration % report_every == 0 or iteration == iterations:
                value, exploitability = evaluate(self.get_policy())
                results.append((iteration, value, exploitability))
                if verbose:
                    print(f'{self.variant:4} iteration {iteration:6d} | EV {value:+.6f} | '
                          f'Exploitability {exploitability:.6f}')

        return results

    def get_policy(self):
        return {key: node.average_strategy() for key, node in self.nodes.items()}


def expected_value(player1_policy, player2_policy):
    def walk(cards, history):
        if history in FINISHED_HANDS:
            return hand_payoff(cards, history)

        player = len(history) % 2
        policy = player1_policy if player == 0 else player2_policy
        probabilities = policy[(cards[player], history)]

        value = 0.0
        for action, probability in zip(legal_actions(history), probabilities):
            value += probability * walk(cards, history + action)
        return value

    return sum(walk(cards, '') for cards in ALL_DEALS) / 6


def evaluate(policy):
    # Find each player's best possible response to the trained strategy.
    best_responses = []

    for player in (0, 1):
        keys = [key for key in policy if len(key[1]) % 2 == player]
        best_value = float('-inf')

        # Each player has 6 decision points with 2 actions: 2^6 = 64 policies.
        for choices in itertools.product((0, 1), repeat=len(keys)):
            candidate = dict(policy)
            for key, choice in zip(keys, choices):
                candidate[key] = [1 - choice, choice]

            if player == 0:
                value = expected_value(candidate, policy)
            else:
                value = -expected_value(policy, candidate)

            best_value = max(best_value, value)

        best_responses.append(best_value)

    game_value = expected_value(policy, policy)
    exploitability = sum(best_responses) / 2
    return game_value, exploitability


def equilibrium_alpha(policy):
    """Kuhn has a one-parameter family of equilibria (Kuhn, 1950).

    Player 1 bets the Jack with chance alpha in [0, 1/3], bets the King with
    3*alpha, and calls a bet with the Queen with alpha + 1/3. Every other
    choice is fixed. Return the alpha implied by the Jack, and the largest gap
    between the policy and the equilibrium with that alpha.
    """
    J, Q, K = CARDS
    alpha = policy[(J, '')][1]
    target = {
        (J, ''): alpha, (Q, ''): 0.0, (K, ''): 3 * alpha,      # P1 bets
        (J, 'cb'): 0.0, (Q, 'cb'): alpha + 1 / 3, (K, 'cb'): 1.0,  # P1 calls
        (J, 'c'): 1 / 3, (Q, 'c'): 0.0, (K, 'c'): 1.0,         # P2 bets after a check
        (J, 'b'): 0.0, (Q, 'b'): 1 / 3, (K, 'b'): 1.0,         # P2 calls a bet
    }
    gap = max(abs(policy[key][1] - value) for key, value in target.items())
    return alpha, gap


def play_against_ai(policy):
    balance = 0
    hand_number = 0

    while True:
        human = hand_number % 2
        cards = random.choice(ALL_DEALS)
        history = ''

        print(f'\nYour card: {CARD_NAMES[cards[human]]}')
        print(f'You are Player {human + 1}')

        while history not in FINISHED_HANDS:
            player = len(history) % 2
            moves = legal_actions(history)

            if player == human:
                while True:
                    options = '/'.join(ACTION_NAMES[action] for action in moves)
                    answer = input(f'{options}: ').strip().lower()
                    matching = [action for action in moves if ACTION_NAMES[action] == answer]
                    if matching:
                        action = matching[0]
                        break
                    print('Please enter one of the listed actions.')
            else:
                probabilities = policy[(cards[player], history)]
                action = random.choices(moves, weights=probabilities)[0]
                print('AI:', ACTION_NAMES[action])

            history += action

        gain = hand_payoff(cards, history)
        if human == 1:
            gain = -gain

        balance += gain
        if not history.endswith('f'):
            print('AI card:', CARD_NAMES[cards[1 - human]])
        print(f'You won/lost: {gain:+d} chips')
        print(f'Your total:   {balance:+d} chips')

        hand_number += 1
        if input('Play again? (y/n): ').strip().lower() != 'y':
            break


def save_results(policy, results, comparison):
    with open('strategy.csv', 'w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['card', 'history', 'action', 'probability'])

        for (card, history), probabilities in policy.items():
            for action, probability in zip(legal_actions(history), probabilities):
                writer.writerow([CARD_NAMES[card], history or 'start',
                                 ACTION_NAMES[action], probability])

    with open('training.csv', 'w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['variant', 'iteration', 'expected_value', 'exploitability'])
        for variant, rows in comparison.items():
            writer.writerows((variant,) + tuple(row) for row in rows)

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print('Install matplotlib if you want to save the training graph.')
        return

    for variant, rows in comparison.items():
        plt.plot([r[0] for r in rows], [r[2] for r in rows], label=variant.upper())
    plt.xscale('log')
    plt.yscale('log')
    plt.legend()
    plt.xlabel('Training iterations')
    plt.ylabel('Exploitability (chips per hand)')
    plt.title('Kuhn Poker CFR Training')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('convergence.png', dpi=160)
    plt.close()


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Solve Kuhn poker with CFR and CFR+.')
    parser.add_argument('--iterations', type=int, default=10000)
    parser.add_argument('--play', action='store_true', help='play against the CFR+ strategy')
    parser.add_argument('--no-save', action='store_true', help='do not write CSV and PNG files')
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error('--iterations must be positive')

    comparison, policies = {}, {}
    for variant in ('cfr', 'cfr+'):
        solver = PokerSolver(variant)
        comparison[variant] = solver.train(args.iterations, report_every=max(1, args.iterations // 20),
                                           verbose=False)
        policies[variant] = solver.get_policy()

    print(f"{'Variant':8} {'Iterations':>10} {'P1 value':>10} {'Exploitability':>15} {'alpha':>7} {'Gap':>9}")
    for variant, rows in comparison.items():
        iteration, value, exploitability = rows[-1]
        alpha, gap = equilibrium_alpha(policies[variant])
        print(f'{variant.upper():8} {iteration:10d} {value:+10.6f} {exploitability:15.7f} {alpha:7.4f} {gap:9.5f}')
    print(f"{'Theory':8} {'':10} {-1 / 18:+10.6f} {0:15.7f} {'0-1/3':>7}")

    policy = policies['cfr+']
    if not args.no_save:
        save_results(policy, comparison['cfr+'], comparison)

    print('\nCFR+ strategy (chance of the second action):')
    for (card, history), probabilities in policy.items():
        moves = legal_actions(history)
        descriptions = [f'{ACTION_NAMES[a]}: {p:.1%}' for a, p in zip(moves, probabilities)]
        print(CARD_NAMES[card], history or 'start', ', '.join(descriptions))

    if args.play:
        play_against_ai(policy)


if __name__ == '__main__':
    main()

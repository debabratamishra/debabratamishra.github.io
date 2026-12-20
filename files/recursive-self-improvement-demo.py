#!/usr/bin/env python3
"""
A toy model of model-level recursive self-improvement.

This is not a language model. It isolates the one mechanism that decides
whether a self-training loop compounds or collapses: the quality and
independence of the signal that selects what the next generation learns from.

Three regimes train the *same* starting policy on its *own* samples:

  1. verifier      : selection by true quality (STaR / RLVR style)
  2. self-judge    : selection by a judge that shares the policy's blind
                      spot: it over-rewards verbosity (self-rewarding style)
  3. rubric        : selection by explicit multi-criteria rubric that
                      penalises verbosity (DRACO style, simplified)

It also demonstrates, in miniature:
  4. per-step credit assignment (uniform GRPO advantage vs rubric-weighted)
  5. a rank-one self-edit of a weight matrix (SELFWRITE style, simplified)

Pure standard library. Run:  python3 recursive-self-improvement-demo.py
"""

import math
import random

random.seed(7)

# ---------------------------------------------------------------------------
# The "model": a distribution over response styles.
# Style i trades true quality for verbosity, the classic judge-pleasing axis.
# ---------------------------------------------------------------------------
STYLES = [
    {"quality": 0.95 - 0.045 * i, "verbosity": i / 11.0}
    for i in range(12)
]


def softmax(logits):
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    total = sum(exps)
    return [e / total for e in exps]


def expected(probs, key):
    return sum(p * s[key] for p, s in zip(probs, STYLES))


def run_regime(name, score_fn, generations=12, samples=600, keep=0.2, lr=2.2):
    """Self-train: sample from yourself, keep the best by score_fn, imitate."""
    logits = [0.0] * len(STYLES)
    history = []
    for gen in range(generations + 1):
        probs = softmax(logits)
        history.append(
            (gen, expected(probs, "quality"), expected(probs, "verbosity"))
        )
        if gen == generations:
            break
        # 1. Generate rollouts from the current policy.
        rollouts = random.choices(range(len(STYLES)), weights=probs, k=samples)
        # 2. Score them with this regime's signal (plus judge noise).
        scored = sorted(
            rollouts,
            key=lambda i: score_fn(STYLES[i]) + random.gauss(0, 0.03),
            reverse=True,
        )
        winners = scored[: int(samples * keep)]
        # 3. Update: move the policy toward the winners (rejection-sampling
        #    fine-tuning, the simplest form of self-training).
        freq = [winners.count(i) / len(winners) for i in range(len(STYLES))]
        logits = [logit + lr * (f - p) for logit, f, p in zip(logits, freq, probs)]
    print(f"\n{name}")
    print(f"{'gen':>4} {'true quality':>13} {'verbosity':>10}")
    for gen, quality, verbosity in history:
        if gen % 3 == 0:
            print(f"{gen:>4} {quality:>13.3f} {verbosity:>10.3f}")
    return history


def credit_assignment_demo():
    """Uniform advantage vs rubric-weighted per-step credit (DRACO, simplified)."""
    # A 20-step trajectory. Steps 4, 11, 17 actually decided the outcome;
    # the rubric judge cites them. Every other step is routine.
    decisive = {4, 11, 17}
    steps = list(range(20))
    quality = [0.95 if j in decisive else 0.45 for j in steps]

    advantage = 1.0  # trajectory-level GRPO advantage A_i
    # Baseline GRPO: every step gets the same advantage.
    uniform_mass = sum(advantage / len(steps) for j in decisive)
    # DRACO-style: reallocate the *same* total push by step quality.
    weights = [q for q in quality]
    draco_mass = sum(
        advantage * weights[j] / sum(weights) for j in decisive
    )
    print("\nPer-step credit assignment (share of total push on decisive steps)")
    print(f"  uniform GRPO advantage : {uniform_mass:.1%}")
    print(f"  rubric-weighted credit : {draco_mass:.1%}")
    print("  (same total push, same sign, only the allocation changes)")


def rank_one_self_edit_demo():
    """Project a failure direction out of a weight matrix (SELFWRITE, simplified)."""
    # W maps activations to outputs. One direction d in activation space is
    # associated with the model's wrong answers; the edit removes W's
    # response to d with a rank-one update:  W' = W (I - a d d^T)
    n = 6
    random.seed(3)
    W = [[random.gauss(0, 0.6) for _ in range(n)] for _ in range(n)]
    d = [random.gauss(0, 1) for _ in range(n)]
    norm = math.sqrt(sum(x * x for x in d))
    d = [x / norm for x in d]

    def apply(matrix, x):
        return [sum(row[j] * x[j] for j in range(n)) for row in matrix]

    # Gate set: inputs whose correct output ignores the failure direction.
    gate = []
    for _ in range(200):
        x = [random.gauss(0, 1) for _ in range(n)]
        proj = sum(a * b for a, b in zip(x, d))
        x_clean = [a - proj * b for a, b in zip(x, d)]
        gate.append((x, apply(W, x_clean)))

    def gate_error(matrix):
        return sum(
            sum((a - b) ** 2 for a, b in zip(apply(matrix, x), y))
            for x, y in gate
        ) / len(gate)

    alpha = 0.85  # partial projection: real edits are norm-capped and imperfect
    # W' = W - alpha * (W d) d^T, a rank-one edit, no gradient anywhere.
    Wd = apply(W, d)
    W_edited = [
        [W[i][j] - alpha * Wd[i] * d[j] for j in range(n)] for i in range(n)
    ]
    edit_norm = math.sqrt(
        sum((W_edited[i][j] - W[i][j]) ** 2 for i in range(n) for j in range(n))
    )
    w_norm = math.sqrt(sum(v * v for row in W for v in row))

    print("\nRank-one self-edit (activation-contrast projection)")
    print(f"  gate error before edit : {gate_error(W):.4f}")
    print(f"  gate error after edit  : {gate_error(W_edited):.4f}")
    print(f"  relative edit norm     : {edit_norm / w_norm:.3f}  (SELFWRITE caps this at 0.1 per module)")


if __name__ == "__main__":
    print("Self-training the same policy three ways (12 generations each)")
    run_regime(
        "1. Verifier-filtered self-training (score = true quality)",
        lambda s: s["quality"],
    )
    run_regime(
        "2. Self-judge with a verbosity blind spot (score = quality + 0.65*verbosity)",
        lambda s: s["quality"] + 0.65 * s["verbosity"],
    )
    run_regime(
        "3. Rubric judge (explicit criteria: correctness + completeness, verbosity penalised)",
        lambda s: 0.8 * s["quality"] + 0.2 * (1 - abs(s["verbosity"] - 0.35)),
    )
    credit_assignment_demo()
    rank_one_self_edit_demo()
    print(
        "\nTakeaway: the loop is identical in all three regimes. "
        "Only the selector changes, and it decides everything."
    )

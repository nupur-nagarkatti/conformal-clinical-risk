"""Conformal prediction for breast cancer diagnosis.

A classifier's probability is not a guarantee. Split conformal prediction turns
any classifier into one that outputs a *set* of diagnoses, with a provable
guarantee: the true diagnosis is in the set at least (1 - alpha) of the time.

When the set is {benign, malignant}, the model is saying "I'm not sure", and
the case can be deferred to a clinician instead of being silently misclassified.

Run:  python src/conformal.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
FIG_DIR.mkdir(exist_ok=True)

CLASS_NAMES = {0: "malignant", 1: "benign"}  # sklearn's encoding


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """The ceil((n+1)(1-alpha))/n empirical quantile of calibration scores.

    The (n+1) correction is what makes the coverage guarantee hold exactly in
    finite samples, not just asymptotically.
    """
    n = len(scores)
    level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return float(np.quantile(scores, level, method="higher"))


def nonconformity(probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Score = 1 - probability the model gave to the true class."""
    return 1.0 - probs[np.arange(len(labels)), labels]


def split_conformal(probs_cal, y_cal, probs_test, alpha):
    """Standard (marginal) split conformal prediction sets."""
    q = conformal_quantile(nonconformity(probs_cal, y_cal), alpha)
    return (1.0 - probs_test) <= q  # boolean matrix: [n_test, n_classes]


def mondrian_conformal(probs_cal, y_cal, probs_test, alpha):
    """Class-conditional (Mondrian) conformal prediction.

    Calibrates a separate threshold per true class, so coverage is guaranteed
    *within each class*. Clinically this matters: we want the guarantee to hold
    for malignant tumours specifically, not just on average.
    """
    sets = np.zeros_like(probs_test, dtype=bool)
    for k in range(probs_test.shape[1]):
        mask = y_cal == k
        q_k = conformal_quantile(nonconformity(probs_cal[mask], y_cal[mask]), alpha)
        sets[:, k] = (1.0 - probs_test[:, k]) <= q_k
    return sets


def evaluate(sets: np.ndarray, y: np.ndarray) -> dict:
    covered = sets[np.arange(len(y)), y]
    size = sets.sum(axis=1)
    out = {
        "coverage": covered.mean(),
        "avg_set_size": size.mean(),
        "deferred_rate": (size == 2).mean(),  # model says "not sure"
        "empty_rate": (size == 0).mean(),
    }
    for k, name in CLASS_NAMES.items():
        out[f"coverage_{name}"] = covered[y == k].mean()
    return out


def run_once(seed: int, alpha: float, X, y):
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.5, stratify=y, random_state=seed
    )
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=seed
    )
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=0.1))
    model.fit(X_train, y_train)
    p_cal, p_test = model.predict_proba(X_cal), model.predict_proba(X_test)

    naive_pred = p_test.argmax(axis=1)
    return {
        "accuracy": (naive_pred == y_test).mean(),
        "malignant_missed": ((naive_pred != y_test) & (y_test == 0)).sum(),
        "marginal": evaluate(split_conformal(p_cal, y_cal, p_test, alpha), y_test),
        "mondrian": evaluate(mondrian_conformal(p_cal, y_cal, p_test, alpha), y_test),
        "probs_test": p_test,
        "y_test": y_test,
        "mondrian_sets": mondrian_conformal(p_cal, y_cal, p_test, alpha),
    }


def summarize(results, key):
    rows = [r[key] for r in results]
    return {k: (np.mean([r[k] for r in rows]), np.std([r[k] for r in rows])) for k in rows[0]}


def main():
    X, y = load_breast_cancer(return_X_y=True)
    print(f"Wisconsin Diagnostic Breast Cancer: {X.shape[0]} tumours, {X.shape[1]} features")
    print(f"  malignant={np.sum(y == 0)}, benign={np.sum(y == 1)}\n")

    alpha = 0.02  # target: true diagnosis in the set >= 98% of the time
    seeds = range(200)
    results = [run_once(s, alpha, X, y) for s in seeds]

    acc = np.mean([r["accuracy"] for r in results])
    print(f"Plain classifier accuracy (mean of {len(seeds)} random splits): {acc:.3f}")
    print(f"Malignant tumours silently misclassified per split: "
          f"{np.mean([r['malignant_missed'] for r in results]):.2f}\n")

    print(f"Target coverage: {1 - alpha:.0%}")
    for key, label in [("marginal", "Split conformal"), ("mondrian", "Class-conditional conformal")]:
        s = summarize(results, key)
        print(f"{label}:")
        for k, (m, sd) in s.items():
            print(f"  {k:<22} {m:.3f} ± {sd:.3f}")
        print()

    # Figure 1: coverage vs target, across alpha
    alphas = np.array([0.01, 0.02, 0.05, 0.1, 0.15, 0.2])
    cov_marg, cov_mal_marg, cov_mal_mond, defer = [], [], [], []
    for a in alphas:
        rs = [run_once(s, a, X, y) for s in range(100)]
        cov_marg.append(np.mean([r["marginal"]["coverage"] for r in rs]))
        cov_mal_marg.append(np.mean([r["marginal"]["coverage_malignant"] for r in rs]))
        cov_mal_mond.append(np.mean([r["mondrian"]["coverage_malignant"] for r in rs]))
        defer.append(np.mean([r["mondrian"]["deferred_rate"] for r in rs]))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.plot(1 - alphas, 1 - alphas, "k--", lw=1, label="target (guarantee)")
    ax.plot(1 - alphas, cov_marg, "o-", label="split conformal: all tumours")
    ax.plot(1 - alphas, cov_mal_marg, "s-", label="split conformal: malignant only")
    ax.plot(1 - alphas, cov_mal_mond, "^-", label="class-conditional: malignant only")
    ax.set_xlabel("target coverage (1 − α)")
    ax.set_ylabel("observed coverage on held-out tumours")
    ax.set_title("Coverage holds where it's promised")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(1 - alphas, np.array(defer) * 100, "o-", color="tab:purple")
    ax.set_xlabel("target coverage (1 − α)")
    ax.set_ylabel("% of cases deferred to a clinician")
    ax.set_title("The price of a stronger guarantee")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "coverage_vs_target.png", dpi=150)

    # Figure 2: which cases get deferred? probability of malignancy vs set
    r = results[0]
    p_mal = r["probs_test"][:, 0]
    sets = r["mondrian_sets"]
    kind = np.where(sets.sum(1) == 2, "deferred (both)", np.where(sets[:, 0], "malignant", "benign"))
    fig, ax = plt.subplots(figsize=(9.5, 3.2))
    colors = {"benign": "tab:green", "malignant": "tab:red", "deferred (both)": "tab:orange"}
    rng = np.random.default_rng(0)
    for k, c in colors.items():
        m = kind == k
        ax.scatter(p_mal[m], rng.uniform(-0.3, 0.3, m.sum()) + (r["y_test"][m] == 0),
                   c=c, label=k, s=22, alpha=0.8, edgecolor="none")
    ax.set_yticks([0, 1], ["truly benign", "truly malignant"])
    ax.set_xlabel("model's predicted probability of malignancy")
    ax.set_title(f"Prediction sets on one test split (target coverage {1 - alpha:.0%})")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "prediction_sets.png", dpi=150)
    print(f"Figures saved to {FIG_DIR}")


if __name__ == "__main__":
    main()

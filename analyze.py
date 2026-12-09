"""Aggregate results into tables (CSV/LaTeX) and figures.

  python analyze.py --model qwen/qwen3.8-27b --dataset dabench
"""
import argparse, json, os, itertools
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binomtest

ROOT = os.path.dirname(os.path.abspath(__file__))
NAMES = {"cot": "CoT (no execution)", "json": "JSON actions", "codeact": "CodeAct"}
COLORS = {"cot": "#9aa5b1", "json": "#e0a040", "codeact": "#2f6fb0"}


def load(model, dataset, tag=""):
    d = os.path.join(ROOT, "results", model.replace("/", "_"), dataset)
    out = {}
    for m in ["cot", "json", "codeact"]:
        p = os.path.join(d, f"{m}{'_' + tag if tag else ''}.jsonl")
        if os.path.exists(p):
            out[m] = pd.DataFrame([json.loads(l) for l in open(p, encoding="utf-8")]).drop_duplicates("id").set_index("id")
    return out, d


def boot_ci(x, n=5000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    s = rng.choice(x, (n, len(x))).mean(1)
    return np.percentile(s, 2.5), np.percentile(s, 97.5)


def mcnemar(a, b):
    """Exact McNemar test on paired booleans."""
    b01 = int(((~a) & b).sum()); b10 = int((a & ~b).sum())
    p = binomtest(b01, b01 + b10, 0.5).pvalue if b01 + b10 else 1.0
    return b10, b01, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen/qwen3.8-27b")
    ap.add_argument("--dataset", default="dabench")
    a = ap.parse_args()
    R, d = load(a.model, a.dataset)
    common = sorted(set.intersection(*[set(df.index) for df in R.values()]))
    print(f"{len(common)} questions answered by all methods: {list(R)}")
    rows = []
    for m, df in R.items():
        x = df.loc[common]
        lo, hi = boot_ci(x.correct)
        tok = x.prompt_tokens + x.completion_tokens
        acts = x.actions.sum()
        rows.append({"method": NAMES[m], "n": len(x), "acc": x.correct.mean(), "ci_lo": lo, "ci_hi": hi,
                     "partial": x.frac.mean(), "tokens_mean": tok.mean(), "llm_calls_mean": x.llm_calls.mean(),
                     "actions_mean": x.actions.mean(),
                     "action_error_rate": (x.action_errors.sum() / acts) if acts else np.nan,
                     "q_with_error": (x.action_errors > 0).mean(),
                     "recovered_given_error": (x[x.action_errors > 0].correct.mean() if (x.action_errors > 0).any() else np.nan),
                     "no_final": (x.stop_reason != "answer").mean(), "seconds_mean": x.seconds.mean(),
                     **{f"acc_{lv}": x[x.level == lv].correct.mean() for lv in ["easy", "medium", "hard"]}})
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(d, "summary.csv"), index=False)
    pd.set_option("display.width", 200)
    print(T.round(3).T)
    print("\nPaired exact McNemar (A right & B wrong, A wrong & B right, p):")
    tests = []
    for m1, m2 in itertools.combinations(R, 2):
        b10, b01, p = mcnemar(R[m1].loc[common].correct.values.astype(bool), R[m2].loc[common].correct.values.astype(bool))
        tests.append({"A": m1, "B": m2, "A_only": b10, "B_only": b01, "p": p}); print(f"  {m1} vs {m2}: {b10} / {b01}, p={p:.4f}")
    pd.DataFrame(tests).to_csv(os.path.join(d, "mcnemar.csv"), index=False)

    figdir = os.path.join(d, "figs"); os.makedirs(figdir, exist_ok=True)
    ms = list(R)
    # Fig 1: accuracy with CI + by level
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2), gridspec_kw={"width_ratios": [1, 1.6]})
    for i, m in enumerate(ms):
        r = T.iloc[i]
        ax[0].bar(i, r.acc * 100, color=COLORS[m], yerr=[[100 * (r.acc - r.ci_lo)], [100 * (r.ci_hi - r.acc)]], capsize=4)
        ax[0].text(i, r.acc * 100 + 3, f"{r.acc*100:.0f}%", ha="center", va="bottom", fontsize=9)
    ax[0].set_xticks(range(len(ms)), [NAMES[m].split(" (")[0] for m in ms]); ax[0].set_ylim(0, 110)
    ax[0].set_ylabel("Accuracy (%)"); ax[0].set_title("Accuracy (95% bootstrap CI)", fontsize=10)
    w = 0.8 / len(ms)
    for i, m in enumerate(ms):
        vals = [T.iloc[i][f"acc_{lv}"] * 100 for lv in ["easy", "medium", "hard"]]
        ax[1].bar(np.arange(3) + (i - (len(ms) - 1) / 2) * w, vals, w, color=COLORS[m], label=NAMES[m].split(" (")[0])
    ax[1].set_xticks(range(3), ["easy", "medium", "hard"]); ax[1].set_ylim(0, 110); ax[1].legend(fontsize=8, frameon=False)
    ax[1].set_title("Accuracy by difficulty", fontsize=10)
    for x in ax:
        x.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(figdir, "accuracy.pdf")); fig.savefig(os.path.join(figdir, "accuracy.png"), dpi=200)

    # Fig 2: cost vs accuracy
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    for i, m in enumerate(ms):
        r = T.iloc[i]
        ax.scatter(r.tokens_mean, r.acc * 100, s=90, color=COLORS[m]); ax.annotate(NAMES[m].split(" (")[0], (r.tokens_mean, r.acc * 100), xytext=(6, -12), textcoords="offset points", fontsize=9)
    ax.set_xlabel("Tokens per question (mean)"); ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 105); ax.set_xlim(0, None)
    ax.spines[["top", "right"]].set_visible(False); fig.tight_layout()
    fig.savefig(os.path.join(figdir, "cost.pdf")); fig.savefig(os.path.join(figdir, "cost.png"), dpi=200)

    # Fig 3: accuracy as a function of the step budget (answer found within k LLM turns)
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    K = range(1, 11)
    for m in ms:
        x = R[m].loc[common]
        if m == "cot":
            ax.axhline(x.correct.mean() * 100, color=COLORS[m], ls="--", label=NAMES[m].split(" (")[0]); continue
        nsteps = x.steps.apply(len)
        ok = x.correct & (x.stop_reason == "answer")
        ax.plot(list(K), [100 * (ok & (nsteps <= k)).mean() for k in K], marker="o", ms=3, color=COLORS[m], label=NAMES[m].split(" (")[0])
    ax.set_xlabel("Turn budget k"); ax.set_ylabel("Solved within k turns (%)"); ax.set_ylim(0, 105)
    ax.legend(fontsize=8, frameon=False); ax.spines[["top", "right"]].set_visible(False); fig.tight_layout()
    fig.savefig(os.path.join(figdir, "budget.pdf")); fig.savefig(os.path.join(figdir, "budget.png"), dpi=200)
    print("figures ->", figdir)


if __name__ == "__main__":
    main()

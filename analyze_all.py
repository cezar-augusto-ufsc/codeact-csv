"""Combined analysis across models/datasets + ablation; writes paper tables/figures/macros.

  python analyze_all.py
"""
import glob, itertools, json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyze import boot_ci, mcnemar

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "paper"); FIG = os.path.join(OUT, "figs"); os.makedirs(FIG, exist_ok=True)
MODELS = [("openai_gpt-oss-20b_native", "gpt-oss-20b"), ("openai_gpt-oss-120b_native", "gpt-oss-120b")]
METH = ["cot", "json", "codeact"]
LBL = {"cot": "CoT", "json": "JSON tools", "codeact": "CodeAct"}
COL = {"cot": "#9aa5b1", "json": "#e0a040", "codeact": "#2f6fb0"}
ABST = ("can't", "cannot", "unable", "sorry", "nan")


def load(mdir, ds, m):
    p = os.path.join(ROOT, "results", mdir, ds, f"{m}.jsonl")
    if not os.path.exists(p):
        return None
    df = pd.DataFrame([json.loads(l) for l in open(p, encoding="utf-8")]).drop_duplicates("id").set_index("id")
    df["tokens"] = df.prompt_tokens + df.completion_tokens
    df["malformed"] = df.steps.apply(lambda st: sum("malformed" in str(x.get("observation", "")) for x in st))
    df["exec_err"] = df.action_errors - df.malformed
    df["abstain"] = df.answer.fillna("").str.lower().apply(lambda a: any(w in a for w in ABST))
    return df


def summarize(ds):
    rows, tests, per = [], [], {}
    for mdir, mname in MODELS:
        R = {m: load(mdir, ds, m) for m in METH}
        R = {k: v for k, v in R.items() if v is not None}
        if len(R) < 3:
            continue
        common = sorted(set.intersection(*[set(v.index) for v in R.values()]))
        per[mname] = (R, common)
        for m in METH:
            x = R[m].loc[common]; lo, hi = boot_ci(x.correct)
            acts = x.actions.sum()
            rows.append({"dataset": ds, "model": mname, "method": m, "n": len(x), "acc": x.correct.mean(), "lo": lo, "hi": hi,
                         "partial": x.frac.mean(), "tokens": x.tokens.mean(), "tokens_med": x.tokens.median(),
                         "calls": x.llm_calls.mean(), "actions": x.actions.mean(),
                         "err_rate": x.action_errors.sum() / acts if acts else np.nan,
                         "q_err": (x.action_errors > 0).mean(), "malformed": x.malformed.sum() / acts if acts else np.nan,
                         "exec_err": x.exec_err.sum() / acts if acts else np.nan, "abstain": x.abstain.mean(),
                         "acc_given_err": x[x.action_errors > 0].correct.mean() if (x.action_errors > 0).any() else np.nan,
                         **{f"acc_{lv}": x[x.level == lv].correct.mean() for lv in ["easy", "medium", "hard"]}})
        for a, b in itertools.combinations(METH, 2):
            n10, n01, p = mcnemar(R[a].loc[common].correct.values.astype(bool), R[b].loc[common].correct.values.astype(bool))
            tests.append({"dataset": ds, "model": mname, "A": a, "B": b, "A_only": n10, "B_only": n01, "p": p})
    return pd.DataFrame(rows), pd.DataFrame(tests), per


def fig_main(T, ds):
    models = list(dict.fromkeys(T.model))
    if not models:
        return
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    w = 0.26
    for j, m in enumerate(METH):
        sub = T[T.method == m].set_index("model").loc[models]
        xs = np.arange(len(models)) + (j - 1) * w
        ax[0].bar(xs, sub.acc * 100, w, color=COL[m], label=LBL[m],
                  yerr=[100 * (sub.acc - sub.lo), 100 * (sub.hi - sub.acc)], capsize=2, error_kw={"lw": 0.8})
        ax[1].bar(xs, sub.tokens / 1000, w, color=COL[m], label=LBL[m])
        for x, v in zip(xs, sub.acc * 100):
            ax[0].text(x, 2, f"{v:.0f}", ha="center", va="bottom", fontsize=7, color="white" if v > 12 else "black")
    for a, t in zip(ax, ["Accuracy (%) with 95% CI", "Tokens per question (thousands)"]):
        a.set_xticks(range(len(models)), models); a.set_title(t, fontsize=9); a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylim(0, 105); ax[0].legend(fontsize=7, frameon=False, loc="upper left", ncol=3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"main_{ds}.pdf")); fig.savefig(os.path.join(FIG, f"main_{ds}.png"), dpi=200)
    plt.close(fig)


def fig_levels_budget(T, per, ds):
    models = list(per)
    if not models:
        return
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    m0 = models[-1]
    sub = T[(T.model == m0)].set_index("method")
    w = 0.26
    for j, m in enumerate(METH):
        ax[0].bar(np.arange(3) + (j - 1) * w, [sub.loc[m, f"acc_{lv}"] * 100 for lv in ["easy", "medium", "hard"]], w, color=COL[m], label=LBL[m])
    ax[0].set_xticks(range(3), ["easy", "medium", "hard"]); ax[0].set_ylim(0, 105); ax[0].set_title(f"Accuracy by difficulty ({m0})", fontsize=9)
    ax[0].legend(fontsize=7, frameon=False, ncol=3, loc="upper right")
    for mname, ls in zip(models, ["--", "-"]):
        R, common = per[mname]
        for m in ["json", "codeact"]:
            x = R[m].loc[common]; ok = x.correct & (x.stop_reason == "answer"); n = x.llm_calls
            ax[1].plot(range(1, 11), [100 * (ok & (n <= k)).mean() for k in range(1, 11)], ls=ls, color=COL[m], marker="o", ms=2.5,
                       label=f"{LBL[m]} ({mname})")
    ax[1].set_xlabel("budget k (LLM calls)", fontsize=8); ax[1].set_title("Solved within k calls (%)", fontsize=9)
    ax[1].set_ylim(0, 105); ax[1].legend(fontsize=6, frameon=False)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"levels_budget_{ds}.pdf")); fig.savefig(os.path.join(FIG, f"levels_budget_{ds}.png"), dpi=200)
    plt.close(fig)


def ablation(ds):
    rows = []
    for mdir, mname in MODELS:
        a, b = load(mdir, ds, "codeact"), None
        p = os.path.join(ROOT, "results", mdir, ds, "codeact_noerr.jsonl")
        if a is None or not os.path.exists(p):
            continue
        b = pd.DataFrame([json.loads(l) for l in open(p, encoding="utf-8")]).drop_duplicates("id").set_index("id")
        common = sorted(set(a.index) & set(b.index))
        a, b = a.loc[common], b.loc[common]
        n10, n01, pv = mcnemar(a.correct.values.astype(bool), b.correct.values.astype(bool))
        e = a.action_errors > 0
        rows.append({"dataset": ds, "model": mname, "n": len(common), "acc_feedback": a.correct.mean(), "acc_nofeedback": b.correct.mean(),
                     "n_with_error": int(e.sum()), "acc_err_feedback": a[e].correct.mean() if e.any() else np.nan,
                     "acc_err_nofeedback": b[e].correct.mean() if e.any() else np.nan,
                     "calls_feedback": a.llm_calls.mean(), "calls_nofeedback": b.llm_calls.mean(), "only_fb": n10, "only_nofb": n01, "p": pv})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    allT, allS, allA = [], [], []
    for ds in ["dabench", "ptbr"]:
        T, S, per = summarize(ds)
        if len(T):
            fig_main(T, ds); fig_levels_budget(T, per, ds)
        allT.append(T); allS.append(S); allA.append(ablation(ds))
    T, S, A = pd.concat(allT), pd.concat(allS), pd.concat(allA)
    T.to_csv(os.path.join(OUT, "summary_all.csv"), index=False); S.to_csv(os.path.join(OUT, "mcnemar_all.csv"), index=False)
    A.to_csv(os.path.join(OUT, "ablation_all.csv"), index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    print(T.round(3).to_string()); print(S.round(4).to_string()); print(A.round(3).to_string())

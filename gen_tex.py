"""Generate LaTeX tables and macros from paper/summary_all.csv etc."""
import json, os
import pandas as pd
P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper")
T = pd.read_csv(os.path.join(P, "summary_all.csv"))
S = pd.read_csv(os.path.join(P, "mcnemar_all.csv"))
A = pd.read_csv(os.path.join(P, "ablation_all.csv")) if os.path.getsize(os.path.join(P, "ablation_all.csv")) > 2 else pd.DataFrame()
L = {"cot": "CoT", "json": "JSON tools", "codeact": "CodeAct"}


def pct(x):
    return "--" if pd.isna(x) else f"{100 * x:.0f}"


def table(ds, caption, label):
    sub = T[T.dataset == ds]
    if sub.empty:
        return ""
    rows = []
    for model in dict.fromkeys(sub.model):
        s = sub[sub.model == model]
        for i, r in enumerate(s.itertuples()):
            best = r.acc == s.acc.max()
            acc = f"\\textbf{{{pct(r.acc)}}}" if best else pct(r.acc)
            rows.append(("\\multirow{3}{*}{" + model + f" (n={r.n})}}" if i == 0 else "") +
                        f" & {L[r.method]} & {acc} [{pct(r.lo)},{pct(r.hi)}] & {pct(r.partial)} & {r.tokens/1000:.1f} & {r.calls:.1f} & "
                        f"{pct(r.err_rate) if r.method != 'cot' else '--'} & {pct(r.abstain)} \\\\")
        rows.append("\\midrule")
    rows = rows[:-1]
    return ("\\begin{table*}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}\n"
            f"\\caption{{{caption}}}\\label{{{label}}}\n"
            "\\begin{tabular}{@{}llcccccc@{}}\\toprule\n"
            "Model & Method & Acc.\\,\\% [95\\% CI] & Part.\\,\\% & kTok & Calls & Err.\\,\\% & Abst.\\,\\% \\\\\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table*}\n")


with open(os.path.join(P, "tables.tex"), "w") as f:
    f.write(table("dabench", "InfiAgent-DABench subset. Acc.: all sub-answers correct; Part.: fraction of correct sub-answers; kTok: tokens per question (thousands); Calls: LLM calls per question; Err.: fraction of actions that failed; Abst.: answers that decline or return NaN.", "tab:dab"))
    f.write(table("ptbr", "Portuguese questions over Brazilian open data (same columns as Table~\\ref{tab:dab}).", "tab:pt"))
    if len(S):
        f.write("\\begin{table}[t]\\centering\\footnotesize\n\\caption{Exact McNemar tests on paired outcomes. $n_{A}$ ($n_{B}$): questions solved only by A (B).}\\label{tab:mcnemar}\n"
                "\\begin{tabular}{@{}llccc@{}}\\toprule Data / model & A vs.\\ B & $n_A$ & $n_B$ & $p$ \\\\\\midrule\n")
        for r in S.itertuples():
            f.write(f"{'DAB' if r.dataset=='dabench' else 'PT'} / {r.model} & {L[r.A]} vs.\\ {L[r.B]} & {r.A_only} & {r.B_only} & {r.p:.3f} \\\\\n")
        f.write("\\bottomrule\\end{tabular}\\end{table}\n")
    if len(A):
        f.write("\\begin{table}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}\n\\caption{Error-feedback ablation for CodeAct. Episodes without errors are identical in both conditions (deterministic decoding and caching).}\\label{tab:abl}\n"
                "\\begin{tabular}{@{}lccccc@{}}\\toprule Data / model & \\multicolumn{2}{c}{Acc.\\,\\%} & \\#err. & \\multicolumn{2}{c}{Acc.\\,\\% \\textbar{} err.} \\\\ & fb & no fb & ep. & fb & no fb \\\\\\midrule\n")
        for r in A.itertuples():
            f.write(f"{'DAB' if r.dataset=='dabench' else 'PT'} / {r.model} (n={r.n}) & {pct(r.acc_feedback)} & {pct(r.acc_nofeedback)} & {r.n_with_error} & {pct(r.acc_err_feedback)} & {pct(r.acc_err_nofeedback)} \\\\\n")
        f.write("\\bottomrule\\end{tabular}\\end{table}\n")
print(open(os.path.join(P, "tables.tex")).read()[:600])

# ---- macros for the prose ----
MK = {"gpt-oss-20b": "S", "gpt-oss-120b": "L"}
DK = {"dabench": "D", "ptbr": "P"}
NK = {"cot": "Cot", "json": "Json", "codeact": "Code"}
lines = []
for r in T.itertuples():
    k = DK[r.dataset] + MK.get(r.model, "X") + NK[r.method]
    lines += [f"\\newcommand{{\\acc{k}}}{{{pct(r.acc)}\\%}}", f"\\newcommand{{\\ci{k}}}{{[{pct(r.lo)},{pct(r.hi)}]}}",
              f"\\newcommand{{\\tok{k}}}{{{r.tokens/1000:.1f}k}}", f"\\newcommand{{\\calls{k}}}{{{r.calls:.1f}}}",
              f"\\newcommand{{\\hard{k}}}{{{pct(r.acc_hard)}\\%}}", f"\\newcommand{{\\easy{k}}}{{{pct(r.acc_easy)}\\%}}",
              f"\\newcommand{{\\med{k}}}{{{pct(r.acc_medium)}\\%}}", f"\\newcommand{{\\abst{k}}}{{{pct(r.abstain)}\\%}}",
              f"\\newcommand{{\\err{k}}}{{{pct(r.err_rate)}\\%}}", f"\\newcommand{{\\malf{k}}}{{{pct(r.malformed)}\\%}}",
              f"\\newcommand{{\\n{k}}}{{{r.n}}}"]
for r in S.itertuples():
    k = DK[r.dataset] + MK.get(r.model, "X") + NK[r.A] + NK[r.B]
    lines += [f"\\newcommand{{\\p{k}}}{{{r.p:.3f}}}", f"\\newcommand{{\\nA{k}}}{{{r.A_only}}}", f"\\newcommand{{\\nB{k}}}{{{r.B_only}}}"]
for r in A.itertuples() if len(A) else []:
    k = DK[r.dataset] + MK.get(r.model, "X")
    lines += [f"\\newcommand{{\\ablFb{k}}}{{{pct(r.acc_feedback)}\\%}}", f"\\newcommand{{\\ablNo{k}}}{{{pct(r.acc_nofeedback)}\\%}}",
              f"\\newcommand{{\\ablN{k}}}{{{r.n_with_error}}}", f"\\newcommand{{\\ablErrFb{k}}}{{{pct(r.acc_err_feedback)}\\%}}",
              f"\\newcommand{{\\ablErrNo{k}}}{{{pct(r.acc_err_nofeedback)}\\%}}", f"\\newcommand{{\\ablP{k}}}{{{r.p:.3f}}}"]
open(os.path.join(P, "auto_macros.tex"), "w").write("\n".join(lines) + "\n")
print(len(lines), "macros")

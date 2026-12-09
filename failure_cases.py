"""List discordant/failed questions with answers and error snippets, for qualitative analysis."""
import json, os, sys
from analyze_all import load, MODELS, METH
ROOT = os.path.dirname(os.path.abspath(__file__))
out = []
for ds in ["dabench", "ptbr"]:
    for mdir, mname in MODELS:
        R = {m: load(mdir, ds, m) for m in METH}
        if any(v is None for v in R.values()):
            continue
        ids = sorted(set.intersection(*[set(v.index) for v in R.values()]))
        for i in ids:
            ok = {m: bool(R[m].loc[i].correct) for m in METH}
            if ok["json"] == ok["codeact"] and ok["codeact"]:
                continue
            r = R["codeact"].loc[i]
            out.append(f"### {ds} / {mname} / q{i} ({r.level}) — " + ", ".join(f"{m}={'OK' if ok[m] else 'x'}" for m in METH))
            out.append(f"Q: {r.question[:300]}")
            out.append(f"gold: {[(d['name'], d['gold']) for d in r.details]}")
            for m in METH:
                x = R[m].loc[i]
                out.append(f"- {m}: calls={x.llm_calls} err={x.action_errors} stop={x.stop_reason} ans={str(x.answer)[:160]!r}")
                if m != "cot":
                    for s in x.steps:
                        if s.get("ok") is False:
                            out.append(f"    err-obs: {str(s.get('observation'))[:200]!r}")
            out.append("")
open(os.path.join(ROOT, "paper", "failure_cases.md"), "w").write("\n".join(out))
print("\n".join(out)[:4000])

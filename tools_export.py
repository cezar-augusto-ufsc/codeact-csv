"""Export code, per-question results and sample traces to the shared project folder."""
import glob, json, os, shutil, sys
DST = sys.argv[1] if len(sys.argv) > 1 else "/mnt/project-files/trabalho-final/"
ROOT = os.path.dirname(os.path.abspath(__file__))
os.makedirs(DST, exist_ok=True)
# code
cd = os.path.join(DST, "code"); os.makedirs(cd, exist_ok=True)
for f in glob.glob(os.path.join(ROOT, "src/csvagent/*.py")) + [os.path.join(ROOT, x) for x in
          ["run_suite.py", "run_experiment.py", "analyze.py", "app.py", "README.md", "requirements.txt", "data/ptbr/build_questions.py"]]:
    shutil.copy(f, cd)
# results
rd = os.path.join(DST, "results"); os.makedirs(rd, exist_ok=True)
import pandas as pd
rows = []
for f in glob.glob(os.path.join(ROOT, "results/*/*/*.jsonl")):
    model, ds = f.split(os.sep)[-3:-1]; meth = os.path.basename(f)[:-6]
    if "smoke" in meth:
        continue
    for l in open(f, encoding="utf-8"):
        r = json.loads(l)
        rows.append({"model": model, "dataset": ds, "method": meth, "id": r["id"], "level": r.get("level"),
                     "correct": r["correct"], "partial": r["frac"], "llm_calls": r["llm_calls"], "actions": r["actions"],
                     "action_errors": r["action_errors"], "tokens": r["prompt_tokens"] + r["completion_tokens"],
                     "seconds": round(r["seconds"], 1), "stop": r["stop_reason"], "answer": r["answer"],
                     "gold": json.dumps([[d["name"], d["gold"]] for d in r["details"]], ensure_ascii=False)})
pd.DataFrame(rows).to_csv(os.path.join(rd, "per_question.csv"), index=False)
for d in glob.glob(os.path.join(ROOT, "results/*/*")):
    tag = "__".join(d.split(os.sep)[-2:])
    for f in glob.glob(os.path.join(d, "*.csv")) + glob.glob(os.path.join(d, "figs/*.png")):
        shutil.copy(f, os.path.join(rd, f"{tag}__{os.path.basename(f)}"))
# traces
td = os.path.join(DST, "traces"); os.makedirs(td, exist_ok=True)
for spec in sys.argv[2:]:  # model/dataset:id
    md, qid = spec.split(":")
    out = {}
    for f in glob.glob(os.path.join(ROOT, "results", md, "*.jsonl")):
        meth = os.path.basename(f)[:-6]
        if "smoke" in meth:
            continue
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            if str(r["id"]) == qid:
                out[meth] = r
    json.dump(out, open(os.path.join(td, f"{md.replace('/', '__')}__q{qid}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
print("exported to", DST, len(rows), "rows")

"""Run one method over a question set and save per-question traces (resumable).

Examples:
  python run_experiment.py --method codeact --dataset dabench --limit 5
  python run_experiment.py --method json --dataset dabench
  python run_experiment.py --method codeact --dataset ptbr --no-error-feedback --tag noerr
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from csvagent.llm import LLM
from csvagent.agents import AGENTS
from csvagent.evaluate import score

ROOT = os.path.dirname(os.path.abspath(__file__))


def load_dataset(name):
    if name == "dabench":
        d = os.path.join(ROOT, "data", "dabench")
        ids = set(json.load(open(os.path.join(d, "subset50_ids.json"))))
        qs = [json.loads(l) for l in open(os.path.join(d, "da-dev-questions.jsonl"))]
        labels = {json.loads(l)["id"]: json.loads(l)["common_answers"] for l in open(os.path.join(d, "da-dev-labels.jsonl"))}
        out = []
        for q in qs:
            if q["id"] in ids:
                q["gold"] = labels[q["id"]]; q["csv"] = os.path.join(d, "tables", q["file_name"]); out.append(q)
        return out
    if name == "ptbr":
        d = os.path.join(ROOT, "data", "ptbr")
        out = [json.loads(l) for l in open(os.path.join(d, "questions.jsonl"), encoding="utf-8")]
        for q in out:
            q["csv"] = os.path.join(d, "tables", q["file_name"])
        return out
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=list(AGENTS), required=True)
    ap.add_argument("--dataset", default="dabench")
    ap.add_argument("--model", default=os.environ.get("LLM_MODEL", "qwen/qwen3.8-27b"))
    ap.add_argument("--max-steps", type=int, default=10)
    ap.add_argument("--no-error-feedback", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    llm = LLM(model=a.model)
    kw = {} if a.method == "cot" else {"max_steps": a.max_steps, "error_feedback": not a.no_error_feedback}
    agent = AGENTS[a.method](llm, **kw)
    qs = load_dataset(a.dataset)[: a.limit]
    outdir = os.path.join(ROOT, "results", a.model.replace("/", "_"), a.dataset)
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, f"{a.method}{'_' + a.tag if a.tag else ''}.jsonl")
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")}
    n_ok = n = 0
    for q in qs:
        if q["id"] in done:
            continue
        try:
            tr = agent.run(q, q["csv"])
        except Exception as e:
            print(f"[{q['id']}] ERROR {e}", flush=True)
            if "Rate limit too long" in str(e):
                break
            continue
        ok, frac, det = score(tr["answer"], q["gold"])
        rec = {"id": q["id"], "level": q.get("level"), "question": q["question"], "correct": ok, "frac": frac,
               "details": det, **tr}
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        n += 1; n_ok += ok
        print(f"[{q['id']}] {a.method} ok={ok} frac={frac:.2f} steps={len(tr['steps'])} "
              f"tok={tr['prompt_tokens'] + tr['completion_tokens']} stop={tr['stop_reason']}", flush=True)
    print(f"done: {n_ok}/{n} new correct -> {out}")


if __name__ == "__main__":
    main()

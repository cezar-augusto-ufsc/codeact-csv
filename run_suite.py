"""Run all methods question by question (so partial runs stay paired), resumable.

  python run_suite.py --model qwen/qwen3.8-27b --dataset dabench --subset subset30_ids.json
  python run_suite.py --model openai/gpt-oss-120b --reasoning-effort low
  python run_suite.py --methods codeact --no-error-feedback --tag noerr   # ablation
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from csvagent.llm import LLM
from csvagent.agents import AGENTS, NATIVE_AGENTS
from csvagent.evaluate import score
from run_experiment import load_dataset, ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen/qwen3.8-27b")
    ap.add_argument("--dataset", default="dabench")
    ap.add_argument("--subset", default="subset30_ids.json")
    ap.add_argument("--order", default=None, help="JSON list of ids (run in this order); overrides --subset")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--methods", default="cot,json,codeact")
    ap.add_argument("--max-steps", type=int, default=10)
    ap.add_argument("--no-error-feedback", action="store_true")
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--native-tools", action="store_true", help="act through the API's function-calling channel")
    ap.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1"))
    a = ap.parse_args()
    extra = {"reasoning_effort": a.reasoning_effort} if a.reasoning_effort else None
    llm = LLM(model=a.model, base_url=a.base_url, extra=extra)
    llm_cot = LLM(model=a.model, base_url=a.base_url, max_tokens=2048, extra=extra)
    qs = load_dataset(a.dataset)
    if a.order:
        order = json.load(open(os.path.join(ROOT, "data", a.dataset, a.order)))[: a.limit]
        byid = {q["id"]: q for q in qs}
        qs = [byid[i] for i in order]
    elif a.dataset == "dabench" and a.subset:
        ids = set(json.load(open(os.path.join(ROOT, "data", "dabench", a.subset))))
        qs = [q for q in qs if q["id"] in ids]
    outdir = os.path.join(ROOT, "results", a.model.replace("/", "_") + ("_native" if a.native_tools else ""), a.dataset)
    os.makedirs(outdir, exist_ok=True)
    methods = a.methods.split(",")
    agents, paths, done = {}, {}, {}
    for m in methods:
        kw = {} if m == "cot" else {"max_steps": a.max_steps, "error_feedback": not a.no_error_feedback}
        agents[m] = (NATIVE_AGENTS if a.native_tools else AGENTS)[m](llm_cot if m == "cot" else llm, **kw)
        paths[m] = os.path.join(outdir, f"{m}{'_' + a.tag if a.tag else ''}.jsonl")
        done[m] = {json.loads(l)["id"] for l in open(paths[m], encoding="utf-8")} if os.path.exists(paths[m]) else set()
    for q in qs:
        for m in methods:
            if q["id"] in done[m]:
                continue
            try:
                tr = agents[m].run(q, q["csv"])
            except Exception as e:
                print(f"[{q['id']}] {m} ERROR {str(e)[:300]}", flush=True)
                if "Rate limit too long" in str(e) or "tokens per day" in str(e).lower():
                    print("Daily quota reached; stopping. Re-run later to resume."); return
                continue
            ok, frac, det = score(tr["answer"], q["gold"])
            rec = {"id": q["id"], "level": q.get("level"), "question": q["question"], "correct": ok, "frac": frac,
                   "details": det, "model": a.model, **tr}
            with open(paths[m], "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            print(f"[{q['id']}] {m:8s} ok={ok!s:5} frac={frac:.2f} calls={tr['llm_calls']} "
                  f"tok={tr['prompt_tokens'] + tr['completion_tokens']} err={tr['action_errors']} stop={tr['stop_reason']}", flush=True)


if __name__ == "__main__":
    main()

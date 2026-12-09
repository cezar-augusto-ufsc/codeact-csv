# CodeAct CSV Analyst

**Code or tools? A controlled comparison of action spaces for LLM data-analysis agents.**
Final project for the graduate course on Generative AI (2026).

An LLM agent answers natural-language questions about a CSV file. We compare three agents that
share the same LLM, the same prompt context (schema + first rows) and the same answer protocol, and
differ **only in how they act on the data**:

| Agent | Action space | Inspired by |
|---|---|---|
| `cot` | none: reasons over the preview and answers in one call | Chain-of-Thought (Wei et al., 2022) |
| `json` | ReAct loop; each action is a JSON call to one of 17 fixed pandas tools | ReAct (Yao et al., 2023), tool calling |
| `codeact` | ReAct loop; each action is free Python code run in a stateful sandbox | CodeAct (Wang et al., ICML 2024) |

Everything (agent loop, tools, sandbox, scoring, analysis) is implemented from scratch, with no agent framework.

## Repository layout

```
src/csvagent/
  llm.py        OpenAI-compatible chat client (Groq, Mistral, ...) with retries and a disk cache
  sandbox.py    stateful Python executor in a separate process, 30 s timeout per cell
  tools.py      the 17 JSON tools of the baseline agent
  agents.py     CoTAgent, JSONToolAgent, CodeActAgent (shared think-act-observe loop)
  evaluate.py   DABench-style @name[value] parsing and scoring
run_suite.py    runs all methods question by question (paired, resumable)
analyze_all.py  tables, bootstrap CIs, McNemar tests, ablation and figures
gen_tex.py      LaTeX tables for the paper
app.py          Gradio demo
data/dabench/   InfiAgent-DABench questions/labels + the CSVs used, subset ids
data/ptbr/      20 Portuguese questions over Brazilian open data + reference solutions (build_questions.py)
results/        per-question traces (JSONL), summaries and figures
paper/          LaTeX source of the report
```

## Setup

```bash
pip install -r requirements.txt
export GROQ_API_KEY=...           # free key from console.groq.com
export LLM_BASE_URL=https://api.groq.com/openai/v1   # default; any OpenAI-compatible API works
```

## Reproduce

```bash
# main comparison (30 DABench questions x 3 methods)
python run_suite.py --model openai/gpt-oss-120b --native-tools --reasoning-effort low --order order30.json --limit 20
# Portuguese questions
python run_suite.py --model openai/gpt-oss-120b --native-tools --reasoning-effort low --dataset ptbr --order order10.json
# ablation: CodeAct without error messages (no self-debugging signal)
python run_suite.py --model openai/gpt-oss-120b --native-tools --reasoning-effort low --methods codeact --no-error-feedback --tag noerr
# tables and figures
python analyze_all.py && python gen_tex.py   # writes paper/summary_all.csv, figures and LaTeX tables
```

Runs are resumable and every LLM call is cached in `cache/`, so re-running reproduces the same traces without new API calls.

## Demo

```bash
python app.py            # opens http://localhost:7860 ; GRADIO_SHARE=1 for a public link
```

Upload a CSV (or use the bundled Brazilian municipalities table), ask a question in Portuguese or English,
and see each thought, code cell and observation of the agent.

## Data and credits

- InfiAgent-DABench (Hu et al., ICML 2024): questions, labels and CSVs from https://github.com/InfiAgent/InfiAgent
- Brazilian municipalities: https://github.com/kelvins/municipios-brasileiros ; COVID-19 by state: https://github.com/wcota/covid19br
- CodeAct (Wang et al., 2024) and ReAct (Yao et al., 2023) define the agent designs re-implemented here.
- Generative AI (Claude) was used as a coding and writing assistant, as allowed by the course rules; the author validated the code and results.

## Safety note

The sandbox runs model-written code in a separate process with a timeout, but it is **not** a security boundary.
Run it only on your own machine or a disposable container.

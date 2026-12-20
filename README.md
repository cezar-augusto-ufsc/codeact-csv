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

## Results (DABench, 20 questions, Groq free tier, temperature 0)

| Model | CoT | JSON tools | CodeAct | Tokens / question (CoT / JSON / CodeAct) |
|---|---|---|---|---|
| gpt-oss-20b | 25% | 70% | **80%** | 0.7k / 10.8k / **4.0k** |
| gpt-oss-120b | 25% | 75% | **90%** | 0.7k / 7.6k / **3.5k** |

- Acting is decisive: both acting agents beat CoT (McNemar p <= .012).
- CodeAct vs. JSON tools: +10 to +15 points, not significant with 20 questions (p = .63 / .25); hard questions 67% vs 33% at both sizes; less than half the tokens.
- Code sent through native function calling fails as malformed JSON in 43% of the 20B model's actions, 12% for 120B.
- Removing error messages (ablation) leaves CodeAct-120B at 90%.

![main results](paper/figs/main_dabench.png)

Full tables, Portuguese-set results and failure analysis: `paper/main.pdf`, `paper/summary_all.csv`, `paper/failure_cases.md`.

## Setup

```bash
pip install -r requirements.txt
export GROQ_API_KEY=...           # free key from console.groq.com
export LLM_BASE_URL=https://api.groq.com/openai/v1   # default; any OpenAI-compatible API works
```

## Reproduce

```bash
# main comparison (20 level-balanced DABench questions x 3 methods)
python run_suite.py --model openai/gpt-oss-120b --native-tools --reasoning-effort low --order order30.json --limit 20
# Portuguese questions
python run_suite.py --model openai/gpt-oss-120b --native-tools --reasoning-effort low --dataset ptbr --order order10.json
# ablation: CodeAct without error messages (no self-debugging signal)
python run_suite.py --model openai/gpt-oss-120b --native-tools --reasoning-effort low --methods codeact --no-error-feedback --tag noerr --order order30.json --limit 20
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
- Use of generative AI: Claude (Anthropic) helped develop this project as a programming and writing assistant, following the author's specifications; the author chose the research questions and setup, reviewed the results and is responsible for the content (see the paper).

## License

The code in this repository is released under the [MIT License](LICENSE).
The datasets listed above keep their own licenses.

## Safety note

The sandbox runs model-written code in a separate process with a timeout, but it is **not** a security boundary.
Run it only on your own machine or a disposable container.

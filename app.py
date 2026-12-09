"""Gradio demo: upload a CSV, ask a question (PT or EN), watch the CodeAct agent work.

Run:  GROQ_API_KEY=... python app.py
"""
import os, shutil, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import gradio as gr
from csvagent.llm import LLM
from csvagent.agents import NATIVE_AGENTS as AGENTS

MODEL = os.environ.get("LLM_MODEL", "openai/gpt-oss-120b")
EXAMPLE = os.path.join(os.path.dirname(__file__), "data", "ptbr", "tables", "municipios_brasil.csv")


def render(trace):
    md = []
    for i, s in enumerate(trace["steps"], 1):
        md.append(f"### Passo {i}\n")
        txt = (s.get("llm") or "").split("<execute>")[0].split("<action>")[0].strip()
        if txt:
            md.append(txt + "\n")
        if s.get("action"):
            lang = "python" if trace["method"] == "codeact" else "json"
            md.append(f"```{lang}\n{s['action']}\n```\n")
            md.append(("✅" if s["ok"] else "❌") + f" **Observação**\n```\n{s['observation']}\n```\n")
    tok = trace["prompt_tokens"] + trace["completion_tokens"]
    md.append(f"---\n**Resposta:** {trace['answer']}\n\n"
              f"_{len(trace['steps'])} passos · {tok} tokens · {trace['action_errors']} erros de execução · {trace['seconds']:.1f}s_")
    return "\n".join(md)


def answer(file, question, method, max_steps):
    if not question or not question.strip():
        return "Escreva uma pergunta."
    src = file if file else EXAMPLE
    work = tempfile.mkdtemp()
    path = os.path.join(work, os.path.basename(src))
    shutil.copy(src, path)
    llm = LLM(model=MODEL, max_tokens=2048 if method == "cot" else 1024,
              extra={"reasoning_effort": "low"} if "gpt-oss" in MODEL else None)
    kw = {} if method == "cot" else {"max_steps": int(max_steps)}
    agent = AGENTS[method](llm, **kw)
    q = {"question": question, "constraints": "Answer in the same language as the question.",
         "format": "Final Answer: a short sentence with the number(s)."}
    try:
        return render(agent.run(q, path))
    except Exception as e:
        return f"Erro: {e}"
    finally:
        shutil.rmtree(work, ignore_errors=True)


with gr.Blocks(title="CodeAct CSV Analyst") as demo:
    gr.Markdown("# Analista de dados CodeAct\nEnvie um CSV e pergunte em linguagem natural. "
                "O agente pensa, escreve código pandas, executa numa sandbox e responde. "
                "Sem arquivo, usa a tabela de municípios brasileiros.")
    with gr.Row():
        with gr.Column(scale=1):
            f = gr.File(label="CSV", file_types=[".csv"], type="filepath")
            q = gr.Textbox(label="Pergunta", value="Quantos municípios tem cada região? Qual tem mais?", lines=3)
            m = gr.Radio(["codeact", "json", "cot"], value="codeact", label="Método")
            s = gr.Slider(1, 10, value=6, step=1, label="Máximo de passos")
            b = gr.Button("Perguntar", variant="primary")
        with gr.Column(scale=2):
            out = gr.Markdown()
    b.click(answer, [f, q, m, s], out)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", share=bool(os.environ.get("GRADIO_SHARE")))

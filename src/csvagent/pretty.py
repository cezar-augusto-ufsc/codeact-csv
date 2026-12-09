"""Print an agent trace in a readable way (for notebooks and the terminal)."""


def show_trace(trace, max_obs=800):
    print(f"=== método: {trace['method']} ===")
    for i, s in enumerate(trace["steps"], 1):
        print(f"\n--- passo {i} ---")
        if s.get("reasoning"):
            print("[raciocínio do modelo]", s["reasoning"][:400])
        if s.get("llm"):
            print("[texto do modelo]", s["llm"][:600])
        if s.get("action"):
            print("[ação]\n" + str(s["action"]))
            status = "OK" if s.get("ok") else "ERRO"
            print(f"[observação: {status}]\n" + str(s.get("observation"))[:max_obs])
    tok = trace["prompt_tokens"] + trace["completion_tokens"]
    print(f"\n>>> RESPOSTA: {trace['answer']}")
    print(f">>> {trace['llm_calls']} chamadas ao modelo, {trace['actions']} ações, {trace['action_errors']} erros, {tok} tokens, {trace['seconds']:.1f}s")

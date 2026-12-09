"""Three agents that answer questions about a CSV with the same LLM.

- CoTAgent:      one call, reasons over the schema + first rows, no execution.
- JSONToolAgent: ReAct loop whose actions are JSON calls to a fixed tool set.
- CodeActAgent:  ReAct loop whose actions are free Python code run in a
                 stateful sandbox (Wang et al., 2024).

All three receive the same initial context (question, constraints, answer
format, CSV schema and first rows) and end with the same "Final Answer:" line,
so only the action space differs.
"""
import json, os, re, time
import pandas as pd

from .sandbox import Sandbox
from .tools import ToolBox, tools_prompt

FINAL_RE = re.compile(r"Final Answer\s*:\s*(.*)", re.S | re.I)
CODE_RE = re.compile(r"<execute>(.*?)(?:</execute>|$)", re.S)
FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)
JSON_RE = re.compile(r"<action>(.*?)(?:</action>|$)", re.S)


def csv_context(path, n_rows=5):
    df = pd.read_csv(path, low_memory=False)
    cols = ", ".join(f"{c} ({t})" for c, t in zip(df.columns, df.dtypes.astype(str)))
    if len(cols) > 1200:
        cols = cols[:1200] + " ..."
    head = df.head(n_rows).to_csv(index=False)
    if len(head) > 1000:
        head = head[:1000] + "..."
    return df, (f"File: {os.path.basename(path)}  shape: {df.shape[0]} rows x {df.shape[1]} columns\n"
                f"Columns (dtype): {cols}\nFirst {n_rows} rows (CSV):\n{head}")


def task_block(q):
    s = f"Question: {q['question']}\n"
    if q.get("constraints"):
        s += f"Constraints: {q['constraints']}\n"
    if q.get("format"):
        s += f"Answer format: {q['format']}\n"
    return s


ANSWER_RULE = ("Be concise: keep each Thought under 100 words. When you know the answer, write a line starting with 'Final Answer:' followed by the answer "
               "exactly in the requested format (e.g. @name[value] for each item). Do not invent values.")

COT_SYS = ("You are a data analyst. You cannot run code. Using only the table preview and your reasoning, "
           "think step by step and then answer. " + ANSWER_RULE)

CODEACT_SYS = f"""You are a data analyst who acts by writing Python code. The CSV is already loaded as a pandas DataFrame named `df` (pandas as pd, numpy as np are imported; scipy and sklearn are available). The working directory contains the CSV file.
At each turn, write a short Thought, then EITHER one code action inside <execute> ... </execute>, OR the final answer. Use print() to see results. Variables persist between actions. After an action you will receive an Observation with the output or the error; if there is an error, fix the code.
Never guess numbers: you have only seen a preview of the data, so compute every value with actions before giving the Final Answer.
{ANSWER_RULE}"""

JSON_SYS = f"""You are a data analyst who acts by calling tools. The CSV is already loaded as a DataFrame named "df". You cannot write code; you can only call these tools:
{{tools}}
At each turn, write a short Thought, then EITHER one tool call as a JSON object inside <action> ... </action>, formatted as {{{{"tool": "<name>", "args": {{{{...}}}}}}}}, OR the final answer. After a call you will receive an Observation with the result or the error.
Never guess numbers: you have only seen a preview of the data, so compute every value with tool calls before giving the Final Answer.
{ANSWER_RULE}"""


class BaseAgent:
    name = "base"

    def __init__(self, llm, max_steps=10, error_feedback=True):
        self.llm, self.max_steps, self.error_feedback = llm, max_steps, error_feedback

    def _record(self, trace, resp):
        trace["prompt_tokens"] += resp["prompt_tokens"]
        trace["completion_tokens"] += resp["completion_tokens"]
        trace["llm_calls"] += 1

    @staticmethod
    def _final(text):
        m = FINAL_RE.search(text)
        return m.group(1).strip() if m else None

    def new_trace(self):
        return {"method": self.name, "steps": [], "prompt_tokens": 0, "completion_tokens": 0, "llm_calls": 0,
                "actions": 0, "action_errors": 0, "recovered_errors": 0, "answer": None, "stop_reason": None}


class CoTAgent(BaseAgent):
    name = "cot"

    def run(self, q, csv_path):
        trace = self.new_trace(); t0 = time.time()
        _, ctx = csv_context(csv_path)
        msgs = [{"role": "system", "content": COT_SYS},
                {"role": "user", "content": f"{ctx}\n{task_block(q)}"}]
        resp = self.llm.chat(msgs); self._record(trace, resp)
        trace["steps"].append({"llm": resp["text"]})
        trace["answer"] = self._final(resp["text"]) or resp["text"].strip()[-300:]
        trace["stop_reason"] = "answer" if self._final(resp["text"]) else "no_final_tag"
        trace["seconds"] = time.time() - t0
        return trace


class _LoopAgent(BaseAgent):
    """ReAct-style think/act/observe loop. Subclasses define how to parse and run an action."""
    system = ""

    def setup(self, df, csv_path):
        raise NotImplementedError

    def parse_action(self, text):
        raise NotImplementedError

    def execute(self, action):
        raise NotImplementedError

    def teardown(self):
        pass

    def run(self, q, csv_path):
        trace = self.new_trace(); t0 = time.time()
        df, ctx = csv_context(csv_path)
        self.setup(df, csv_path)
        msgs = [{"role": "system", "content": self.system},
                {"role": "user", "content": f"{ctx}\n{task_block(q)}"}]
        last_failed = False
        try:
            for step in range(self.max_steps):
                resp = self.llm.chat(msgs, stop=["Observation:", "</execute>\n\nObservation", "</action>\n\nObservation"])
                self._record(trace, resp)
                text = resp["text"]
                action = self.parse_action(text)
                final = self._final(text)
                if action is None and final is not None:
                    trace["steps"].append({"llm": text}); trace["answer"] = final; trace["stop_reason"] = "answer"
                    break
                if action is None:
                    obs = ("No action or final answer found. Write one action in the required format, "
                           "or 'Final Answer: ...'.")
                    ok = False
                else:
                    trace["actions"] += 1
                    ok, obs = self.execute(action)
                    if not ok:
                        trace["action_errors"] += 1
                        if not self.error_feedback:
                            obs = "Error: the action failed."
                    elif last_failed:
                        trace["recovered_errors"] += 1
                last_failed = not ok
                trace["steps"].append({"llm": text, "action": action, "ok": ok, "observation": obs})
                msgs.append({"role": "assistant", "content": text.strip()})
                msgs.append({"role": "user", "content": f"Observation:\n{obs}"})
            else:
                # budget exhausted: force an answer with one last call
                msgs.append({"role": "user", "content": "Step limit reached. Give your Final Answer now."})
                resp = self.llm.chat(msgs); self._record(trace, resp)
                trace["steps"].append({"llm": resp["text"]})
                trace["answer"] = self._final(resp["text"]) or resp["text"].strip()[-300:]
                trace["stop_reason"] = "max_steps"
        finally:
            self.teardown()
        trace["seconds"] = time.time() - t0
        return trace


class CodeActAgent(_LoopAgent):
    name = "codeact"
    system = CODEACT_SYS

    def setup(self, df, csv_path):
        fname = os.path.basename(csv_path)
        pre = ("import pandas as pd\nimport numpy as np\nimport warnings\nwarnings.filterwarnings('ignore')\n"
               f"df = pd.read_csv({fname!r}, low_memory=False)\n")
        self.sb = Sandbox(os.path.dirname(os.path.abspath(csv_path)), preload=pre, timeout=30)

    def parse_action(self, text):
        m = CODE_RE.search(text) or FENCE_RE.search(text)
        if not m:
            return None
        code = m.group(1).strip()
        return code or None

    def execute(self, code):
        return self.sb.run(code)

    def teardown(self):
        self.sb.close()


class JSONToolAgent(_LoopAgent):
    name = "json"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.system = JSON_SYS.format(tools=tools_prompt())

    def setup(self, df, csv_path):
        self.tb = ToolBox(df)

    def parse_action(self, text):
        m = JSON_RE.search(text)
        raw = m.group(1) if m else None
        if raw is None:
            fm = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
            raw = fm.group(1) if fm else None
        if raw is None:
            return None
        return raw.strip()

    def execute(self, raw):
        try:
            obj = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
            out = self.tb.call(obj.get("tool"), obj.get("args", {}) or {})
            out = str(out)
            return True, (out[:2000] + "...[truncated]") if len(out) > 2000 else out
        except Exception as e:
            return False, f"{type(e).__name__}: {e}"


AGENTS = {"cot": CoTAgent, "json": JSONToolAgent, "codeact": CodeActAgent}


# ---------------------------------------------------------------------------
# Native function-calling variants (used with models such as gpt-oss that are
# trained to act through the API's tool-call channel rather than through text).
# The action spaces are unchanged: CodeAct exposes ONE tool whose argument is
# arbitrary Python; the JSON agent exposes the 17 fixed tools as functions.
# ---------------------------------------------------------------------------
from .tools import TOOL_SPECS

NATIVE_RULE = ("Be concise. Never guess numbers: you have only seen a preview of the data, so compute every value "
               "with the tools before answering. Call one tool per turn. When you know the answer, reply WITHOUT a tool call, "
               "with a line starting with 'Final Answer:' followed by the answer exactly in the requested format "
               "(e.g. @name[value] for each item).")

NATIVE_CODEACT_SYS = ("You are a data analyst who acts by writing Python code. Use the tool `execute_python` to run code in a "
                      "stateful interpreter where the CSV is already loaded as the pandas DataFrame `df` (pandas as pd and numpy "
                      "as np are imported; scipy and sklearn are available). Use print() to see results; variables persist "
                      "between calls; if the code fails you receive the error and should fix it. " + NATIVE_RULE)

NATIVE_JSON_SYS = ("You are a data analyst who acts by calling tools. The CSV is already loaded as a DataFrame named \"df\". "
                   "You cannot write code; you can only call the provided data tools (tables can be saved under a new name "
                   "with save_as and reused via the df argument). If a call fails you receive the error. " + NATIVE_RULE)


def _json_type(desc):
    d = desc.lower()
    if d.startswith("list"):
        return {"type": "array", "items": {}}
    if d.startswith("int"):
        return {"type": "integer"}
    if d.startswith("float"):
        return {"type": "number"}
    if d.startswith("bool"):
        return {"type": "boolean"}
    if d.startswith("str") and " or " not in d:
        return {"type": "string"}
    return {}  # any type (e.g. "column or number", "value", "str or list")


def json_tool_schemas():
    out = []
    for name, desc, args in TOOL_SPECS:
        props = {k: {**_json_type(v), "description": v} for k, v in args.items()}
        out.append({"type": "function", "function": {"name": name, "description": desc,
                    "parameters": {"type": "object", "properties": props}}})
    return out


CODE_TOOL = [{"type": "function", "function": {"name": "execute_python",
              "description": "Execute Python code in a stateful interpreter (df is loaded). Returns stdout or the error.",
              "parameters": {"type": "object", "properties": {"code": {"type": "string", "description": "Python code"}},
                             "required": ["code"]}}}]


class _NativeLoopAgent(_LoopAgent):
    tools_schema = None

    def run(self, q, csv_path):
        trace = self.new_trace(); t0 = time.time()
        df, ctx = csv_context(csv_path)
        self.setup(df, csv_path)
        msgs = [{"role": "system", "content": self.system},
                {"role": "user", "content": f"{ctx}\n{task_block(q)}"}]
        last_failed = False
        try:
            for step in range(self.max_steps):
                resp = self.llm.chat(msgs, tools=self.tools_schema); self._record(trace, resp)
                text, calls = resp["text"], resp.get("tool_calls") or []
                if resp.get("malformed_tool_call") is not None:
                    trace["actions"] += 1; trace["action_errors"] += 1; last_failed = True
                    obs = "Error: malformed tool call (invalid name or JSON arguments). Call a tool from the list with valid JSON."
                    trace["steps"].append({"llm": resp["malformed_tool_call"], "action": None, "ok": False, "observation": obs})
                    msgs.append({"role": "user", "content": obs})
                    continue
                if not calls:
                    final = self._final(text)
                    trace["steps"].append({"llm": text, "reasoning": resp.get("reasoning", "")})
                    if final is not None:
                        trace["answer"] = final; trace["stop_reason"] = "answer"; break
                    msgs.append({"role": "assistant", "content": text or "(empty)"})
                    msgs.append({"role": "user", "content": "No tool call or final answer found. Call a tool, or reply with 'Final Answer: ...'."})
                    last_failed = True
                    continue
                tc = calls[0]
                action = self.action_from_call(tc)
                trace["actions"] += 1
                ok, obs = self.execute(action)
                if not ok:
                    trace["action_errors"] += 1
                    if not self.error_feedback:
                        obs = "Error: the action failed."
                elif last_failed:
                    trace["recovered_errors"] += 1
                last_failed = not ok
                trace["steps"].append({"llm": text, "reasoning": resp.get("reasoning", ""), "action": action, "ok": ok, "observation": obs})
                msgs.append({"role": "assistant", "content": text or "", "tool_calls": [
                    {"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": tc["arguments"]}}]})
                msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": obs})
            else:
                msgs.append({"role": "user", "content": "Step limit reached. Give your Final Answer now, without tool calls."})
                resp = self.llm.chat(msgs, tools=self.tools_schema); self._record(trace, resp)
                trace["steps"].append({"llm": resp["text"]})
                trace["answer"] = self._final(resp["text"]) or resp["text"].strip()[-300:]
                trace["stop_reason"] = "max_steps"
        finally:
            self.teardown()
        trace["seconds"] = time.time() - t0
        return trace


class NativeCodeActAgent(_NativeLoopAgent, CodeActAgent):
    name = "codeact"
    system = NATIVE_CODEACT_SYS
    tools_schema = CODE_TOOL

    def action_from_call(self, tc):
        try:
            return json.loads(tc["arguments"]).get("code", "")
        except Exception:
            return tc["arguments"]

    def execute(self, code):
        if not isinstance(code, str) or not code.strip():
            return False, "Error: empty code."
        return self.sb.run(code)


class NativeJSONToolAgent(_NativeLoopAgent):
    name = "json"
    system = NATIVE_JSON_SYS
    tools_schema = json_tool_schemas()

    def setup(self, df, csv_path):
        self.tb = ToolBox(df)

    def action_from_call(self, tc):
        return json.dumps({"tool": tc["name"], "args": tc["arguments"]})

    def execute(self, raw):
        try:
            obj = json.loads(raw); args = obj["args"]
            args = json.loads(args) if isinstance(args, str) else args
            out = str(self.tb.call(obj["tool"], args or {}))
            return True, (out[:2000] + "...[truncated]") if len(out) > 2000 else out
        except Exception as e:
            return False, f"{type(e).__name__}: {e}"


NATIVE_AGENTS = {"cot": CoTAgent, "json": NativeJSONToolAgent, "codeact": NativeCodeActAgent}

"""Minimal OpenAI-compatible chat client (Groq by default) with retry and disk cache."""
import hashlib, json, os, time, threading
import requests

DEFAULT_BASE = os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1")
DEFAULT_MODEL = os.environ.get("LLM_MODEL", "llama-3.3-70b-versatile")
CACHE_DIR = os.environ.get("LLM_CACHE_DIR", os.path.join(os.path.dirname(__file__), "..", "..", "cache"))
_lock = threading.Lock()


class LLM:
    _last = 0.0

    def __init__(self, model=DEFAULT_MODEL, base_url=DEFAULT_BASE, api_key=None,
                 temperature=0.0, max_tokens=1024, use_cache=True, extra=None):
        self.model, self.base_url = model, base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("GROQ_API_KEY") or os.environ.get("LLM_API_KEY")
        self.temperature, self.max_tokens, self.use_cache = temperature, max_tokens, use_cache
        self.extra = extra or {}
        os.makedirs(CACHE_DIR, exist_ok=True)
        self.cache_path = os.path.join(CACHE_DIR, f"{model.replace('/', '_')}.jsonl")
        self._cache = {}
        if use_cache and os.path.exists(self.cache_path):
            for line in open(self.cache_path, encoding="utf-8"):
                try:
                    r = json.loads(line); self._cache[r["key"]] = r["resp"]
                except Exception:
                    pass

    def _key(self, messages, stop, tools=None):
        blob = json.dumps([self.model, self.temperature, self.max_tokens, stop, messages] + ([tools] if tools else []) + ([self.extra] if self.extra else []), ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()

    def chat(self, messages, stop=None, tools=None):
        """Return dict(text, tool_calls, prompt_tokens, completion_tokens, cached)."""
        key = self._key(messages, stop, tools)
        if self.use_cache and key in self._cache:
            return {**self._cache[key], "cached": True}
        headers = {"Content-Type": "application/json"}
        if self.api_key:  # otherwise rely on a proxy that injects the Authorization header
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = {"model": self.model, "messages": messages, "temperature": self.temperature,
                "max_tokens": self.max_tokens}
        if stop:
            body["stop"] = stop
        if tools:
            body["tools"] = tools
        body.update(self.extra)
        for attempt in range(40):
            gap = float(os.environ.get("LLM_MIN_INTERVAL", "0"))
            with _lock:
                now = time.time(); wait0 = LLM._last + gap - now
                LLM._last = max(now, LLM._last + gap)
            if wait0 > 0:
                time.sleep(wait0)
            try:
                r = requests.post(f"{self.base_url}/chat/completions", headers=headers, json=body, timeout=120)
            except requests.RequestException:
                time.sleep(5 * (attempt + 1)); continue
            if r.status_code == 429 or r.status_code >= 500:
                wait = float(r.headers.get("retry-after", 0) or 0) or 10 * (attempt + 1)
                if wait > 600:
                    raise RuntimeError(f"Rate limit too long ({wait}s): {r.text[:300]}")
                print(f"  [llm] HTTP {r.status_code}, retry in {min(wait + 1, 120):.0f}s: {r.text[:420]}", flush=True)
                time.sleep(min(wait + 1, 120)); continue
            if r.status_code == 400 and "tool_use_failed" in r.text and attempt < 2:
                # model produced a malformed tool call; surface it as text so the agent loop can react
                fg = r.json().get("error", {}).get("failed_generation", "")
                resp = {"text": "", "tool_calls": [], "malformed_tool_call": fg[:1500],
                        "prompt_tokens": 0, "completion_tokens": 0}
                return {**resp, "cached": False}
            if r.status_code != 200:
                raise RuntimeError(f"LLM error {r.status_code}: {r.text[:500]}")
            d = r.json()
            u = d.get("usage", {})
            msg = d["choices"][0]["message"]
            resp = {"text": msg.get("content") or "", "reasoning": msg.get("reasoning") or "",
                    "tool_calls": [{"id": tc["id"], "name": tc["function"]["name"], "arguments": tc["function"]["arguments"]}
                                   for tc in (msg.get("tool_calls") or [])],
                    "prompt_tokens": u.get("prompt_tokens", 0), "completion_tokens": u.get("completion_tokens", 0)}
            if self.use_cache:
                with _lock:
                    self._cache[key] = resp
                    with open(self.cache_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps({"key": key, "resp": resp}, ensure_ascii=False) + "\n")
            return {**resp, "cached": False}
        raise RuntimeError("LLM request failed after retries")

"""Stateful Python executor in a separate process, with a timeout per cell.

Each agent episode gets its own worker process. Variables persist between
cells (like a Jupyter kernel), which is what CodeAct relies on for multi-turn
interaction. A cell that exceeds the timeout kills the worker; the next cell
starts a fresh one (state lost), and the agent is told so.
"""
import multiprocessing as mp
import io, contextlib, traceback

MAX_OBS_CHARS = 2000


def _worker(conn, workdir, preload):
    import os, warnings
    warnings.filterwarnings("ignore")
    os.chdir(workdir)
    g = {"__name__": "__main__"}
    try:
        exec(preload, g)
    except Exception:
        pass
    while True:
        code = conn.recv()
        if code is None:
            break
        buf = io.StringIO()
        ok = True
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                # emulate notebook: echo the value of a trailing expression
                import ast
                tree = ast.parse(code)
                last = None
                if tree.body and isinstance(tree.body[-1], ast.Expr):
                    last = ast.Expression(tree.body.pop().value)
                exec(compile(tree, "<cell>", "exec"), g)
                if last is not None:
                    v = eval(compile(last, "<cell>", "eval"), g)
                    if v is not None:
                        print(repr(v) if not hasattr(v, "to_string") else v)
        except Exception:
            ok = False
            tb = traceback.format_exc().splitlines()
            # keep only the part pointing at the user's cell + error line
            keep = [l for l in tb if "<cell>" in l or not l.startswith("  File")]
            buf.write("\n".join(keep[-8:]))
        conn.send((ok, buf.getvalue()))


class Sandbox:
    def __init__(self, workdir, preload="import pandas as pd\nimport numpy as np\n", timeout=30):
        self.workdir, self.preload, self.timeout = workdir, preload, timeout
        self.proc = None

    def _start(self):
        ctx = mp.get_context("fork")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_worker, args=(child, self.workdir, self.preload), daemon=True)
        self.proc.start()

    def run(self, code):
        """Return (ok, observation_text)."""
        if self.proc is None or not self.proc.is_alive():
            self._start()
        self.conn.send(code)
        if self.conn.poll(self.timeout):
            ok, out = self.conn.recv()
        else:
            self.close()
            return False, f"TimeoutError: execution exceeded {self.timeout}s; the interpreter was restarted and variables were lost."
        out = out.strip() or "[executed successfully, no output]"
        if len(out) > MAX_OBS_CHARS:
            out = out[:MAX_OBS_CHARS] + f"\n...[truncated {len(out) - MAX_OBS_CHARS} chars]"
        return ok, out

    def close(self):
        if self.proc is not None:
            try:
                self.conn.send(None)
            except Exception:
                pass
            self.proc.kill(); self.proc.join(1)
            self.proc = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

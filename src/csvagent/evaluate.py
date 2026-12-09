"""DABench-style answer parsing and scoring (@name[value])."""
import re

PAIR_RE = re.compile(r"@(\w+)\[(.*?)\]")


def parse_answer(text):
    if not text:
        return {}
    return {k.strip().lower(): v.strip() for k, v in PAIR_RE.findall(text)}


def _num(s):
    try:
        return float(str(s).replace(",", "").strip().strip("%"))
    except Exception:
        return None


def value_match(pred, gold):
    if pred is None:
        return False
    p, g = _num(pred), _num(gold)
    if p is not None and g is not None:
        dec = len(gold.split(".")[1]) if "." in gold else 0
        return abs(p - g) <= max(10 ** (-dec) / 2 + 1e-9, 1e-6 * abs(g))
    norm = lambda s: re.sub(r"[\s'\"]+", "", str(s).lower())
    return norm(pred) == norm(gold)


def score(answer_text, gold_pairs):
    """gold_pairs: list of [name, value]. Returns (all_correct, fraction_correct, details)."""
    pred = parse_answer(answer_text)
    det = []
    for name, val in gold_pairs:
        pv = pred.get(name.lower())
        det.append({"name": name, "gold": val, "pred": pv, "ok": value_match(pv, val)})
    n_ok = sum(d["ok"] for d in det)
    return n_ok == len(det), n_ok / max(len(det), 1), det

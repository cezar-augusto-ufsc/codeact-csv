"""Fixed tool set for the JSON-action baseline.

Each tool takes JSON arguments and operates on named DataFrames kept in a
store ("df" is the loaded CSV). Results are returned as text. Tools that
produce a table can save it under a new name (`save_as`) so later calls can
compose them, which is the most a fixed-schema agent can do without code.
"""
import json, math
import numpy as np
import pandas as pd
from scipy import stats as sps

TOOL_SPECS = [
    ("head", "Show the first n rows.", {"df": "str", "n": "int (default 5)"}),
    ("describe", "Columns, dtypes, missing counts and summary statistics.", {"df": "str"}),
    ("column_stats", "Statistics of one column.", {"df": "str", "column": "str",
        "stats": "list of: mean, median, std, var, min, max, sum, count, nunique, mode, skew, kurtosis, missing"}),
    ("value_counts", "Most frequent values of a column.", {"df": "str", "column": "str", "top": "int (default 10)", "normalize": "bool"}),
    ("filter_rows", "Keep rows where `column op value`.", {"df": "str", "column": "str",
        "op": "one of ==, !=, >, >=, <, <=, in, not_in, contains, isnull, notnull", "value": "any", "save_as": "str"}),
    ("groupby_agg", "Group by columns and aggregate a column.", {"df": "str", "by": "str or list", "column": "str",
        "agg": "mean|median|sum|count|min|max|std|nunique", "save_as": "str (optional)"}),
    ("sort_values", "Sort rows by a column and keep the top n.", {"df": "str", "column": "str", "ascending": "bool", "top": "int", "save_as": "str (optional)"}),
    ("add_column", "Create a column from two operands (column names or numbers).", {"df": "str", "new_column": "str",
        "op": "add|sub|mul|div|log|sqrt|abs|square|year|month|day|to_datetime|to_numeric", "a": "column or number", "b": "column or number (binary ops)"}),
    ("fill_missing", "Fill missing values of a column.", {"df": "str", "column": "str", "strategy": "mean|median|mode|value", "value": "any (strategy=value)", "save_as": "str"}),
    ("drop_missing", "Drop rows with missing values in the given columns (all columns if omitted).", {"df": "str", "columns": "list (optional)", "save_as": "str"}),
    ("drop_duplicates", "Drop duplicated rows.", {"df": "str", "columns": "list (optional)", "save_as": "str"}),
    ("correlation", "Correlation between two columns, with p-value.", {"df": "str", "x": "str", "y": "str", "method": "pearson|spearman|kendall"}),
    ("zscore_outliers", "Count/remove rows whose |z-score| exceeds a threshold.", {"df": "str", "column": "str", "threshold": "float (default 3)", "save_as": "str (optional, stores data without outliers)"}),
    ("iqr_outliers", "Count/remove outliers outside [Q1-k*IQR, Q3+k*IQR].", {"df": "str", "column": "str", "k": "float (default 1.5)", "save_as": "str (optional)"}),
    ("linear_regression", "Ordinary least squares y ~ x (+ intercept). Returns coefficients, R2, RMSE.", {"df": "str", "x": "list of columns", "y": "str"}),
    ("ttest_ind", "Independent two-sample t-test of `column` between two groups.", {"df": "str", "column": "str", "group_column": "str", "group_a": "value", "group_b": "value"}),
    ("calculate", "Evaluate an arithmetic expression on numbers (e.g. \"(3.2-1.5)/2\").", {"expression": "str"}),
]


def tools_prompt():
    lines = []
    for name, desc, args in TOOL_SPECS:
        lines.append(f"- {name}: {desc} Args: " + ", ".join(f"{k} ({v})" for k, v in args.items()))
    return "\n".join(lines)


def _fmt(x):
    if isinstance(x, (pd.DataFrame, pd.Series)):
        return x.to_string(max_rows=30)
    return str(x)


class ToolBox:
    def __init__(self, df):
        self.store = {"df": df}

    def _df(self, args):
        name = args.get("df", "df")
        if name not in self.store:
            raise KeyError(f"unknown dataframe '{name}'. Available: {list(self.store)}")
        return self.store[name]

    def _save(self, args, df, default=None):
        name = args.get("save_as") or default
        if name:
            self.store[name] = df
            return f"Saved as '{name}' with shape {df.shape}."
        return ""

    def _operand(self, df, v):
        if isinstance(v, str) and v in df.columns:
            return df[v]
        return float(v) if v is not None else None

    def call(self, tool, args):
        fn = getattr(self, "t_" + str(tool), None)
        if fn is None:
            raise ValueError(f"unknown tool '{tool}'. Available: {[t[0] for t in TOOL_SPECS]}")
        return fn(args)

    # ---- tools ----
    def t_head(self, a):
        return _fmt(self._df(a).head(int(a.get("n", 5))))

    def t_describe(self, a):
        df = self._df(a)
        info = pd.DataFrame({"dtype": df.dtypes.astype(str), "missing": df.isna().sum()})
        return f"shape={df.shape}\n{info.to_string()}\n\n{df.describe(include='all').T.to_string(max_rows=40)}"

    def t_column_stats(self, a):
        s = self._df(a)[a["column"]]
        out = {}
        for st in a.get("stats", ["mean"]):
            if st == "mode":
                out[st] = s.mode().tolist()[:5]
            elif st == "missing":
                out[st] = int(s.isna().sum())
            elif st == "kurtosis":
                out[st] = float(s.kurt())
            else:
                out[st] = getattr(s, st)()
        return json.dumps(out, default=str)

    def t_value_counts(self, a):
        return _fmt(self._df(a)[a["column"]].value_counts(normalize=bool(a.get("normalize", False))).head(int(a.get("top", 10))))

    def t_filter_rows(self, a):
        df = self._df(a); c = df[a["column"]]; op = a["op"]; v = a.get("value")
        m = {"==": lambda: c == v, "!=": lambda: c != v, ">": lambda: c > v, ">=": lambda: c >= v,
             "<": lambda: c < v, "<=": lambda: c <= v, "in": lambda: c.isin(v), "not_in": lambda: ~c.isin(v),
             "contains": lambda: c.astype(str).str.contains(str(v), na=False),
             "isnull": lambda: c.isna(), "notnull": lambda: c.notna()}[op]()
        out = df[m]
        return f"{len(out)} rows match. " + self._save(a, out, "filtered")

    def t_groupby_agg(self, a):
        df = self._df(a)
        g = df.groupby(a["by"])[a["column"]].agg(a.get("agg", "mean"))
        msg = self._save(a, g.reset_index()) if a.get("save_as") else ""
        return _fmt(g) + ("\n" + msg if msg else "")

    def t_sort_values(self, a):
        df = self._df(a).sort_values(a["column"], ascending=bool(a.get("ascending", False)))
        top = int(a.get("top", 10))
        msg = self._save(a, df.head(top)) if a.get("save_as") else ""
        return _fmt(df.head(top)) + ("\n" + msg if msg else "")

    def t_add_column(self, a):
        df = self._df(a).copy(); op = a["op"]
        x = self._operand(df, a.get("a")); y = self._operand(df, a.get("b"))
        f = {"add": lambda: x + y, "sub": lambda: x - y, "mul": lambda: x * y, "div": lambda: x / y,
             "log": lambda: np.log(x), "sqrt": lambda: np.sqrt(x), "abs": lambda: np.abs(x), "square": lambda: x ** 2,
             "to_datetime": lambda: pd.to_datetime(x, errors="coerce"), "to_numeric": lambda: pd.to_numeric(x, errors="coerce"),
             "year": lambda: pd.to_datetime(x, errors="coerce").dt.year, "month": lambda: pd.to_datetime(x, errors="coerce").dt.month,
             "day": lambda: pd.to_datetime(x, errors="coerce").dt.day}[op]
        df[a["new_column"]] = f()
        self.store[a.get("df", "df")] = df
        return f"Column '{a['new_column']}' added to '{a.get('df', 'df')}'. First values: {df[a['new_column']].head(3).tolist()}"

    def t_fill_missing(self, a):
        df = self._df(a).copy(); c = a["column"]; st = a.get("strategy", "mean")
        val = {"mean": lambda: df[c].mean(), "median": lambda: df[c].median(), "mode": lambda: df[c].mode()[0],
               "value": lambda: a.get("value")}[st]()
        n = int(df[c].isna().sum()); df[c] = df[c].fillna(val)
        return f"Filled {n} missing values with {val}. " + self._save(a, df, a.get("df", "df"))

    def t_drop_missing(self, a):
        df = self._df(a); out = df.dropna(subset=a.get("columns"))
        return f"Dropped {len(df) - len(out)} rows. " + self._save(a, out, a.get("df", "df"))

    def t_drop_duplicates(self, a):
        df = self._df(a); out = df.drop_duplicates(subset=a.get("columns"))
        return f"Dropped {len(df) - len(out)} duplicated rows. " + self._save(a, out, a.get("df", "df"))

    def t_correlation(self, a):
        df = self._df(a)[[a["x"], a["y"]]].dropna(); m = a.get("method", "pearson")
        f = {"pearson": sps.pearsonr, "spearman": sps.spearmanr, "kendall": sps.kendalltau}[m]
        r, p = f(df[a["x"]], df[a["y"]])
        return json.dumps({"method": m, "r": float(r), "p_value": float(p), "n": len(df)})

    def t_zscore_outliers(self, a):
        df = self._df(a); s = df[a["column"]]; th = float(a.get("threshold", 3))
        z = (s - s.mean()) / s.std()
        mask = z.abs() > th
        msg = self._save(a, df[~mask]) if a.get("save_as") else ""
        return f"{int(mask.sum())} outliers (|z|>{th}). {msg}"

    def t_iqr_outliers(self, a):
        df = self._df(a); s = df[a["column"]]; k = float(a.get("k", 1.5))
        q1, q3 = s.quantile(.25), s.quantile(.75); iqr = q3 - q1
        mask = (s < q1 - k * iqr) | (s > q3 + k * iqr)
        msg = self._save(a, df[~mask]) if a.get("save_as") else ""
        return f"Q1={q1}, Q3={q3}, IQR={iqr}; {int(mask.sum())} outliers. {msg}"

    def t_linear_regression(self, a):
        df = self._df(a); xs = a["x"] if isinstance(a["x"], list) else [a["x"]]
        d = df[xs + [a["y"]]].dropna()
        X = np.column_stack([np.ones(len(d))] + [d[c].astype(float) for c in xs]); y = d[a["y"]].astype(float).values
        beta, *_ = np.linalg.lstsq(X, y, rcond=None); pred = X @ beta
        r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        return json.dumps({"intercept": beta[0], **{f"coef_{c}": b for c, b in zip(xs, beta[1:])},
                           "r2": r2, "rmse": float(np.sqrt(((y - pred) ** 2).mean())), "n": len(d)})

    def t_ttest_ind(self, a):
        df = self._df(a); g = df[a["group_column"]]
        x = df.loc[g == a["group_a"], a["column"]].dropna(); y = df.loc[g == a["group_b"], a["column"]].dropna()
        t, p = sps.ttest_ind(x, y)
        return json.dumps({"t": float(t), "p_value": float(p), "n_a": len(x), "n_b": len(y)})

    def t_calculate(self, a):
        expr = str(a["expression"])
        if not set(expr) <= set("0123456789.+-*/() eE"):
            raise ValueError("only numbers and + - * / ( ) are allowed")
        return str(eval(expr, {"__builtins__": {}}, {"math": math}))

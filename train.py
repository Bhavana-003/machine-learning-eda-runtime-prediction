"""Predict synthesis runtime from information available before the run."""
import joblib, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer

df = pd.read_csv("eda_runs.csv").dropna().drop_duplicates(["project", "module", "flow"])
num = ["src_lines", "src_files", "cells", "wires", "wire_bits", "elab_cpu_s", "elab_mem_mb"]
X, y = df[num + ["flow"]], df["runtime_s"]
groups = df.project + ":" + df.module  # a design is never in both train and test

prep = ColumnTransformer([("num", FunctionTransformer(np.log1p), num),
                          ("flow", OneHotEncoder(handle_unknown="ignore"), ["flow"])])
models = {"Linear Regression": LinearRegression(),
          "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42)}
rows, preds = [], {}
for name, m in models.items():
    model = TransformedTargetRegressor(make_pipeline(prep, m), func=np.log, inverse_func=np.exp)
    p = preds[name] = cross_val_predict(model, X, y, groups=groups, cv=GroupKFold(5))
    rows.append({"model": name, "MAE_s": mean_absolute_error(y, p), "RMSE_s": root_mean_squared_error(y, p),
                 "R2": r2_score(y, p), "median_pct_error": np.median(abs(p - y) / y) * 100})
    joblib.dump(model.fit(X, y), name.lower().replace(" ", "_") + ".joblib")

res = pd.DataFrame(rows); res.to_csv("metrics.csv", index=False)
print(f"runs={len(df)} designs={groups.nunique()} projects={df.project.nunique()}")
print(f"runtime range {y.min():.3f}-{y.max():.1f}s"); print(res.round(3).to_string(index=False))
fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))
for a, (name, p) in zip(ax, preds.items()):
    a.scatter(y, p, s=10); a.plot([y.min(), y.max()]*2 if False else [y.min(), y.max()], [y.min(), y.max()], "k--")
    a.set(xscale="log", yscale="log", title=name, xlabel="Actual (s)", ylabel="Predicted (s)")
plt.tight_layout(); plt.savefig("predictions.png", dpi=150)

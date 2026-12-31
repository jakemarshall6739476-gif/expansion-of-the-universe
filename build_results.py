"""Runs analysis.py and saves its answers in results/, so the app opens quickly.

Run this again whenever analysis.py changes:  py build_results.py
"""
import json
import os
import runpy

import numpy as np
import pandas as pd

os.environ.setdefault("MPLBACKEND", "Agg")
os.makedirs("images", exist_ok=True)
os.makedirs("results", exist_ok=True)

run = runpy.run_path("analysis.py")

pd.DataFrame({
    "z": run["z_grid"], "ai": run["growth_ai"], "low": run["low"], "high": run["high"],
    "dark_energy": run["dark_energy"], "matter_only": run["matter_only"],
}).round(4).to_csv("results/growth.csv", index=False)

# How badly each possible universe misses the supernovae (chi-squared, lower is better).
df, distance_modulus = run["df"], run["distance_modulus"]
rows = []
for Om in np.arange(5, 101) / 100:
    predicted = np.array([distance_modulus(z, 73, Om) for z in df["zHD"]])
    miss = (df["MU_SH0ES"] - predicted) / df["MU_SH0ES_ERR_DIAG"]
    rows.append({"omega_matter": Om, "score": round(float((miss**2).sum()), 1)})
scores = pd.DataFrame(rows)
scores.to_csv("results/fit_scores.csv", index=False)

summary = {
    "supernova_rows": len(df), "supernovae": int(df["CID"].nunique()),
    "test_rows": len(run["test_idx"]),
    "mae_ai": round(run["mae"], 4), "mae_dark_energy": round(run["mae_dark"], 4),
    "mae_matter_only": round(run["mae_matter"], 4),
    "best_omega_matter": float(scores.loc[scores["score"].idxmin(), "omega_matter"]),
}
with open("results/summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print(summary)

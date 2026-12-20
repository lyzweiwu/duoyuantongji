"""Correspondence analysis of primary topic by short-question segment, 2017–2026."""
from pathlib import Path
from collections import Counter
import csv
import json
import numpy as np

work = Path(__file__).resolve().parent
root = work.parent
stats = json.loads((work / "statistics.json").read_text())
source = root / "outputs" / "2017—2026上海秋考数学210题统计编码_2026-12-18.csv"
records = list(csv.DictReader(source.open(encoding="utf-8-sig")))
labels = [row[0] for row in stats["small"]]
segments = [(1, 6), (7, 12), (13, 14), (15, 16)]
short = [record for record in records if int(record["题号"]) <= 16]
assert len(short) == 160
counts = Counter(
    (record["主要考点"], i)
    for record in short
    for i, (start, end) in enumerate(segments)
    if start <= int(record["题号"]) <= end
)
matrix = np.array([[counts[cat, j] for j in range(4)] for cat in labels], dtype=float)
assert np.array_equal(matrix, np.array([row[1:5] for row in stats["small"]]))
assert matrix.sum() == 160 and np.array_equal(matrix.sum(0), [60, 60, 20, 20])

# Normalized contingency table and chi-square standardized residuals.
prob = matrix / matrix.sum()
row_mass = prob.sum(axis=1)
col_mass = prob.sum(axis=0)
expected_prob = np.outer(row_mass, col_mass)
residual = (prob - expected_prob) / np.sqrt(expected_prob)
u, sigma, vt = np.linalg.svd(residual, full_matrices=False)

# There are at most three nonzero dimensions. Orient axis 1 so the
# last choice-question segment is positive, axis 2 so 7–12 is negative.
u = u[:, :3].copy()
sigma = sigma[:3]
v = vt.T[:, :3].copy()
if v[3, 0] < 0:
    u[:, 0] *= -1
    v[:, 0] *= -1
if v[1, 1] > 0:
    u[:, 1] *= -1
    v[:, 1] *= -1

inertia = sigma ** 2
total_inertia = float(inertia.sum())
contribution = inertia / total_inertia
row_principal = u * sigma / np.sqrt(row_mass[:, None])
col_principal = v * sigma / np.sqrt(col_mass[:, None])
assert np.allclose(residual, (u * sigma) @ v.T)
assert np.isclose(total_inertia, np.sum(residual ** 2))
assert np.allclose((row_mass[:, None] * row_principal**2).sum(0), inertia)
assert np.allclose((col_mass[:, None] * col_principal**2).sum(0), inertia)

gi = labels.index("立体几何")
result = {
    "sample_size": int(matrix.sum()),
    "topics": labels,
    "segments": [f"{start}–{end}题" for start, end in segments],
    "counts": matrix.astype(int).tolist(),
    "row_mass": row_mass.tolist(),
    "col_mass": col_mass.tolist(),
    "singular_values": sigma.tolist(),
    "inertia": inertia.tolist(),
    "total_inertia": total_inertia,
    "contribution": contribution.tolist(),
    "cumulative_two": float(contribution[:2].sum()),
    "row_principal": row_principal.tolist(),
    "col_principal": col_principal.tolist(),
    "example": {
        "category": "立体几何",
        "segment": "15–16题",
        "observed": int(matrix[gi, 3]),
        "expected": float(expected_prob[gi, 3] * matrix.sum()),
        "standardized_residual": float(residual[gi, 3]),
    },
}
(work / "correspondence.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
print("对应分析惯量贡献率：", np.round(contribution * 100, 3))
print("前两维累计：", round(result["cumulative_two"] * 100, 3))
print("示例（立体几何、第15–16题）", result["example"])

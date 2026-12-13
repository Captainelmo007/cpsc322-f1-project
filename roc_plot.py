"""Draw the ROC curve of the all-attributes random forest (test set 2019-2024) as an SVG.

Reuses the data prep and forest settings from rf_importance.py; scores are averaged
over the same 5 seeds. Writes roc_curve.svg (no plotting library needed).
Usage: .venv/bin/python roc_plot.py
"""
import numpy as np
from sklearn.metrics import roc_curve

from rf_importance import (FEATURES, TEST_YEARS, TRAIN_YEARS, build_table, encode,
                           evaluate)

OUT = "roc_curve.svg"
W = H = 480
L, R, T, B = 60, 20, 20, 55  # margins
PW, PH = W - L - R, H - T - B


def px(x):
    return L + x * PW


def py(y):
    return T + (1 - y) * PH


def main():
    data = build_table()
    train = [r for r in data if r["yr"] in TRAIN_YEARS]
    test = [r for r in data if r["yr"] in TEST_YEARS]
    Xtr, ytr, Xte, yte = encode(train, test)
    auc, scores = evaluate(Xtr, ytr, Xte, yte, list(range(len(FEATURES))))
    fpr, tpr, _ = roc_curve(yte, scores)
    print(f"AUC {auc:.3f}, {len(fpr)} curve points")

    curve = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in zip(fpr, tpr))
    area = f"{px(0):.1f},{py(0):.1f} {curve} {px(1):.1f},{py(0):.1f}"
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'font-family="sans-serif" font-size="12">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
    ]
    for t in np.arange(0, 1.01, 0.2):  # grid + tick labels
        svg.append(f'<line x1="{px(t):.1f}" y1="{py(0):.1f}" x2="{px(t):.1f}" y2="{py(1):.1f}" stroke="#e5e7eb"/>')
        svg.append(f'<line x1="{px(0):.1f}" y1="{py(t):.1f}" x2="{px(1):.1f}" y2="{py(t):.1f}" stroke="#e5e7eb"/>')
        svg.append(f'<text x="{px(t):.1f}" y="{py(0) + 16:.1f}" text-anchor="middle" fill="#374151">{t:.1f}</text>')
        svg.append(f'<text x="{px(0) - 8:.1f}" y="{py(t) + 4:.1f}" text-anchor="end" fill="#374151">{t:.1f}</text>')
    svg += [
        f'<polygon points="{area}" fill="#2563eb" fill-opacity="0.15"/>',
        f'<line x1="{px(0):.1f}" y1="{py(0):.1f}" x2="{px(1):.1f}" y2="{py(1):.1f}" '
        f'stroke="#6b7280" stroke-dasharray="6 4"/>',
        f'<polyline points="{curve}" fill="none" stroke="#2563eb" stroke-width="2.5" stroke-linejoin="round"/>',
        f'<rect x="{px(0):.1f}" y="{py(1):.1f}" width="{PW}" height="{PH}" fill="none" stroke="#9ca3af"/>',
        f'<text x="{px(0.5):.1f}" y="{H - 14}" text-anchor="middle" fill="#111827">'
        f'False positive rate (non-finishers wrongly flagged)</text>',
        f'<text transform="translate(16 {py(0.5):.1f}) rotate(-90)" text-anchor="middle" fill="#111827">'
        f'True positive rate (podium finishers caught)</text>',
        f'<text x="{px(0.97):.1f}" y="{py(0.30):.1f}" text-anchor="end" font-weight="bold" fill="#2563eb">'
        f'Random forest (AUC = {auc:.3f})</text>',
        f'<text x="{px(0.97):.1f}" y="{py(0.22):.1f}" text-anchor="end" fill="#6b7280">'
        f'Random guessing (AUC = 0.500)</text>',
        "</svg>",
    ]
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(svg))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

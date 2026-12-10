"""Render reproducible oral/report figures from the audited focus run."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiment import DECOY_SEEDS

CPU = "#526579"
TEXT = "#2b659d"
FUSION = "#117d72"
NEUTRAL = "#65717c"
ALERT = "#a25139"


def save(figure, out, name):
    for extension in ("png", "pdf"):
        figure.savefig(out / f"{name}.{extension}", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def focus_scores(metrics, out):
    labels = ["Swahili", "Hausa", "Focus average"]
    lookup = metrics.pivot(index="language", columns="system", values="macro_f1").loc[labels]
    fig, ax = plt.subplots(figsize=(8, 3.75), layout="constrained")
    y = np.arange(len(labels))
    for label, series, color, offset, marker in [
        ("TF-IDF text", "matched_cpu_text", CPU, -.22, "s"),
        ("AfroXLMR text", "gpu_text", TEXT, 0, "o"),
        ("AfroXLMR + image", "gpu_fusion", FUSION, .22, "D"),
    ]:
        score = lookup[series].to_numpy() * 100
        ax.scatter(score, y + offset, color=color, marker=marker, s=42, label=label, zorder=3)
        for value, row in zip(score, y + offset):
            ax.text(value + .37, row, f"{value:.2f}", color=color, va="center", fontsize=11)
    score_columns = ["matched_cpu_text", "gpu_text", "gpu_fusion"]
    minimum, maximum = lookup[score_columns].to_numpy().min() * 100, lookup[score_columns].to_numpy().max() * 100
    ax.set(yticks=y, yticklabels=["Swahili", "Hausa", "Two-language mean"],
           xlim=(minimum - 1.5, maximum + 3.2), ylim=(2.47, -.47))
    ax.set_title("Same 735 held-out captions", loc="left", fontsize=15, fontweight="semibold")
    ax.set_xlabel("Macro-F1 (%)", fontsize=12)
    ax.tick_params(axis="both", labelsize=11)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", alpha=.22)
    ax.hlines([.5, 1.5], *ax.get_xlim(), color="#eeeeee", linewidth=.8)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.20), ncol=3, frameon=False, fontsize=10.5)
    ax.spines[["top", "right", "left"]].set_visible(False)
    save(fig, out, "focus_macro_f1")


def effect_and_decoys(intervals, checks, out):
    labels = ["Hausa", "Swahili", "Focus average"]
    scores = intervals.loc[intervals.comparison.eq("gpu_fusion_minus_text")].set_index("language").loc[labels]
    points = 100 * scores.delta.to_numpy()
    low, high = 100 * scores.ci_low.to_numpy(), 100 * scores.ci_high.to_numpy()
    figure, (ax, audit) = plt.subplots(1, 2, figsize=(10.4, 3.25), layout="constrained", gridspec_kw={"width_ratios": [1.1, 1]})
    y = np.arange(len(labels))
    ax.hlines(y, low, high, color=FUSION, lw=1.5)
    ax.scatter(points, y, color=FUSION, s=25, zorder=3)
    ax.axvline(0, color=NEUTRAL, ls="--", lw=1)
    ax.set(yticks=y, yticklabels=labels, xlabel="GPU fusion − text (Macro-F1 points)",
           title="A. Paired 95% artwork bootstrap")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.18)
    for _, row in checks.iterrows():
        seed = list(checks.seed).index(row.seed) + 1
        effect = int(row.real_only - row.wrong_only)
        audit.bar(seed, effect, width=.55, color=FUSION if row.passed_local_threshold else NEUTRAL)
        audit.text(seed, effect + (1 if effect >= 0 else -1), f"{effect:+d}", ha="center",
                   va="bottom" if effect >= 0 else "top", fontsize=8)
    audit.axhline(0, color=NEUTRAL, lw=.8)
    net_correct = checks.real_only - checks.wrong_only
    passed = int(checks.passed_local_threshold.sum())
    audit.set(xticks=range(1, len(checks) + 1), ylim=(min(0, net_correct.min()) - 4, max(0, net_correct.max()) + 5),
              xlabel="Fixed local decoy mapping", ylabel="Extra correct with real image",
              title=f"B. Visual check passed {passed} of {len(checks)}")
    for panel in (ax, audit):
        panel.spines[["right", "top"]].set_visible(False)
    save(figure, out, "fusion_effect_and_decoys")


def learning(run, out):
    text = pd.read_csv(run / "text_learning_curve.csv").dropna(subset=["eval_macro_f1"])
    fusion = pd.read_csv(run / "fusion_learning_curve.csv")
    figure, axes = plt.subplots(1, 3, figsize=(11.4, 3.0), layout="constrained")
    traces = [
        (text.epoch, text.eval_macro_f1, TEXT, "Text selection", "Inner Macro-F1", "max"),
        (text.epoch, text.eval_loss, ALERT, "Text loss", "Inner cross-entropy", "min"),
        (fusion.epoch, fusion.inner_macro_f1, FUSION, "Fusion selection", "Inner Macro-F1", "max"),
    ]
    for ax, (epochs, scores, color, title, ylabel, optimum) in zip(axes, traces):
        ax.plot(epochs, scores, marker="o", ms=3.5, color=color)
        i = scores.idxmin() if optimum == "min" else scores.idxmax()
        ax.axvline(epochs.loc[i], color=color, ls="--", alpha=.6)
        ax.set(title=title, xlabel="Epoch", ylabel=ylabel, xticks=range(1, int(epochs.max()) + 1))
        ax.grid(axis="y", alpha=.18)
        ax.spines[["right", "top"]].set_visible(False)
    save(figure, out, "inner_learning_curves")


def counterfactual_effects(intervals, out):
    focus = intervals.loc[intervals.language.eq("Focus average")].set_index("comparison")
    labels = {
        "gpu_fusion_minus_text": "Text only",
        "gpu_fusion_minus_prior_gpu_fusion": "Original GPU fusion",
        "gpu_fusion_minus_neutral_image_prediction": "Neutral image",
        **{f"gpu_fusion_minus_decoy_prediction_{seed}": f"Wrong artwork {i}"
           for i, seed in enumerate(DECOY_SEEDS, 1)},
    }
    selected = focus.reindex(labels.keys()).dropna(subset=["delta"])
    means = selected.delta.to_numpy() * 100
    bounds = selected[["ci_low", "ci_high"]].to_numpy().T * 100
    rows = np.arange(len(selected))
    fig, ax = plt.subplots(figsize=(8.2, 4.0), layout="constrained")
    for i, color in enumerate([FUSION if "decoy" not in name else NEUTRAL for name in selected.index]):
        ax.plot(bounds[:, i], [i, i], color=color, lw=1.8)
        ax.scatter(means[i], i, color=color, s=24, zorder=3)
    ax.axvline(0, color=NEUTRAL, ls="--", lw=1)
    ax.set(yticks=rows, yticklabels=[labels[name] for name in selected.index],
           xlabel="Follow-up with real artwork − comparison (Macro-F1 points)",
           title="Artwork-cluster intervals on the same focus validation captions")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.18)
    ax.spines[["top", "right", "left"]].set_visible(False)
    save(fig, out, "followup_counterfactuals")


def plot(audit, run, out):
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "semibold"})
    focus_scores(pd.read_csv(audit / "metrics.csv"), out)
    intervals = pd.read_csv(audit / "paired_f1_intervals.csv")
    effect_and_decoys(intervals, pd.read_csv(audit / "verified_decoys.csv"), out)
    learning(run, out)
    if intervals.comparison.eq("gpu_fusion_minus_neutral_image_prediction").any():
        counterfactual_effects(intervals, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("audit", "run", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    plot(args.audit, args.run, args.out)

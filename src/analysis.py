"""Create report figures and artwork-clustered uncertainty estimates."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiment import EMOTIONS, FOCUS, SEED, load_data


def cluster_confusions(rows, prediction, paintings, languages):
    dimensions = (len(paintings), len(languages), len(EMOTIONS), len(EMOTIONS))
    counts = np.zeros(dimensions, dtype=np.int32)
    indexes = (
        pd.Categorical(rows.painting, categories=paintings).codes,
        pd.Categorical(rows.language, categories=languages).codes,
        pd.Categorical(rows.emotion, categories=EMOTIONS).codes,
        pd.Categorical(rows[prediction], categories=EMOTIONS).codes,
    )
    if any((index < 0).any() for index in indexes):
        raise ValueError("Validation contains an unexpected label, painting, or language.")
    np.add.at(counts, indexes, 1)
    return counts


def f1_on_confusions(confusion):
    true_count = confusion.sum(axis=-1)
    predicted_count = confusion.sum(axis=-2)
    positive = np.diagonal(confusion, axis1=-2, axis2=-1)
    denominator = true_count + predicted_count
    scores = np.divide(2 * positive, denominator, out=np.zeros_like(denominator, dtype=float), where=denominator > 0)
    observed_classes = true_count > 0
    return np.divide((scores * observed_classes).sum(axis=-1), observed_classes.sum(axis=-1),
                     out=np.full(scores.shape[:-1], np.nan), where=observed_classes.any(axis=-1))


def grouped_bootstrap(rows, repetitions=500):
    paintings = sorted(rows.painting.unique())
    languages = sorted(rows.language.unique())
    text = cluster_confusions(rows, "text_only", paintings, languages)
    multi = cluster_confusions(rows, "late_fusion", paintings, languages)
    rng = np.random.default_rng(SEED)
    samples = rng.multinomial(len(paintings), [1 / len(paintings)] * len(paintings), size=repetitions)
    text_scores = f1_on_confusions(np.einsum("rp,plij->rlij", samples, text))
    multi_scores = f1_on_confusions(np.einsum("rp,plij->rlij", samples, multi))
    differences = multi_scores - text_scores
    estimates = np.column_stack([differences, np.nanmean(differences, axis=1)])
    low, high = np.nanpercentile(estimates, [2.5, 97.5], axis=0)
    return pd.DataFrame({"language": [*languages, "Macro average"], "ci_low": low, "ci_high": high})


def decoy_cluster_interval(rows, repetitions=500):
    real_correct = rows.late_fusion.eq(rows.emotion).astype(int)
    decoy_correct = rows.decoy.eq(rows.emotion).astype(int)
    paired = rows.assign(delta=real_correct - decoy_correct)
    artwork = paired.groupby("painting").delta.agg(["sum", "size"])
    size = len(artwork)
    rng = np.random.default_rng(SEED)
    samples = rng.multinomial(size, [1 / size] * size, size=repetitions)
    estimates = (samples @ artwork["sum"].to_numpy()) / (samples @ artwork["size"].to_numpy())
    low, high = np.percentile(estimates, [2.5, 97.5])
    return {"seed": SEED, "accuracy_delta": float(paired.delta.mean()), "ci_low": low, "ci_high": high}


def save_figure(fig, out, name):
    fig.savefig(out / name, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_data(train, val, output):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
    train.emotion.value_counts().reindex(EMOTIONS).sort_values().plot.barh(ax=axes[0], color="#396887")
    axes[0].set(title="Emotion labels in training", xlabel="Captions", ylabel="")
    counts = pd.crosstab(val.language, val.emotion).reindex(index=FOCUS, columns=EMOTIONS, fill_value=0)
    counts.T.plot.barh(ax=axes[1], color=["#348780", "#C67640"])
    axes[1].set(title="Validation coverage in focus languages", xlabel="Captions", ylabel="")
    axes[1].legend(title="Language", frameon=False)
    save_figure(fig, output, "dataset_coverage.png")


def plot_deltas(metrics, output):
    ordered = metrics.sort_values("delta")
    fig, ax = plt.subplots(figsize=(8, 8), layout="constrained")
    colors = ["#B75C48" if delta < 0 else "#348780" for delta in ordered.delta]
    ax.barh(ordered.language, 100 * ordered.delta, color=colors)
    ax.axvline(0, color="#2b323a", lw=1)
    ax.set(title="Validation change after adding the artwork", xlabel="Late-fusion minus text-only Macro-F1 (percentage points)")
    for label in ax.get_yticklabels():
        if label.get_text() in FOCUS:
            label.set_fontweight("bold")
    save_figure(fig, output, "fusion_gain_by_language.png")


def plot_confusion(predictions, output):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), layout="constrained")
    for language, ax in zip(FOCUS, axes):
        sample = predictions.loc[predictions.language.eq(language)]
        matrix = pd.crosstab(sample.emotion, sample.late_fusion).reindex(index=EMOTIONS, columns=EMOTIONS, fill_value=0)
        shares = matrix.div(matrix.sum(axis=1).replace(0, np.nan), axis=0)
        image = ax.imshow(shares.fillna(0), vmin=0, vmax=1, cmap="Blues")
        ax.set(xticks=range(len(EMOTIONS)), xticklabels=EMOTIONS, yticks=range(len(EMOTIONS)), yticklabels=EMOTIONS,
               title=f"{language} · late fusion", xlabel="Predicted emotion", ylabel="Annotated emotion")
        ax.tick_params(axis="x", labelrotation=45)
        for y, line in enumerate(matrix.to_numpy()):
            for x, count in enumerate(line):
                if count:
                    shade = "white" if shares.iloc[y, x] > 0.6 else "#172a3a"
                    ax.text(x, y, str(count), va="center", ha="center", color=shade, fontsize=8)
    fig.colorbar(image, ax=axes, location="right", label="Share of annotated class")
    save_figure(fig, output, "focus_confusions.png")


def plot_decoy_checks(checks, validation_rows, language_count, output):
    """Show the two discordant counts used in each local paired test."""
    figure, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    positions = np.arange(len(checks))
    original = ax.barh(positions - 0.18, checks.real_only, height=0.32, color="#16786e",
                       label="Correct only with the original artwork")
    replacement = ax.barh(positions + 0.18, checks.decoy_only, height=0.32, color="#68788c",
                          label="Correct only with the replacement artwork")
    ax.bar_label(original, padding=4, fontsize=10)
    ax.bar_label(replacement, padding=4, fontsize=10)
    passed = int(checks.p_value.lt(0.05).sum())
    ax.set_title("Original vs. replacement artwork", loc="left", fontsize=15, fontweight="bold", pad=34)
    summary = (f"{validation_rows:,} validation captions · {language_count} languages · "
               f"{passed}/{len(checks)} local checks passed at p < 0.05")
    ax.text(0, 1.03, summary, transform=ax.transAxes, fontsize=10, color="#465467")
    ax.set(yticks=positions, yticklabels=[f"Mapping {i + 1}" for i in positions],
           xlabel="Number of captions", xlim=(0, checks[["real_only", "decoy_only"]].to_numpy().max() * 1.15))
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.2)
    ax.tick_params(axis="y", length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.19), ncol=2, frameon=False, borderaxespad=0)
    save_figure(figure, output, "paired_artwork_checks.png")


def analyze(dataset, output):
    output = Path(output)
    train, val = load_data(dataset)
    predictions = pd.read_csv(output / "validation_predictions.csv", keep_default_na=False)
    metrics = pd.read_csv(output / "language_metrics.csv")
    decoy_checks = pd.read_csv(output / "decoy_checks.csv")
    bootstrap = grouped_bootstrap(predictions)
    bootstrap.to_csv(output / "cluster_bootstrap.csv", index=False)
    pd.DataFrame([decoy_cluster_interval(predictions)]).to_csv(output / "decoy_cluster_ci.csv", index=False)
    plot_data(train, val, output)
    plot_deltas(metrics, output)
    plot_confusion(predictions, output)
    plot_decoy_checks(decoy_checks, len(predictions), predictions.language.nunique(), output)

    text_correct = predictions.text_only.eq(predictions.emotion)
    fusion_correct = predictions.late_fusion.eq(predictions.emotion)
    audited = predictions.assign(outcome=np.select([~text_correct & fusion_correct, text_correct & ~fusion_correct],
                                                    ["corrected", "regressed"], default="unchanged"))
    changes = audited.loc[audited.outcome.ne("unchanged") & audited.language.isin(FOCUS)]
    samples = changes.drop_duplicates(["language", "outcome", "painting"]).groupby(["language", "outcome"]).head(3)
    samples.to_csv(output / "focus_examples.csv", index=False)
    print(bootstrap.loc[bootstrap.language.isin([*FOCUS, "Macro average"])].to_string(index=False))

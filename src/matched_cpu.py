"""Fit the sparse CPU reference on the same artwork split as the GPU pilot."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupShuffleSplit

from analysis import cluster_confusions, decoy_cluster_interval, f1_on_confusions
from experiment import (
    DECOY_SEEDS, EMOTIONS, FOCUS, SEED, ImageEvidence,
    choose_on_train, comparisons, labels_from, load_data, make_decoys,
    score_by_language, text_model, text_scores,
)

KEYS = ["painting", "language", "emotion", "caption"]
PAIRS = [
    ("cpu_multimodal", "cpu_text"),
    ("gpu_multimodal", "gpu_text"),
    ("gpu_text", "cpu_text"),
    ("gpu_multimodal", "cpu_multimodal"),
]


def checked_run(gpu_dir, dataset_revision, fit, tune, validation):
    metadata = json.loads((gpu_dir / "run_summary.json").read_text())
    required = {
        "profile": "focus", "dataset_revision": dataset_revision, "seed": SEED,
        "fit_rows": len(fit), "inner_tune_rows": len(tune), "validation_rows": len(validation),
    }
    if any(metadata.get(field) != value for field, value in required.items()):
        raise ValueError("The GPU run does not match this dataset revision, split, and seed.")

    scored = pd.read_csv(gpu_dir / "official_validation_predictions.csv", keep_default_na=False)
    if scored.duplicated(KEYS).any() or validation.duplicated(KEYS).any():
        raise ValueError("The focus validation keys must map to unique rows.")
    scored = scored[KEYS + ["text_only", "multimodal"]].rename(columns={
        "text_only": "gpu_text", "multimodal": "gpu_multimodal",
    })
    if len(scored) != len(validation):
        raise ValueError("The GPU output does not contain exactly the focus validation rows.")
    checked = validation.merge(scored, how="left", on=KEYS, validate="one_to_one", sort=False)
    if not checked[["gpu_text", "gpu_multimodal"]].isin(EMOTIONS).all().all():
        raise ValueError("The GPU output has invalid predictions or unmatched focus validation rows.")
    return checked, metadata


def paired_intervals(rows, repetitions):
    paintings = sorted(rows.painting.unique())
    languages = sorted(rows.language.unique())
    rng = np.random.default_rng(SEED)
    draws = rng.multinomial(len(paintings), [1 / len(paintings)] * len(paintings), size=repetitions)
    bootstrapped = {}
    point = {}
    for model in {model for pair in PAIRS for model in pair}:
        confusion = cluster_confusions(rows, model, paintings, languages)
        bootstrapped[model] = f1_on_confusions(np.einsum("rp,plij->rlij", draws, confusion))
        point[model] = score_by_language(rows, rows[model])

    intervals = []
    for comparison, reference in PAIRS:
        draws_difference = bootstrapped[comparison] - bootstrapped[reference]
        estimates = np.column_stack([draws_difference, np.nanmean(draws_difference, axis=1)])
        low, high = np.nanpercentile(estimates, [2.5, 97.5], axis=0)
        deltas = [point[comparison][language] - point[reference][language] for language in languages]
        for language, gain, lower, upper in zip([*languages, "Macro average"], [*deltas, np.mean(deltas)], low, high):
            intervals.append({"comparison": comparison, "reference": reference, "language": language,
                              "delta_macro_f1": gain, "ci_low": lower, "ci_high": upper})
    return pd.DataFrame(intervals)


def point_metrics(rows):
    records = []
    for model in ("cpu_text", "cpu_multimodal", "gpu_text", "gpu_multimodal"):
        scores = score_by_language(rows, rows[model])
        for language, score in scores.items():
            group = rows.loc[rows.language.eq(language)]
            records.append({"model": model, "language": language, "n": len(group), "macro_f1": score,
                            "accuracy": group.emotion.eq(group[model]).mean()})
        records.append({"model": model, "language": "Macro average", "n": len(rows),
                        "macro_f1": np.mean(list(scores.values())), "accuracy": rows.emotion.eq(rows[model]).mean()})
    return pd.DataFrame(records)


def run(dataset, cache, gpu_dir, output, repetitions=3000):
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dataset, text=True).strip()
    train, validation = load_data(dataset)
    train = train.loc[train.language.isin(FOCUS)].reset_index(drop=True)
    validation = validation.loc[validation.language.isin(FOCUS)].reset_index(drop=True)
    partition = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    fit_idx, tune_idx = next(partition.split(train, groups=train.painting))
    fit, tune = (train.iloc[idx].reset_index(drop=True) for idx in (fit_idx, tune_idx))
    if set(fit.painting) & set(tune.painting):
        raise ValueError("The training and tuning artwork sets must be disjoint.")

    with np.load(cache, allow_pickle=False) as data:
        vectors = dict(zip(data["paths"].tolist(), data["vectors"]))
        cache_revision = data["revision"].item()

    winner, weight, text_candidates, fusion_candidates, inner_gate = choose_on_train(train, vectors)
    text = text_model(winner).fit(fit.caption, fit.emotion)
    image = ImageEvidence(vectors).fit(fit)
    rows, metadata = checked_run(gpu_dir, revision, fit, tune, validation)
    logits = text_scores(text, rows)
    visual = image.score(rows.image_name)
    wrong = [image.score(make_decoys(rows, seed)) for seed in DECOY_SEEDS]
    rows["cpu_text"] = labels_from(logits)
    rows["cpu_multimodal"] = labels_from(logits + weight * visual)
    rows["late_fusion"] = rows.cpu_multimodal
    rows["decoy"] = labels_from(logits + weight * wrong[0])

    output.mkdir(parents=True, exist_ok=True)
    metrics = point_metrics(rows)
    metrics.to_csv(output / "point_metrics.csv", index=False)
    paired_intervals(rows, repetitions).to_csv(output / "paired_cluster_intervals.csv", index=False)
    rows[KEYS + ["image_name", "cpu_text", "cpu_multimodal", "gpu_text", "gpu_multimodal", "decoy"]].to_csv(
        output / "paired_predictions.csv", index=False,
    )
    pd.DataFrame(comparisons(rows, logits, visual, weight, wrong)).to_csv(output / "cpu_local_decoys.csv", index=False)
    decoy_interval = decoy_cluster_interval(rows, repetitions)
    provenance = {
        "dataset_revision": revision, "image_cache_revision": cache_revision,
        "gpu_run": gpu_dir.name, "gpu_backbone_revision": metadata["backbone_revision"],
        "languages": list(FOCUS), "seed": SEED, "scikit_learn_version": sklearn.__version__,
        "split_sizes": {name: {"rows": len(split), "paintings": split.painting.nunique()}
                        for name, split in (("fit", fit), ("tune", tune), ("validation", validation))},
        "cpu_text_model": winner, "cpu_visual_weight": weight, "cpu_inner_decoy_gate": inner_gate,
        "cpu_text_candidates": text_candidates, "cpu_fusion_candidates": fusion_candidates,
        "cpu_seed_42_decoy_cluster_interval": decoy_interval, "bootstrap_draws": repetitions,
    }
    (output / "matched_summary.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("gpu_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bootstrap", type=int, default=3000)
    arguments = parser.parse_args()
    run(arguments.dataset, arguments.cache, arguments.gpu_dir, arguments.output, arguments.bootstrap)

"""Compare a language-specific artwork-neighbor head on the fixed focus split."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from experiment import (
    DECOY_SEEDS, EMOTIONS, FOCUS, SEED, comparisons, labels_from, load_data,
    macro_f1, make_decoys, score_by_language, text_model, text_scores,
)


class ArtworkNeighbors:
    """Estimate class evidence from similar fit artworks within each language."""

    def __init__(self, vectors, fit):
        self.vectors = vectors
        self.groups = {}
        for language, group in fit.groupby("language"):
            counts = pd.crosstab(group.image_name, group.emotion).reindex(columns=EMOTIONS, fill_value=0)
            values = counts.to_numpy(dtype=np.float32)
            prior = (values.sum(axis=0) + 1) / (values.sum() + len(EMOTIONS))
            probability = (values + 8 * prior) / (values.sum(axis=1, keepdims=True) + 8)
            self.groups[language] = (np.stack([vectors[name] for name in counts.index]), probability, prior)

    def evidence(self, rows, neighbors):
        output = np.empty((len(rows), len(EMOTIONS)), dtype=np.float32)
        for language, group in rows.groupby("language"):
            embeddings, distribution, prior = self.groups[language]
            names, inverse = np.unique(group.image_name.to_numpy(dtype=str), return_inverse=True)
            scores = np.stack([self.vectors[name] for name in names]) @ embeddings.T
            k = min(neighbors, scores.shape[1])
            indices = np.argpartition(scores, -k, axis=1)[:, -k:]
            similarity = np.take_along_axis(scores, indices, axis=1)
            weights = np.exp((similarity - similarity.max(axis=1, keepdims=True)) / .05)
            weights /= weights.sum(axis=1, keepdims=True)
            vote = (weights[:, :, None] * distribution[indices]).sum(axis=1)
            output[group.index] = (np.log(vote) - np.log(prior))[inverse]
        return output


def visual_scores(model, frame, neighbors):
    real = model.evidence(frame, neighbors)
    wrong = [model.evidence(frame.assign(image_name=make_decoys(frame, seed)), neighbors) for seed in DECOY_SEEDS]
    return real, wrong


def run(dataset, cache, matched, output):
    training, validation = load_data(dataset)
    train = training.loc[training.language.isin(FOCUS)].reset_index(drop=True)
    validation = validation.loc[validation.language.isin(FOCUS)].reset_index(drop=True)
    split = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED)
    fit_idx, tune_idx = next(split.split(train, groups=train.painting))
    fit, tune = (train.iloc[idx].reset_index(drop=True) for idx in (fit_idx, tune_idx))
    with np.load(cache, allow_pickle=False) as data:
        vectors = dict(zip(data["paths"].tolist(), data["vectors"]))
    text_kind = json.loads(matched.read_text())["cpu_text_model"]
    text = text_model(text_kind).fit(fit.caption, fit.emotion)
    image = ArtworkNeighbors(vectors, fit)
    tune_text = text_scores(text, tune)
    candidates = []
    for neighbors in (16, 48, 96):
        real, wrong = visual_scores(image, tune, neighbors)
        for weight in (0.2, 0.4, 0.8, 1.6, 3.2):
            checks = comparisons(tune, tune_text, real, weight, wrong)
            candidates.append({"neighbors": neighbors, "weight": weight,
                               "inner_macro_f1": macro_f1(tune, labels_from(tune_text + weight * real)),
                               "inner_decoy_passes": int(sum(check["p_value"] < .05 for check in checks))})
    eligible = [item for item in candidates if item["inner_decoy_passes"] >= 3]
    chosen = max(eligible or candidates, key=lambda item: (item["inner_macro_f1"], -item["weight"], -item["neighbors"]))
    validation_text = text_scores(text, validation)
    real, wrong = visual_scores(image, validation, chosen["neighbors"])
    text_labels = labels_from(validation_text)
    fusion_labels = labels_from(validation_text + chosen["weight"] * real)
    checks = comparisons(validation, validation_text, real, chosen["weight"], wrong)
    report = {"fit_rows": len(fit), "tune_rows": len(tune), "validation_rows": len(validation),
              "candidate": chosen, "inner_gate": bool(eligible),
              "text_macro_f1": macro_f1(validation, text_labels),
              "fusion_macro_f1": macro_f1(validation, fusion_labels),
              "fusion_by_language": score_by_language(validation, fusion_labels),
              "decoy_passes": int(sum(check["p_value"] < .05 for check in checks))}
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(candidates).to_csv(output / "inner_candidates.csv", index=False)
    pd.DataFrame(checks).to_csv(output / "validation_decoy_checks.csv", index=False)
    validation[["painting", "image_name", "language", "caption", "emotion"]].assign(
        text_only=text_labels, multimodal=fusion_labels
    ).to_csv(output / "validation_predictions.csv", index=False)
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("dataset", "cache", "matched", "out"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    run(args.dataset, args.cache, args.matched, args.out)

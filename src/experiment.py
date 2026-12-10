"""Train, evaluate, and export the ArtEmotion-28 ST1 development system."""

import argparse
import json
import subprocess
import time
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.svm import LinearSVC

EMOTIONS = np.array(sorted("amusement awe contentment excitement anger disgust fear sadness".split()))
FOCUS = ("Swahili", "Hausa")
SEED = 42
FUSION_WEIGHTS = (0.05, 0.1, 0.2, 0.4, 0.8, 1.6)
DECOY_SEEDS = (42, 1042, 2042, 3042, 4042)


def load_data(dataset):
    data = pd.read_csv(dataset / "annotations" / "artelingo28_train_val.csv")
    data = data.loc[data.emotion.isin(EMOTIONS)].copy()
    data["language"] = data.language.replace({"english": "English", "arabic": "Arabic", "chinese": "Chinese"})
    data["caption"] = data.caption.fillna("")
    splits = [data.loc[data.split.eq(split)].reset_index(drop=True) for split in ("train", "val")]
    if set(splits[0].painting) & set(splits[1].painting):
        raise ValueError("An artwork appears in both train and validation.")
    return splits


def score_by_language(rows, labels):
    evaluation = rows[["language", "emotion"]].assign(predicted=labels)
    return {
        language: float(f1_score(group.emotion, group.predicted, labels=sorted(group.emotion.unique()), average="macro", zero_division=0))
        for language, group in evaluation.groupby("language")
    }


def macro_f1(rows, labels):
    return float(np.mean(list(score_by_language(rows, labels).values())))


def text_model(kind):
    character = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, max_features=100_000, sublinear_tf=True, dtype=np.float32)
    if kind == "char":
        features = character
    elif kind == "char_word":
        word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=3, max_features=65_000,
                               token_pattern=r"(?u)\b\w+\b", sublinear_tf=True, dtype=np.float32)
        features = FeatureUnion([("character", character), ("word", word)], transformer_weights={"word": 0.8})
    else:
        raise ValueError(f"Unknown text model: {kind}")
    return make_pipeline(features, LinearSVC(C=1.0, class_weight="balanced", dual="auto", random_state=SEED, max_iter=2500))


def text_scores(model, rows):
    if not np.array_equal(model.classes_, EMOTIONS):
        raise ValueError("Training split must contain all eight labels.")
    return model.decision_function(rows.caption)


class ImageEvidence:
    """Estimate visual class evidence from smoothed artwork-level label counts."""

    def __init__(self, vectors):
        self.vectors = vectors
        self.model = Ridge(alpha=10.0)

    def fit(self, frame):
        counts = pd.crosstab(frame.image_name, frame.emotion).reindex(columns=EMOTIONS, fill_value=0)
        observed = counts.to_numpy(dtype=float)
        prior = (observed.sum(axis=0) + 1) / (observed.sum() + len(EMOTIONS))
        total = observed.sum(axis=1)
        posterior = (observed + 24 * prior) / (total[:, None] + 24)
        targets = np.log(posterior) - np.log(prior)
        self.model.fit(np.stack([self.vectors[name] for name in counts.index]), targets)
        return self

    def score(self, image_names):
        unique, inverse = np.unique(np.asarray(image_names, dtype=str), return_inverse=True)
        scores = self.model.predict(np.stack([self.vectors[name] for name in unique]))
        return scores[inverse]


def labels_from(scores):
    return EMOTIONS[np.asarray(scores).argmax(axis=1)]


def make_decoys(rows, seed):
    """Cycle distinct artwork names within each language, preserving row order."""
    rng = np.random.default_rng(seed)
    output = rows.image_name.copy()
    for language, group in rows.groupby("language"):
        names = rng.permutation(np.array(sorted(group.image_name.unique())))
        if len(names) < 2:
            raise ValueError(f"Decoy pairing needs two paintings for {language}.")
        mapping = dict(zip(names, np.roll(names, 1)))
        output.loc[group.index] = group.image_name.map(mapping)
    if output.eq(rows.image_name).any():
        raise AssertionError("A decoy matches its real artwork.")
    return output


def paired_check(rows, real, wrong):
    real_correct = real == rows.emotion.to_numpy()
    wrong_correct = wrong == rows.emotion.to_numpy()
    better = int(np.sum(real_correct & ~wrong_correct))
    worse = int(np.sum(wrong_correct & ~real_correct))
    p_value = binomtest(better, better + worse, alternative="greater").pvalue if better + worse else 1.0
    return {"real_only": better, "decoy_only": worse, "p_value": p_value,
            "accuracy_delta": float(real_correct.mean() - wrong_correct.mean())}


def comparisons(frame, scores, visual, weight, decoy_scores):
    true_prediction = labels_from(scores + weight * visual)
    return [dict(seed=seed, **paired_check(frame, true_prediction, labels_from(scores + weight * decoy)))
            for seed, decoy in zip(DECOY_SEEDS, decoy_scores)]


def choose_on_train(train, vectors):
    train_ids, holdout_ids = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(train, groups=train.painting))
    fit = train.iloc[train_ids].reset_index(drop=True)
    holdout = train.iloc[holdout_ids].reset_index(drop=True)
    image = ImageEvidence(vectors).fit(fit)
    visual_scores = image.score(holdout.image_name)
    decoys = [image.score(make_decoys(holdout, seed)) for seed in DECOY_SEEDS]
    text_candidates = []
    predictions = {}
    for kind in ("char", "char_word"):
        print(f"Inner split: fitting {kind}", flush=True)
        model = text_model(kind).fit(fit.caption, fit.emotion)
        predictions[kind] = text_scores(model, holdout)
        text_candidates.append({"model": kind, "macro_f1": macro_f1(holdout, labels_from(predictions[kind]))})
    winner = max(text_candidates, key=lambda result: result["macro_f1"])["model"]
    best_scores = predictions[winner]
    fusion_candidates = []
    for weight in FUSION_WEIGHTS:
        checks = comparisons(holdout, best_scores, visual_scores, weight, decoys)
        fusion_candidates.append({"weight": weight, "macro_f1": macro_f1(holdout, labels_from(best_scores + weight * visual_scores)),
                                  "significant_checks": int(sum(x["p_value"] < 0.05 for x in checks)),
                                  "mean_real_accuracy_gain": float(np.mean([x["accuracy_delta"] for x in checks]))})
    eligible = [row for row in fusion_candidates if row["significant_checks"] >= 3]
    pool = eligible or fusion_candidates
    best_fusion = max(pool, key=lambda row: (row["macro_f1"], -row["weight"]))
    return winner, best_fusion["weight"], text_candidates, fusion_candidates, bool(eligible)


def save_archive(input_csv, file_path, text, vision, weight):
    inputs = pd.read_csv(input_csv, dtype={"id": str})
    if inputs.id.isna().any() or not inputs.id.is_unique:
        raise ValueError("The official phase input must have one unique ID per row.")
    inputs["caption"] = inputs.caption.fillna("")
    scores = text_scores(text, inputs)
    predictions = {"predictions_text.csv": labels_from(scores),
                   "predictions_multimodal.csv": labels_from(scores + weight * vision.score(inputs.image))}
    repeated_text = inputs.assign(label=predictions["predictions_text.csv"]).groupby("caption").label.nunique()
    if (repeated_text > 1).any():
        raise AssertionError("Text-only predictions vary for identical captions.")
    with ZipFile(file_path, "w", ZIP_DEFLATED) as archive:
        for filename, labels in predictions.items():
            archive.writestr(filename, inputs[["id"]].assign(label=labels).to_csv(index=False))
    with ZipFile(file_path) as archive:
        for filename in predictions:
            with archive.open(filename) as stream:
                output = pd.read_csv(stream, dtype={"id": str})
            if list(output.columns) != ["id", "label"] or not output.id.equals(inputs.id) or not output.label.isin(EMOTIONS).all():
                raise AssertionError(f"Output format check failed: {filename}")
    return len(inputs)


def check_evaluation_artworks(labeled, test_dir):
    """Use the organizers' ST3 manifest of evaluation paintings across subtasks."""
    manifest = pd.read_csv(test_dir / "st3_test.csv", usecols=["painting", "image"], dtype=str)
    if manifest.empty or manifest.isna().any().any():
        raise ValueError("The evaluation artwork manifest is empty or incomplete.")
    overlap = labeled.painting.isin(manifest.painting) | labeled.image_name.isin(manifest.image)
    if overlap.any():
        count = labeled.loc[overlap, "painting"].nunique()
        raise ValueError(f"Training annotations contain {count} evaluation paintings.")


def run(dataset, cache, output, phase="dev", selection=None):
    started = time.monotonic()
    train, val = load_data(dataset)
    output.mkdir(parents=True, exist_ok=True)
    with np.load(cache, allow_pickle=False) as embeddings:
        vectors = dict(zip(embeddings["paths"].tolist(), embeddings["vectors"]))
        revision = embeddings["revision"].item()
    if phase == "test":
        if selection is None:
            raise ValueError("The evaluation run needs a configuration frozen during development.")
        phase_path = dataset / "phase_inputs" / "test" / "st1_test.csv"
        if not phase_path.is_file():
            raise FileNotFoundError("Official ST1 evaluation data has not been released in this dataset checkout.")
        config = json.loads(selection.read_text())
        if config["encoder_revision"] != revision:
            raise ValueError("The image cache does not match the encoder revision frozen during development.")
        combined = pd.concat([train, val], ignore_index=True)
        check_evaluation_artworks(combined, phase_path.parent)
        model = text_model(config["model"]).fit(combined.caption, combined.emotion)
        visual = ImageEvidence(vectors).fit(combined)
        archive = output / "st1_test.zip"
        count = save_archive(phase_path, archive, model, visual, config["weight"])
        dataset_revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dataset, text=True).strip()
        metadata = {
            "dataset_revision": dataset_revision,
            "encoder_revision": revision,
            "model": config["model"],
            "weight": config["weight"],
            "training_captions": len(combined),
            "rows_per_csv": count,
            "archive_sha256": sha256(archive.read_bytes()).hexdigest(),
        }
        (output / "evaluation_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"Exported {count} evaluation IDs.", flush=True)
        return

    winner, weight, text_inner, fusion_inner, eligible = choose_on_train(train, vectors)
    selection_summary = {"model": winner, "weight": weight, "inner_decoy_gate_met": eligible,
                         "text_candidates": text_inner, "fusion_candidates": fusion_inner}
    (output / "development_selection.json").write_text(json.dumps(selection_summary, indent=2) + "\n")
    print(f"Refitting on official train: {winner}, image weight {weight}", flush=True)
    model = text_model(winner).fit(train.caption, train.emotion)
    visual = ImageEvidence(vectors).fit(train)
    real_text = text_scores(model, val)
    real_visual = visual.score(val.image_name)
    score_sets = {"text_only": real_text, "image_only": real_visual, "late_fusion": real_text + weight * real_visual}
    if winner != "char":
        print("Fitting character-only reference baseline", flush=True)
        baseline = text_model("char").fit(train.caption, train.emotion)
        score_sets["char_reference"] = text_scores(baseline, val)
    all_scores = {name: score_by_language(val, labels_from(score)) for name, score in score_sets.items()}
    metrics = pd.DataFrame(all_scores).rename_axis("language").reset_index()
    metrics["delta"] = metrics.late_fusion - metrics.text_only
    metrics["validation_examples"] = metrics.language.map(val.language.value_counts())
    metrics.to_csv(output / "language_metrics.csv", index=False)

    audit = val[["painting", "image_name", "language", "caption", "emotion"]].copy()
    for name, scores in score_sets.items():
        audit[name] = labels_from(scores)
    decoys = [visual.score(make_decoys(val, seed)) for seed in DECOY_SEEDS]
    audit["decoy"] = labels_from(real_text + weight * decoys[0])
    audit.to_csv(output / "validation_predictions.csv", index=False)
    checks = comparisons(val, real_text, real_visual, weight, decoys)
    pd.DataFrame(checks).to_csv(output / "decoy_checks.csv", index=False)
    archive_rows = save_archive(dataset / "phase_inputs" / "dev" / "st1_test.csv", output / "st1_dev.zip", model, visual, weight)
    summary = {"train_rows": len(train), "validation_rows": len(val), "train_paintings": train.painting.nunique(),
               "validation_paintings": val.painting.nunique(), "languages": val.language.nunique(), "archive_rows_per_csv": archive_rows,
               **selection_summary, "validation_macro_f1": {name: float(np.mean(list(values.values()))) for name, values in all_scores.items()},
               "focus_languages": list(FOCUS), "encoder_revision": revision, "sklearn_version": sklearn.__version__,
               "seed": SEED, "seconds": round(time.monotonic() - started, 2)}
    (output / "development_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--phase", choices=("dev", "test"), default="dev")
    parser.add_argument("--selection", type=Path)
    arguments = parser.parse_args()
    run(arguments.dataset, arguments.cache, arguments.output, arguments.phase, arguments.selection)

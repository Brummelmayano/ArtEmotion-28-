"""Audit an archived ArtEmotion ST1 focus run against pinned annotations."""

import argparse
import json
import subprocess
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.model_selection import GroupShuffleSplit

from analysis import cluster_confusions, f1_on_confusions
from experiment import DECOY_SEEDS, EMOTIONS, FOCUS, load_data, make_decoys, paired_check, score_by_language

KEY = ["painting", "language", "emotion", "caption"]
SYSTEMS = ["cpu_text", "cpu_fusion", "gpu_text", "gpu_fusion"]
COMPARISONS = {
    "gpu_fusion_minus_text": ("gpu_fusion", "gpu_text"),
    "gpu_text_minus_historical_cpu_text": ("gpu_text", "cpu_text"),
    "gpu_fusion_minus_historical_cpu_fusion": ("gpu_fusion", "cpu_fusion"),
}


def attach_predictions(validation, source, names):
    """Check a one-to-one alignment, including repeated annotations."""
    source = source.loc[source.language.isin(validation.language.unique())].copy()
    result = validation[KEY].copy()
    for table in (source, result):
        table["occurrence"] = table.groupby(KEY, dropna=False).cumcount()
    indexed = source.set_index(KEY + ["occurrence"])
    target = pd.MultiIndex.from_frame(result[KEY + ["occurrence"]])
    if len(indexed) != len(target) or not target.isin(indexed.index).all():
        raise ValueError("Predictions and pinned validation rows do not match.")
    for output_name, source_name in names.items():
        result[output_name] = indexed[source_name].reindex(target).to_numpy()
        if not result[output_name].isin(EMOTIONS).all():
            raise ValueError(f"Unrecognized prediction labels in {source_name}.")
    return result.drop(columns="occurrence")


def get_metrics(rows, names):
    records = []
    for name in names:
        values = score_by_language(rows, rows[name])
        for language, group in rows.groupby("language"):
            records.append({"system": name, "language": language, "captions": len(group),
                            "macro_f1": values[language], "accuracy": group[name].eq(group.emotion).mean()})
        records.append({"system": name, "language": "Focus average", "captions": len(rows),
                        "macro_f1": np.mean(list(values.values())), "accuracy": rows[name].eq(rows.emotion).mean()})
    return pd.DataFrame(records)


def paired_intervals(rows, names, comparisons, repeats=10_000, seed=42):
    """Resample artwork clusters and keep every model's predictions paired."""
    artworks = sorted(rows.painting.unique())
    languages = sorted(rows.language.unique())
    n = len(artworks)
    draws = np.random.default_rng(seed).multinomial(n, [1 / n] * n, size=repeats)
    observed, resampled = {}, {}
    for name in names:
        counts = cluster_confusions(rows, name, artworks, languages)
        sampled = f1_on_confusions(np.einsum("rp,plij->rlij", draws, counts, optimize=True))
        observed[name] = f1_on_confusions(counts.sum(axis=0))
        resampled[name] = np.column_stack((sampled, np.nanmean(sampled, axis=1)))
    records = []
    for label, (a, b) in comparisons.items():
        difference = observed[a] - observed[b]
        effect = [*difference, float(np.nanmean(difference))]
        low, high = np.nanpercentile(resampled[a] - resampled[b], [2.5, 97.5], axis=0)
        records.extend({"comparison": label, "language": lang, "delta": delta,
                        "ci_low": lo, "ci_high": hi}
                       for lang, delta, lo, hi in zip([*languages, "Focus average"], effect, low, high))
    return pd.DataFrame(records)


def verify_decoys(run, summary):
    checks = pd.read_csv(run / "official_validation_local_decoys.csv")
    if tuple(checks.seed) != DECOY_SEEDS:
        raise ValueError("Decoy seed list differs from the archived notebook.")
    p_values = [binomtest(int(real), int(real + wrong), alternative="greater").pvalue if real + wrong else 1.0
                for real, wrong in zip(checks.real_only, checks.wrong_only)]
    if not np.allclose(p_values, checks.p_value, rtol=1e-8, atol=1e-12):
        raise ValueError("Archived decoy p-values do not match the paired counts.")
    checks["passed_local_threshold"] = checks.p_value.lt(.05)
    if int(checks.passed_local_threshold.sum()) != summary["validation_local_decoy_passes"]:
        raise ValueError("Archived summary disagrees with the validation audit.")
    return checks


def attach_counterfactuals(validation, exported, rows, checks, summary):
    """Verify each diagnostic image map and reproduce results from saved labels."""
    neutral = "neutral_image_prediction"
    alternatives = [neutral, *(f"decoy_prediction_{seed}" for seed in DECOY_SEEDS)]
    predictions = attach_predictions(validation, exported, {name: name for name in alternatives})
    rows[alternatives] = predictions[alternatives]
    if not validation[KEY + ["image_name"]].equals(exported[KEY + ["image_name"]]):
        raise ValueError("Counterfactual predictions are not in the official validation order.")
    for record in checks.itertuples(index=False):
        seed = record.seed
        if not make_decoys(validation, seed).equals(exported[f"decoy_image_{seed}"]):
            raise ValueError(f"The exported image map differs for seed {seed}.")
        check = paired_check(rows, rows.gpu_fusion, rows[f"decoy_prediction_{seed}"])
        if (check["real_only"], check["decoy_only"]) != (record.real_only, record.wrong_only):
            raise ValueError(f"Counterfactual labels disagree with the paired counts for seed {seed}.")
    neutral_scores = score_by_language(rows, rows[neutral])
    np.testing.assert_allclose(np.mean(list(neutral_scores.values())), summary["neutral_image_macro_f1"], rtol=1e-9)
    expected_gate = int(checks.passed_local_threshold.sum()) >= 3
    if summary["validation_gate"] != expected_gate or summary["candidate_eligible"] != (summary["inner_gate"] and expected_gate):
        raise ValueError("The local export gate does not match the saved evidence.")
    return alternatives


def verify_reported_metrics(rows, run, summary, metrics):
    original = pd.read_csv(run / "official_validation_by_language.csv").set_index("language")
    for key, label in {"majority": "majority", "text_only": "gpu_text", "multimodal": "gpu_fusion"}.items():
        values = metrics.loc[metrics.system.eq(label)].set_index("language")
        focus = values.loc["Focus average"]
        np.testing.assert_allclose(values.loc[original.index, "macro_f1"], original[key], rtol=1e-9)
        np.testing.assert_allclose([focus.macro_f1, focus.accuracy],
                                   [summary["macro_f1"][key], summary["accuracy"][key]], rtol=1e-9)
    if len(rows) != summary["validation_rows"]:
        raise ValueError("Validation row count differs from the archived summary.")


def audit_learning_curves(run, summary):
    text = pd.read_csv(run / "text_learning_curve.csv")
    epochs = text.loc[text.eval_macro_f1.notna()]
    best_text = epochs.loc[epochs.eval_macro_f1.idxmax()]
    step = int(Path(summary["text_best_checkpoint"]).name.split("-")[-1])
    if best_text.step != step or not np.isclose(best_text.eval_macro_f1, summary["text_inner_macro_f1"]):
        raise ValueError("The best text checkpoint does not match the training log.")
    fusion = pd.read_csv(run / "fusion_learning_curve.csv")
    best_fusion = fusion.loc[fusion.inner_macro_f1.idxmax()]
    np.testing.assert_allclose(best_fusion.inner_macro_f1, summary["visual_best_inner_macro_f1"])
    weights = pd.read_csv(run / "fusion_weight_selection.csv")
    eligible = weights.loc[weights.local_passes.ge(3)]
    pool = eligible if len(eligible) else weights
    if not len(eligible) and summary.get("evaluated_weight_role") == "diagnostic_fixed":
        pool = weights.loc[weights.weight.eq(1.0)]
    chosen = pool.sort_values(["macro_f1", "weight"], ascending=[False, True]).iloc[0]
    if bool(len(eligible)) != summary["inner_gate"] or not np.isclose(chosen.weight, summary["weight"]):
        raise ValueError("The selected weight disagrees with the saved inner protocol.")
    return {"text_best_epoch": int(best_text.epoch), "text_epochs_evaluated": len(epochs),
            "text_loss_min_epoch": int(epochs.loc[epochs.eval_loss.idxmin(), "epoch"]),
            "text_runtime_seconds": float(text.train_runtime.dropna().iloc[-1]),
            "fusion_best_epoch": int(best_fusion.epoch), "selected_weight_inner_passes": int(chosen.local_passes),
            "best_inner_passes": int(weights.local_passes.max())}


def write_class_audit(rows, out):
    records = []
    for lang, group in rows.groupby("language"):
        for model in ["gpu_text", "gpu_fusion"]:
            for label in EMOTIONS:
                gold, predicted = group.emotion.eq(label), group[model].eq(label)
                tp = int((gold & predicted).sum())
                total = int(gold.sum() + predicted.sum())
                records.append({"language": lang, "system": model, "emotion": label,
                                "gold_support": int(gold.sum()), "true_positives": tp,
                                "predicted_count": int(predicted.sum()), "f1": 2 * tp / total if total else 0.0})
    pd.DataFrame(records).to_csv(out / "class_metrics.csv", index=False)
    text_correct = rows.gpu_text.eq(rows.emotion)
    fusion_correct = rows.gpu_fusion.eq(rows.emotion)
    changed = rows.loc[rows.gpu_text.ne(rows.gpu_fusion)].copy()
    changed["outcome"] = np.select([~text_correct[changed.index] & fusion_correct[changed.index],
                                     text_correct[changed.index] & ~fusion_correct[changed.index]],
                                    ["corrected", "regressed"], default="both_wrong")
    changed.to_csv(out / "changed_predictions.csv", index=False)
    return {"changed": len(changed), "corrected": int((~text_correct & fusion_correct).sum()),
            "regressed": int((text_correct & ~fusion_correct).sum())}


def audit(dataset, gpu, cpu, out, archive=None, matched=None, prior_gpu=None):
    train, validation = load_data(dataset)
    status = json.loads((gpu / "run_status.json").read_text())
    summary = json.loads((gpu / "run_summary.json").read_text())
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dataset, text=True).strip()
    if revision != summary["dataset_revision"]:
        raise ValueError("The local checkout differs from the Colab dataset revision.")
    if status["stage"] != "complete" or summary["profile"] != "focus":
        raise ValueError("This audit expects a completed focus run.")
    if archive is not None and status["archive"] != archive.name:
        raise ValueError("The Colab status and archive names differ.")
    train = train.loc[train.language.isin(FOCUS)].reset_index(drop=True)
    validation = validation.loc[validation.language.isin(FOCUS)].reset_index(drop=True)
    fit, tune = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=summary["seed"]).split(train, groups=train.painting))
    if (len(fit), len(tune)) != (summary["fit_rows"], summary["inner_tune_rows"]):
        raise ValueError("Archived fit/tune sizes do not match the pinned split.")
    gpu_rows = pd.read_csv(gpu / "official_validation_predictions.csv", keep_default_na=False)
    rows = attach_predictions(validation, gpu_rows, {"majority": "majority", "gpu_text": "text_only", "gpu_fusion": "multimodal"})
    cpu_rows = pd.read_csv(cpu, keep_default_na=False)
    old = attach_predictions(validation, cpu_rows, {"cpu_text": "text_only", "cpu_fusion": "late_fusion"})
    rows[["cpu_text", "cpu_fusion"]] = old[["cpu_text", "cpu_fusion"]]
    names, comparisons = list(SYSTEMS), dict(COMPARISONS)
    if matched is not None:
        matched_rows = pd.read_csv(matched, keep_default_na=False)
        comparable = attach_predictions(validation, matched_rows, {"matched_cpu_text": "cpu_text", "matched_cpu_fusion": "cpu_multimodal"})
        rows[comparable.columns.difference(KEY)] = comparable[comparable.columns.difference(KEY)]
        names += ["matched_cpu_text", "matched_cpu_fusion"]
        comparisons.update({"gpu_text_minus_matched_cpu_text": ("gpu_text", "matched_cpu_text"),
                            "gpu_fusion_minus_matched_cpu_fusion": ("gpu_fusion", "matched_cpu_fusion"),
                            "matched_cpu_fusion_minus_text": ("matched_cpu_fusion", "matched_cpu_text")})
    if prior_gpu is not None:
        prior = pd.read_csv(prior_gpu, keep_default_na=False)
        gpu_reference = {"prior_gpu_text": "text_only", "prior_gpu_fusion": "multimodal"}
        comparison = attach_predictions(validation, prior, gpu_reference)
        rows[list(gpu_reference)] = comparison[list(gpu_reference)]
        names.extend(gpu_reference)
        comparisons.update({"gpu_text_minus_prior_gpu_text": ("gpu_text", "prior_gpu_text"),
                            "gpu_fusion_minus_prior_gpu_fusion": ("gpu_fusion", "prior_gpu_fusion")})
    checks = verify_decoys(gpu, summary)
    if "neutral_image_macro_f1" in summary:
        alternatives = attach_counterfactuals(validation, gpu_rows, rows, checks, summary)
        names.extend(alternatives)
        comparisons.update({f"gpu_fusion_minus_{name}": ("gpu_fusion", name) for name in alternatives})
    metrics = get_metrics(rows, [*names, "majority"])
    verify_reported_metrics(rows, gpu, summary, metrics)
    out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out / "metrics.csv", index=False)
    paired_intervals(rows, names, comparisons).to_csv(out / "paired_f1_intervals.csv", index=False)
    checks.to_csv(out / "verified_decoys.csv", index=False)
    transitions = write_class_audit(rows, out)
    evidence = {"run_id": status["run_id"], "dataset_revision": summary["dataset_revision"],
                "archive_sha256": sha256(archive.read_bytes()).hexdigest() if archive else None,
                "validation_captions": len(rows), "validation_paintings": validation.painting.nunique(),
                "fit_paintings": train.iloc[fit].painting.nunique(), "tune_paintings": train.iloc[tune].painting.nunique(),
                "n_training_seeds": 1, "bootstrap_draws": 10_000, "seed": 42, "local_decoy_passes": int(checks.passed_local_threshold.sum()),
                "official_export_eligible_profile": False, **audit_learning_curves(gpu, summary), **transitions}
    (out / "audit_summary.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(metrics.loc[metrics.language.eq("Focus average")].round(6).to_string(index=False))
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("dataset", "gpu", "cpu", "out"):
        parser.add_argument(argument, type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--matched", type=Path)
    parser.add_argument("--prior-gpu", type=Path, help="Predictions from the original matched GPU focus pilot.")
    args = parser.parse_args()
    audit(args.dataset, args.gpu, args.cpu, args.out, args.archive, args.matched, args.prior_gpu)

"""Summarize data coverage and exact caption recurrence."""

import argparse
import json
from pathlib import Path

import pandas as pd

from experiment import FOCUS, load_data


def summarize(dataset):
    train, val = load_data(dataset)
    keys = ["language", "normalized_caption"]

    def normalized(frame):
        return frame.assign(normalized_caption=frame.caption.str.casefold().str.split().str.join(" "))

    training_keys = normalized(train)[keys].drop_duplicates().assign(seen=True)
    augmented = normalized(val).merge(training_keys, on=keys, how="left", validate="many_to_one")
    augmented["seen"] = augmented.seen.eq(True)  # Unmatched captions have no training occurrence.
    painting_emotions = val.groupby(["painting", "language"]).emotion.agg(["size", "nunique"])
    repeated = painting_emotions.loc[painting_emotions["size"].ge(2)]
    return {
        "training_rows": len(train),
        "validation_rows": len(val),
        "training_labels": train.emotion.value_counts().to_dict(),
        "validation_painting_language_groups_with_multiple_captions": len(repeated),
        "validation_groups_with_multiple_emotion_labels": int(repeated["nunique"].gt(1).sum()),
        "validation_rows_with_same_normalized_caption_and_language_in_train": int(augmented.seen.sum()),
        "focus": {
            lang: {"train_rows": int(train.language.eq(lang).sum()),
                   "val_rows": int(val.language.eq(lang).sum()),
                   "recurring_caption_rows": int(augmented.loc[augmented.language.eq(lang), "seen"].sum())}
            for lang in FOCUS
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = summarize(args.dataset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(data, indent=2))

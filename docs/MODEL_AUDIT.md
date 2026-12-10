# Model audit and GPU upgrade

## Status

The initial CPU run remains the full-language reference. The original AfroXLMR focus run has the highest observed two-language Macro-F1. Neither GPU run passed the local validation stability gate. The contrastive follow-up scored 0.5676 with the correct painting and 0.5685 with a neutral image vector. [Paired focus analysis](SYSTEM_PAPER_DRAFT.md#contrastive-follow-up-and-neutral-control)

## What the initial experiment trained

- A class-balanced `LinearSVC` over TF-IDF features, with character-only and character-plus-word alternatives. The experiment selected the representation on an artwork-grouped partition of the official training split and fitted the selected reference on all 152,447 official training examples. The solver allowed up to 2,500 iterations. It had no neural epochs, and the number of actual solver iterations was not saved.
- A frozen, int8 CLIP image encoder, cached once for all 1,658 paintings. A `Ridge` model regressed smoothed per-artwork emotion evidence. It pooled captions across languages and did not learn caption-specific visual evidence.
- Late fusion combined text scores and image evidence using an inner-split-selected weight of 0.8. All 8,057 development captions were scored after selection. The previous score is an empirical reference for this configuration, not an architecture ceiling.

## Reading the score

| System | Macro-F1, 28 languages | Accuracy, pooled rows | Evidence |
|---|---:|---:|---|
| Majority label by language | 0.0677 | 0.3633 | Majority label learned from official `train`, evaluated on `val` |
| Uniform random | 0.1051 | 0.1250 expected | Mean Macro-F1 from 40 seeded draws on `val` |
| Character-only reference | 0.5326 | — | Our fitted TF-IDF baseline |
| Text-only, character and word | 0.5319 | 0.6239 | Our selected sparse classifier |
| Multimodal, late fusion | 0.5365 | 0.6322 | Our selected CPU multimodal run |
| Organizer text-only, XLM-R-base | 0.550 | — | Published reference, not reproduced in this workspace |
| Organizer multimodal, XLM-R-base + ViT | 0.535 | — | Published reference, not reproduced in this workspace |
| Organizer image-only, ViT | 0.161 | — | Published ablation, not reproduced in this workspace |

Macro-F1 averages eight emotion-class F1s where observed in each language, then averages languages. Accuracy pools every correct caption. The character-plus-word representation won the inner split and was fractionally behind the character-only reference on official validation. Changing the selection after looking at official validation would alter the experiment's selection protocol.

The organizer starts from pretrained XLM-R-base and ViT-base, concatenates their first-token representations, and fine-tunes both end to end. It allows eight epochs, uses batch size 32 with a learning rate of `2e-5`, and stops after two epochs without improvement. Both best checkpoints occurred at epoch 4. The organizer also reports a multimodal loss relative to its own text baseline in 19 of 28 languages. [Organizer implementation and results](https://github.com/artemotion-28/artemotion-28/blob/290e1979614985eb0338084616b00beabce637e7/baselines/st1/README.md)

The organizer code selects checkpoints by pooled validation Macro-F1 and reports its final official metric by language. Our notebook selects by the per-language metric on the artwork-grouped inner split. Treat the published scores as benchmark references and use the matched notebook variants when attributing an improvement to a specific encoder. [Official checkpoint code](https://github.com/artemotion-28/artemotion-28/blob/290e1979614985eb0338084616b00beabce637e7/baselines/st1/finetune_st1.py)

## Diagnosed limitations

1. Sparse text n-grams can miss contextual distinctions and paraphrases, and rare emotions carry the same weight as frequent ones in Macro-F1. The image-only branch never predicted `anger` on validation.
2. The first visual correction assigns the same evidence to an artwork for every caption. In the validation set, 1,705 of 1,892 repeated painting-language groups contained multiple emotion labels. Caption-conditioned fusion addresses a real limitation of the original architecture.
3. The original +0.46 percentage point Macro-F1 change has a 95% artwork bootstrap interval from approximately −0.62 to +1.66 points. Five local decoy comparisons favor real images, providing separate evidence of image use. These tests do not establish a conclusive overall gain or guarantee the official decoy audit.

## GPU experiment

1. Use `notebooks/03_GPU_Model_Upgrade.ipynb` with `PROFILE = "focus"` and `TEXT_BACKBONE = "afro"`. This is an engineering pilot for Swahili and Hausa. Compare accuracy and Macro-F1 for those exact validation rows. Each selection and checkpoint decision uses only the internal training split.
2. Repeat the same focus profile with `TEXT_BACKBONE = "xlmr"` to isolate the encoder choice. AfroXLMR is a plausible hypothesis because its adaptation includes both languages. The AfroEmo paper uses a related encoder for a different, multilabel task. Its scores are not transferable to ST1. [Alabi et al. (2022)](https://aclanthology.org/2022.coling-1.382/) · [Fatima et al. (2025)](https://aclanthology.org/2025.semeval-1.289/)
3. Run `PROFILE = "all"` with XLM-R as the initial full multilingual control. AfroXLMR modifies vocabulary support, so its focus-language improvement would not by itself justify using it for every benchmark language. For the full profile, compare the published `0.550 / 0.535` reference, our CPU scores, and a controlled neural text-to-image gain. Use both focus languages as secondary views.
4. Inspect learning curves, rare-class misses and the decoy audit before increasing model size. Compare stronger systems with same-scope and same-split references. Accept a neural system if it improves the applicable reference, retains actual image contribution, and fits the runtime budget. Keep the lightweight system as a fallback and document inconclusive runs.
5. Notebook training uses mixed precision, dynamic padding, gradient accumulation, early stopping, a contextual text encoder, frozen CLIP, and a learned multiplicative visual modulation. The model can increase or decrease its visual evidence for the same painting depending on the caption. These are methodological changes beyond training for more epochs.

The GPU notebook is self-contained. It downloads the pinned public data and models, trains on the Colab runtime disk and saves result files by default to one timestamped folder under `My Drive/ArtEmotion-ST1-GPU-Runs`. `SAVE_TEXT_WEIGHTS = True` preserves the best text weights in a separate archive after training completes. The two T4 runs and their training times are documented in the [research log](RESEARCH_LOG.md).

The local CPU smoke run passed notebook validation, real-split loading, two training steps with a tiny randomly initialized XLM-R fixture, residual-head training, the decoy evaluation logic and deterministic ZIP generation. That run used synthetic image vectors and did not validate CUDA execution, pretrained checkpoint downloads or quality.

## Audited Colab run

The completed T4 run is `focus-afro-20261208-183024`. Its source archive and checksum are locally recorded. We aligned all 735 annotations, reconstructed the artwork-grouped fit and tuning partitions, and recomputed all reported scores. We also reran the sparse CPU comparator on the same groups. The matched text models reached 0.5244 (TF-IDF) and 0.5550 (AfroXLMR). The paired 95% difference interval is −1.31 to +7.22 points. The matched multimodal values are 0.5182 and 0.5720, with a difference interval of −0.17 to +10.81 points. These matched comparisons are conditional on one training seed and compare complete systems.

The controlled GPU fusion-minus-text comparison is +1.69 Macro-F1 points, 95% artwork interval −1.52 to +5.32. Pooled accuracy falls by one correct caption. The chosen visual weight passed 0/5 inner and 1/5 local validation decoy maps, below the prespecified stability requirement. The organizer scores cover 28 languages, which is a separate evaluation scope. The original run archive did not include text weights or per-row decoy predictions. Its logged paired counts and prediction labels are auditable, but a painting-cluster interval for its exact decoy comparisons cannot be recovered.

The [contrastive follow-up notebook](../notebooks/04_GPU_Decoy_Aware_Followup.ipynb) uses fit-only wrong artwork pairs and logs counterfactual predictions and reusable text weights. It reproduced the original text predictions on all 735 rows and passed 3/5 inner checks and 0/5 validation checks. Its development comparison is exploratory because the earlier validation results motivated the design. [Follow-up audit](../results/colab/audit_followup/)

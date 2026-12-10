# ArtEmotion-28 ST1 research log

## 8 December 2026 · Protocol and setup

- Verified the AIMS Tutorials, Class Materials and Readings pages in the authenticated course browser. The public course repository supplies the lab notebooks. Local notes were indexed by PDF page for transfer learning, frozen feature extraction and annotation practices.
- Locked the organizer development snapshot to `290e1979614985eb0338084616b00beabce637e7`. Official train and validation are partitioned by artwork. Select hyperparameters within train using a painting-grouped split. No labels or pair identities are inferred from the development input file.
- Used CPU execution because CUDA was unavailable in the workspace. Downloaded the pinned CLIP vision ONNX checkpoint and started encoding each painting once. The compact cache can travel with the project and avoids repeating feature extraction in Colab.
- Predeclared Swahili and Hausa as qualitative focus languages, while retaining all languages in the validation metric and phase submissions.
- Defined two distinct outcomes. Overall Macro-F1 answers whether fusion improves classification. The paired real-vs-decoy check asks whether correct artwork matching improves correctness. A small positive score change can coexist with a failed audit.
- Chose five reproducible same-language artwork maps for a local robustness probe. These are independent diagnostics using the annotated validation set and are not organizer decoys. Captions from the same painting are dependent. The artwork-cluster bootstrap addresses that dependence for Macro-F1 estimates, and the organizer-style McNemar check is reported separately.

## Source notes

- ArtELingo-28 discusses multilingual artwork annotation and subjective responses. Its original task differs from this classification protocol. [Mohamed et al.](https://aclanthology.org/2024.emnlp-main.1165/)
- CLIP motivates frozen feature extraction. The experiment uses Xenova's pinned int8 vision conversion and the preprocessing settings from its model configuration. [CLIP paper](https://proceedings.mlr.press/v139/radford21a.html) · [ONNX model](https://huggingface.co/Xenova/clip-vit-base-patch32/tree/6b7c523703ae26e39be4b03774966f8571c7f523/onnx)
- Objective differences between modalities motivate a per-modality baseline and a held-out blend. The implementation does not train with Gradient Blending. [Wang et al.](https://arxiv.org/abs/1905.12681)
- Cell structure and dataset/parameter provenance follow published Jupyter notebook practices. [Rule et al.](https://doi.org/10.1371/journal.pcbi.1007007)

## 8 December 2026 · Dataset audit

- The official filtered snapshot has 152,447 training captions and 8,057 validation captions. The training labels range from 3,433 `anger` captions to 49,702 `contentment` captions. The imbalance supports Macro-F1 and balanced text-classifier weights.
- Among 1,892 validation painting–language groups with at least two captions, 1,705 include more than one emotion label (90.1%). This measures diversity across responses to a painting within a language. It does not measure annotator agreement on the same caption.
- Exact same-language caption recurrence after case folding and whitespace normalization affects 175 of 8,057 validation rows (2.17%). This includes zero Swahili rows and one Hausa row. The painting split still has no artwork overlap. Recurring wording can reflect short common expressions, so the count is a limitation rather than evidence of painting leakage.
- CPU extraction generated 1,658 normalized embeddings with the pinned model. The compressed cache occupies about 3 MB. The local CPU pilot on 10,000 rows took 11.57 s with the primal solver and 5.49 s with the dual solver, including text features. The main experiment preserves the preselected `dual="auto"` configuration. The pilot used shared compute and is not a controlled scaling benchmark.

## 8 December 2026 · Qualitative observations

- The Hausa *Nocturnal Splendor* example has gold `fear`; text-only and the first wrong-artwork condition predict `sadness`, while fusion with the correct painting predicts `fear`.
- The Swahili *Sausalito 1* example has gold `contentment`; the text-only run is correct, while fusion predicts `awe`. The notebook displays corrected and regressed cases alongside the confusion matrices.
- The visual-only ablation never predicts `anger` across the 8,057 validation rows. That failure limits any claim that frozen artwork vectors alone can recognize all emotions. The visual-only branch predicts the highest relative evidence over the global prior and was not independently tuned.

## 8 December 2026 · Development experiment

The selected text model was `char_word` and the image weight was `0.8`. The chosen weight met the internal selection gate. The official validation set contains 8,057 captions from 86 paintings. The character-only reference scored 0.5326 Macro-F1. The selected text representation scored 0.5319, a difference of -0.06 points. The visual-only branch scored 0.2026 and is visibly weaker than the caption-based models.

| Language | Validation captions | Text only | Image only | Late fusion | Change (pp) | 95% cluster interval (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Swahili | 372 | 0.5102 | 0.2106 | 0.5224 | +1.22 | [-2.58, +4.18] |
| Hausa | 363 | 0.4963 | 0.2361 | 0.5085 | +1.22 | [-4.01, +5.76] |
| Macro average | 8,057 | 0.5319 | 0.2026 | 0.5365 | +0.46 | [-0.62, +1.66] |

Late fusion changed Macro-F1 by **+0.46 percentage points** overall and improved 14 languages, with lower scores in 14. The cluster interval includes zero, so this run does not establish a directional Macro-F1 change. Swahili had 20 corrected and 10 regressed validation captions. Hausa had 15 corrected and 12 regressed validation captions. Figure 1 shows how the changes vary by language. The confusion matrices include raw counts so rare classes are visible.

![Figure 1. Per-language change in Macro-F1 after adding the artwork.](../results/development/fusion_gain_by_language.png){ width=90% }

The real artwork passed **5 of 5** local one-sided McNemar checks. Across the five pairings, the real-only correct count ranged from 424 to 449, and the wrong-only count ranged from 279 to 316. The p-values ranged from 1.04e-09 to 1.03e-05. In the first map, the accuracy gain was +1.84 points with a 95% artwork-cluster interval of [+1.07, +2.72]. These checks reflect local decoy generation. The official leaderboard uses its own hidden pairs.

As a reference, the organizers report 0.550 for text and 0.535 for XLM-R plus ViT multimodal fusion, with a gain in nine languages. Those figures describe their separate fine-tuned system. Our frozen visual branch and sparse text model emphasize CPU reproducibility. [Organizer baseline table](https://github.com/artemotion-28/artemotion-28#baselines)

- The ZIP contains 16,114 rows per CSV, all checked against the input IDs and permitted labels.
- The first run completed training, validation, and ZIP generation before a NumPy integer prevented JSON serialization of the run summary. The bug was corrected and the inner selection was repeated to reconstruct the missing metadata. The original official validation predictions were kept.
- No development or evaluation submission was sent to Codabench. The official test inputs are still pending.

- On the inner split, the image weight `0.8` scored 0.5323 Macro-F1. Doubling the weight to `1.6` increased the mean real-versus-wrong accuracy gap but reduced Macro-F1 to 0.5156. This is the observed trade-off between using the image and over-weighting it.
- Both English notebooks executed successfully in the local Jupyter CPU environment. Their Colab paths use the same cached features and `src` modules after the Drive mount.

## 8 December 2026 · Model audit and GPU follow-up

The original CPU experiment is a development reference and the model-selection work remains open. The newly checked organizer numbers are `0.550` for text-only and `0.535` for multimodal, with both best checkpoints at epoch 4. On our predictions, pooled accuracy is `0.6239` for text-only and `0.6322` for multimodal. An empirical train-language-majority reference scores `0.0677` Macro-F1; 40 seeded uniform draws average `0.1051`. These comparisons inform the interpretation of the earlier Macro-F1 values. `MODEL_AUDIT.md` records the limits, references and acceptance criteria. `notebooks/03_GPU_Model_Upgrade.ipynb` stages AfroXLMR/XLM-R fine-tuning and caption-conditioned fusion on a GPU. No ST1 result is reported for the GPU candidate before execution.

The CPU smoke run exercised the real data split, a two-step tiny XLM-R fit, the visual correction head with synthetic image features, the decoy checks and deterministic two-file export. None of its scores are benchmark results. CUDA and the pretrained model downloads still need the actual Colab run.

The GPU notebook now publishes run artifacts to a timestamped Drive folder from Colab while using the runtime disk for training. The local smoke test used a stand-in directory to verify progress updates, checkpoint-stage logs, deterministic development export and the final results archive. Intermediate optimizer checkpoints remain on the runtime. The optional text-weights ZIP is saved after the text stage completes.

## 8 December 2026 · Completed GPU focus pilot and oral preparation

- Retrieved and verified Colab run `focus-afro-20261208-183024`. The local archive SHA-256 is `75b9b13da8cef5f8340606b4cd6e8f6f58aa3cb35351796a9d30fa419b43c708`. Verified 735 captions from 80 held-out paintings, 11,157 fit captions and 2,760 grouped inner captions, with zero train/validation artwork-key or exact image-hash overlap. The retrieved run included validation outputs and the visual head, with no archived text weights.
- Reproduced the scores from the retrieved prediction labels. The focus GPU system achieved 0.5550 text-only and 0.5720 multimodal Macro-F1. Fusion corrected 20 and regressed 21 captions. Its +1.69 point Macro-F1 change has a 95% paired 10,000-draw artwork-cluster interval of −1.52 to +5.32. The training seed was 42. This interval describes validation-sample uncertainty and excludes training-seed variation.
- Trained a matched CPU reference on the identical fit/tune rows. It achieved 0.5244 text-only and 0.5182 fusion Macro-F1. The matched GPU vs CPU differences were +3.07 points text-only and +5.38 points multimodal, with intervals −1.31 to +7.22 and −0.17 to +10.81. The cohort improvement was stronger in Swahili than Hausa. The published 28-language scores stay separate.
- The chosen GPU fusion weight passed 0/5 inner and 1/5 validation decoy mappings. Its full-profile export was ineligible. The T4 text fit took 1,007.6 s and its best inner Macro-F1 was at epoch 8, which was the cap. Eval loss was lowest at epoch 4. These facts motivate controlled follow-up rather than a claim of convergence or robust visual grounding.
- Prepared the template-preserving seven-slide oral deck, speaker notes, report figures and paper update. The follow-up notebook uses an inner-only contrastive objective, logs per-row real/neutral/wrong predictions, saves checkpoint weights, and blocks candidate export when either local gate fails. Its CPU smoke test passed. The full follow-up CUDA experiment and final hidden evaluation remain pending.
- Ran a separate lightweight visual-neighbor experiment on the same focus split. An inner-only sweep of fifteen combinations selected 48 same-language CLIP neighbors and a 0.4 fusion weight. The candidate passed 5/5 inner maps but 0/5 validation maps and reached 0.5210 Macro-F1 versus 0.5244 for its matched text branch. The experiment informed the visual-grounding diagnosis and was not promoted. Its protocol is recorded in `src/visual_neighbors.py` and its data in `results/colab/visual_neighbors/`.

## 9 December 2026 · Follow-up execution and evaluation preparation

- Revalidated `results/development/st1_dev.zip` against the organizer's development input. Both `id,label` files cover all 16,114 IDs in input order and use only allowed labels. The archive SHA-256 is `3a1af079f39f54a729c3b4ca81915c3244c5f887a3f5210d80c41df7172cd352`. Confirmed the ST1 Development phase is open. Codabench requested account authentication before upload. The local 5/5 decoy result does not establish the hidden organizer outcome. [ST1 Codabench](https://www.codabench.org/competitions/18466/)
- Uploaded `04_GPU_Decoy_Aware_Followup.ipynb`, opened it in Colab and started the default two-language AfroXLMR run `decoy-aware-focus-afro-20261209-045251` on a Google Compute Engine GPU. Verified that the Drive copy of `run_status.json` and the learning curve update during training. The run is configured to publish checkpoint weights, real/neutral/wrong predictions and the results archive. The previous CPU system remains the full-coverage Development candidate while this focus experiment is assessed.
- Extended the independent audit to reconstruct each wrong-artwork map, check saved predictions against the paired counts and reproduce neutral-image Macro-F1. The audit computes painting-cluster intervals for comparisons with neutral and wrong artworks. Use the neutral comparison alongside the decoy gate to distinguish possible real-image gains from degradation under wrong images. Report both even if the follow-up improves on the previous focus pilot.
- Added preflight checks to the ST1 test export. Labeled training artwork names and image paths must be disjoint from the organizers' official cross-task artwork manifest, and the visual cache must match the frozen encoder revision. Tested the successful export and both rejection checks on a synthetic release. The actual ST1 test inputs remain scheduled for 17 January 2027. [Organizer data rules and calendar](https://github.com/artemotion-28/artemotion-28#important-dates)

## 9 December 2026 · Completed contrastive GPU follow-up

- The second Tesla T4 run completed. The Drive folder contains a 990 MB text checkpoint archive and the visual weights separately. The locally archived results ZIP has SHA-256 `99f6405f11e93d4bf105753198702915a39fe3b1ccce8f0fc76d5a4925686849`. Text training selected epoch 8 and took 1,155.5 s, including trainer overhead. Its predicted text labels matched the first pilot on all 735 rows.
- The corrected-image fusion head selected weight 0.75 with 3/5 inner local checks. On the 80 validation paintings it passed 0/5. Real-image Macro-F1 was 0.5676 and neutral-image Macro-F1 was 0.5685. Against text-only, the point gain was +1.25 points (95% paired artwork-cluster interval −1.70 to +4.58). Against neutral the change was −0.09 points (−1.68 to +1.46). Against the original fusion it was −0.44 points (−1.87 to +1.02). Fusion corrected 16 captions and regressed 21.
- Independently reconstructed the five decoy image maps, reproduced their paired counts and p-values, verified the archive against the pinned validation rows, and generated the comparisons in `results/colab/audit_followup/`. The neutral vector probes whether the caption-conditioned head can change text predictions without the identity of the painting. It is outside the normalized visual embedding distribution, so interpret it alongside the wrong-artwork controls.
- Retained the original GPU pilot as the highest observed focus result. The new objective improved the inner gate on a fixed seed, but the gains did not carry over to validation. Kept the 28-language CPU candidate for actual submission and added the negative follow-up to the paper and oral deck. The two-language scope, failed validation gate and repeated evaluation on the same validation data prevent using the follow-up as new benchmark evidence.

## 9 December 2026 · Notebook documentation review

- Clarified the dataset audit and CPU model-selection tables, the paired error analysis and painting-level intervals, and the GPU workflow from checkpoint selection and cached features to visual controls and export. Added English Markdown beside the relevant cells and preserved the executed code and saved outputs.

## 9 December 2026 · Repository preparation

- Organized notebooks under `notebooks/`, moved research documents under `docs/` and placed the report figures alongside their experiment audits. Kept aggregate tables, figures, reproducible code and the slides in the Git snapshot. Kept the original result archives, Drive links, weights and row-level evidence locally for audit. Notebook 02 opens with the aggregate files from a clean checkout. Notebook 01 regenerates the detailed outputs when requested.

## Presentation figure review

- Added a figure for the five multilingual decoy checks using the existing paired counts. Notebook 02 displays it alongside the saved McNemar results. Added a figure guide to the oral notes covering the dataset, development scores, original AfroXLMR experiment and contrastive follow-up.

## Oral presentation redesign

- Replaced the template rubric page with a cover and preserved the seven-slide sequence. The redesigned deck follows the experiments from the sparse baseline through AfroXLMR, the artwork controls and the multilingual submission candidate. It uses editable charts based on the audited results and embedded English speaker notes. Verified the rendered PDF and the development scope of the displayed scores.
- Replaced the manually assembled Results chart with the Matplotlib dot plot from the original AfroXLMR validation audit. The slide reports the two language gains and the paired interval alongside the figure and labels the organizers’ 28-language baseline separately.
- Replaced the Problem and Data example with Irma Stern’s 1929 still life and the original Kiswahili caption. Verified that the image path, caption and `contentment` label come from the same row of the pinned training snapshot. The slide displays the source caption prominently and the English gloss below it.
- Replaced the English gloss with an original English caption from a separate training annotation for the same painting. The slide pairs the prominent Kiswahili `contentment` caption with the English `sadness` caption to show variation in individual reactions.
- Inserted the completed official header and restored the required section labels and data/results tables from the oral template. Preserved the bilingual example, audited plot and seven-slide sequence. Verified the populated cover and the rendered submission PDF.
- Restored the illustrated cover with the required fields and kept a separate PowerPoint with the course’s official header. Both versions use the same six content slides. The Results slide now shows the matched Swahili–Hausa comparison and the published 28-language references, with the Starter Kit and neural baseline named explicitly.
- Cross-checked the task repository and Codabench rules. Validated both local development CSVs against all 16,114 official development IDs and verified consistent labels across 7,971 distinct captions. The full-language model passed all five local image checks. The official evaluation uses hidden pairs and requires a submitted system description paper. [ST1 repository](https://github.com/artemotion-28/artemotion-28#st1-cross-cultural-emotion-prediction) · [Codabench](https://www.codabench.org/competitions/18466/)

## Oral exam data protocol

- Reconstructed the two-language splits from the pinned data and archived seed. The dataset’s training partition supplied 11,157 fit captions from 1,216 paintings and 2,760 validation captions from 304 paintings. The separate dataset `val` partition supplied the course test set of 735 captions from 80 paintings. The three painting sets are mutually disjoint.
- Updated the oral slides and notes to use Train, Dev and Test for their roles in the course experiments. The matched Dev and Test scores come from the archived selection and evaluation metrics. The same held-out set was reused in the exploratory follow-up, which limits independent confirmation.
- Re-executed the GPU notebook’s data-loading and grouped-split code against the local dataset snapshot. Verified the split sizes against the downloaded Colab archive and checked that neither painting IDs nor image paths overlap. Recomputed all four Test scores from the archived labels and reproduced the two matched baselines, including their Dev scores and all Test predictions, with the saved CLIP feature cache. Checked the GPU Dev scores against the original epoch logs and selected fusion weight.
- Read the two multimodal lectures and linked them to the oral explanation. The vision lecture explains the path from image patches to a CLIP embedding. The VLM lecture clarifies why our score-level fusion sits after both encoders, and its Flamingo example provides a reference for starting with zero visual influence. Its controlled comparisons also give context for the artwork replacement check. [AIMS course page](https://sites.google.com/aims.ac.za/advanced-language/tutorials)
- Checked the Method diagram against the neural notebook. The revised diagram labels the separately encoded inputs, AfroXLMR's two outputs, the eight corrections and the Dev-selected multiplier on the correction branch. The oral script describes prediction and identifies the fusion head as the only component trained in the second stage.
- Replaced the English example on slide 2 with the original Hausa caption labelled `sadness`. Verified that it shares the same artwork image path as the original Kiswahili caption labelled `contentment`. Both examples now come from the project's focus languages.

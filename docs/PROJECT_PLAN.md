# ArtEmotion-28 ST1 project plan

**Research question.** Does a frozen artwork representation improve caption emotion recognition in Swahili and Hausa, and what do the same experiments show across all scored languages?

**Deliverables.** Four English notebooks, versioned experiment code, a development ZIP, a research log, a system-paper draft, an oral presentation, and the final evaluation ZIP when organizers release the test inputs.

| Stage | Work and acceptance criteria |
|---|---|
| Scope and rules | Predict one of eight emotion labels. Compare deterministic text-only and image-conditioned multimodal runs. Follow the organizer requirements for both CSV files, all phase IDs, Macro-F1 per language and the decoy check. Read the paper template. |
| Data audit | Pin the development revision. Preserve the official painting-disjoint train/validation sets. Check label coverage, language composition and absence of artwork overlap. Display representative artwork-and-caption records and document annotation subjectivity. |
| Baselines | Fit character TF-IDF and a character-plus-word candidate with the same LinearSVC protocol. Compare against a visual-only ablation. Cache one frozen CLIP vector per artwork. |
| Selection | Split official training by painting. Choose the text representation and an image fusion weight on the internal split. Compare sensitivity over five fixed same-language wrong-artwork maps. Freeze the configuration before measuring official validation. |
| Analysis | Report per-language and averaged Macro-F1, focus-language confusion matrices, correct-to-wrong and wrong-to-correct cases, paired decoy outcomes and painting-cluster bootstrap intervals. Distinguish protocol checks from scientific uncertainty. |
| Development package | Export and validate the two predictions files over all development IDs, including decoys. Preserve logs, model provenance and report figures. Review the ZIP before uploading to Codabench. |
| Evaluation phase | On the official test release, record the new data revision and encode the added artwork files. Refit the frozen configuration on the official train and validation annotations. Generate and review the two test CSVs, upload the ZIP, record the official score and audit. |
| Paper and presentation | Complete the system description with the final track results. Use examples to show when the artwork helps or hurts. State limits including annotation subjectivity, dependence among captions for a painting, and how observed language groups differ from cultures. |

## Research and technical choices

- **Task definition and source data.** ArtELingo-28 collects subjective reactions across languages. Its original caption generation experiments motivate scope and limitations. ST1 evaluates classification from provided captions, so the original benchmark scores are not directly comparable. [Mohamed et al. (2024)](https://aclanthology.org/2024.emnlp-main.1165/) · [ST1 task rules](https://github.com/artemotion-28/artemotion-28#st1-cross-cultural-emotion-prediction)
- **Model trade-off.** Character n-grams cover morphological and spelling variation, and word features can recover more lexical context. Frozen CLIP preserves a low compute budget. Separately trained visual evidence lets us tune its contribution and test whether the text branch dominates. Prior evidence from other multimodal tasks motivates the ablations, rather than implying a gain on ST1. [AIMS Labs 01, 08, 09 and 12](https://github.com/shmuhammadd/aims-nlp-course) · [Radford et al. (2021)](https://proceedings.mlr.press/v139/radford21a.html) · [Wang et al. (2020)](https://arxiv.org/abs/1905.12681)
- **GPU threshold.** Consider a multilingual encoder such as AfroXLMR, or a frozen alternative image encoder, only when an error analysis identifies a measurable weakness and a clean grouped holdout remains. Compare time, memory, score and visual audit against the frozen baseline. The CPU version is the reproducible starting point. [Alabi et al. (2022)](https://arxiv.org/abs/2204.06487)
- **Reproducibility.** Use small notebook cells with one purpose, recorded versions and reusable functions. Keep report figures and data tables available outside the notebook. [Rule et al. (2019)](https://doi.org/10.1371/journal.pcbi.1007007) · [SemEval system-paper guide](https://semeval.github.io/system-paper-template.html)

## Dates and external dependencies

The organizers currently list ST1 test release on **17 January 2027** and evaluation close on **31 January 2027 at 23:59 UTC** (1 February at 01:59 in Johannesburg). The system paper is tentatively due in February 2027. Official test scores and paper claims depend on that release and on the organizer's scoring. [Official timeline](https://github.com/artemotion-28/artemotion-28#important-dates)

The current evaluation rules exclude English, Arabic and Chinese from scored ST1 test languages. Report the actual official test language coverage separately from the 28-language development results. [Languages scored at test time](https://github.com/artemotion-28/artemotion-28#languages-scored-at-test-time)

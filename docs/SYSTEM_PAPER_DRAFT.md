# Frozen Artwork Features for Caption Emotion Classification at ArtEmotion-28 ST1

**System description draft · CPU reference and GPU focus pilot · AIMS South Africa**

## Abstract

We study the contribution of artwork imagery to multilingual classification of the emotion expressed in a painting caption. Our system combines a sparse multilingual text classifier with artwork evidence learned from frozen CLIP vision representations. We choose the text features and image weight within the official training data, keeping paintings disjoint between fitting and selection. We evaluate with per-language Macro-F1 and a separate wrong-artwork diagnostic. Across 28 development languages, Macro-F1 was 0.5319 for text-only and 0.5365 for late fusion, which passed 5/5 local paired checks. A GPU pilot in Swahili and Hausa reached 0.5550 text-only and 0.5720 multimodal. Its paired artwork interval for the image gain included zero and one of five local checks passed. A contrastive follow-up passed three inner checks and zero on validation, with nearly identical scores for real artwork and the neutral image control.

## 1. Task and data

ArtEmotion-28 ST1 provides a caption and the associated artwork, and asks for one of eight emotion labels. We prepare a deterministic text-only run and an image-conditioned multimodal run. ArtELingo-28 captures subjective reactions to WikiArt paintings in 28 languages. Its original caption-generation protocol differs from the present classification task. Our interpretation concerns the observed captions and annotators, and does not infer how a language community as a whole feels about an artwork. [Mohamed et al., 2024](https://aclanthology.org/2024.emnlp-main.1165/) · [ST1 rules](https://github.com/artemotion-28/artemotion-28#st1-cross-cultural-emotion-prediction)

We use the organizer's development release at commit `290e1979614985eb0338084616b00beabce637e7`. We retain the eight official emotion strings and use the supplied painting-disjoint train and validation splits. The development input is reserved for prediction. We use Swahili and Hausa for qualitative comparison and keep all available languages in the official-style development score and export. The image files are third-party artworks distributed by the organizers for research; we cite the dataset instead of republishing the image collection. [Dataset and license](https://github.com/artemotion-28/artemotion-28#license)

## 2. System

The first branch uses character 2–4-gram TF-IDF and balanced LinearSVC. A second text configuration adds word unigram and bigram features. The visual branch uses frozen, normalized CLIP ViT-B/32 image vectors from a pinned int8 ONNX checkpoint. For each training artwork we count the annotated emotions, smooth its distribution towards the global prior, and subtract the global log prior. A ridge model predicts this class evidence from the CLIP embedding. Late fusion adds the resulting image score to the text decision score with a scalar weight. The independent branches permit image-only and text-only ablations and keep the feature storage small. [Radford et al., 2021](https://proceedings.mlr.press/v139/radford21a.html) · [Wang et al., 2020](https://arxiv.org/abs/1905.12681)

For artwork $a$ and emotion $e$, let $n_{a,e}$ be the number of training annotations and let $p_e$ be the global training proportion with one pseudo-count per emotion. The ridge regression target and the final prediction are

$$
r_{a,e}=\log\frac{n_{a,e}+24p_e}{\sum_j n_{a,j}+24}-\log p_e, \qquad
\hat e=\arg\max_e [s_e(c)+\lambda\hat r_{a,e}].
$$

Here $s_e(c)$ is the LinearSVC decision score for the caption. The visual evidence is zero for an artwork whose smoothed emotion distribution matches the training prior.

## 3. Development protocol

A 20% artwork-grouped holdout within `train` selects the text feature specification. We compare six fixed positive image weights and prefer those passing at least three of five inner wrong-artwork checks before maximizing inner Macro-F1. If no candidate meets that criterion, we select by inner Macro-F1 and record the failure. The selected configuration is then refitted on official `train` and evaluated on `val`.

The primary metric calculates Macro-F1 over the gold classes present per language and then gives languages equal weight. We estimate uncertainty in the multimodal minus text score via 500 artwork-cluster bootstrap replicates with both predictions kept paired. For the decoy audit we cycle distinct artworks within each language with five fixed seeds and count predictions correct with exactly one of the two artworks. The one-sided exact McNemar p-value is a local proxy for the organizer's comparison. All five outcomes are reported as sensitivity analyses. Correlated captions within a painting limit the interpretation of row-level significance.

## 4. Development results and error analysis

The selected text model was `char_word` and the image weight was `0.8`. The chosen weight met the internal selection gate. A weight of 1.6 produced a larger real-versus-wrong accuracy gap but reduced inner Macro-F1 from 0.5323 to 0.5156, motivating the lighter blend. The official validation set contains 8,057 captions from 86 paintings. The character-only reference scored 0.5326 Macro-F1. The selected text representation scored 0.5319, a difference of -0.06 points. The visual-only branch scored 0.2026 and is visibly weaker than the caption-based models.

| Language | Validation captions | Text only | Image only | Late fusion | Change (pp) | 95% cluster interval (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Swahili | 372 | 0.5102 | 0.2106 | 0.5224 | +1.22 | [-2.58, +4.18] |
| Hausa | 363 | 0.4963 | 0.2361 | 0.5085 | +1.22 | [-4.01, +5.76] |
| Macro average | 8,057 | 0.5319 | 0.2026 | 0.5365 | +0.46 | [-0.62, +1.66] |

Late fusion changed Macro-F1 by **+0.46 percentage points** overall and improved 14 languages, with lower scores in 14. The cluster interval includes zero, so this run does not establish a directional Macro-F1 change. Swahili had 20 corrected and 10 regressed validation captions. Hausa had 15 corrected and 12 regressed validation captions. Figure 1 shows how the changes vary by language. The confusion matrices include raw counts so rare classes are visible.

![Figure 1. Per-language change in Macro-F1 after adding the artwork.](../results/development/fusion_gain_by_language.png){ width=90% }

The real artwork passed **5 of 5** local one-sided McNemar checks. Across the five pairings, the real-only correct count ranged from 424 to 449, and the wrong-only count ranged from 279 to 316. The p-values ranged from 1.04e-09 to 1.03e-05. In the first map, the accuracy gain was +1.84 points with a 95% artwork-cluster interval of [+1.07, +2.72]. These checks reflect local decoy generation. The official leaderboard uses its own hidden pairs.

The organizers provide two references on the multilingual development set. The Starter Kit reports 0.531 for character TF-IDF + LinearSVC and 0.529 after concatenating frozen CLIP features. The Starter Kit example uses scikit-learn’s default label set for Macro-F1. The official scorer uses the labels present in gold for each language. The organizers’ fine-tuned neural reference reports 0.550 for XLM-R text and 0.535 for XLM-R + ViT, with a gain in nine languages. We cite their published numbers. Our late-fusion model instead learns separate CLIP + Ridge image scores and adds them to the text scores. [Starter Kit notebook](https://github.com/artemotion-28/artemotion-28/blob/main/starter_kit/starter_kit.ipynb) · [Organizer baseline table](https://github.com/artemotion-28/artemotion-28#baselines) · [Codabench evaluation](https://www.codabench.org/competitions/18466/)


### Two illustrative errors

In a Hausa caption for Hans Hofmann’s *Nocturnal Splendor*, the reference label is `fear`. The text-only run predicts `sadness`. With the correct artwork, late fusion predicts `fear`, while the first wrong artwork returns the output to `sadness`. In a Swahili caption for Richard Diebenkorn’s *Sausalito 1*, the reference is `contentment`. Text-only is correct and late fusion changes the output to `awe`. The model can change an answer in either direction even when both cases use the same fusion weight. The examples illustrate possible outcomes. The confusion matrices give their broader context. Late fusion correctly identifies 2 of 10 Swahili `anger` captions and 1 of 9 Hausa `anger` captions. The visual-only ablation never predicts `anger` on the full validation set.

## 5. Neural follow-up on Swahili and Hausa

### Controlled comparison

A Tesla T4 Colab run fine-tuned `Davlan/afro-xlmr-base` on 11,157 focus-language captions from 1,216 paintings. A disjoint set of 2,760 captions from 304 paintings inside official training selected the checkpoint and fusion weight. The contextual text encoder was frozen before training a 128-dimensional caption-conditioned head over frozen CLIP image features. Its predicted correction was added to the logits from the same text checkpoint. The best inner text Macro-F1, 0.5342, occurred at epoch 8, the training cap. Minimum inner text loss occurred at epoch 4. The visual head reached its best inner Macro-F1 at epoch 5. The text training log records 1,007.6 seconds on the T4. [Alabi et al., 2022](https://aclanthology.org/2022.coling-1.382/) · [Radford et al., 2021](https://proceedings.mlr.press/v139/radford21a.html)

We trained a new sparse comparator on the same 11,157 fit and 2,760 tuning rows. All four systems below predict the same 735 labeled captions from 80 paintings. The matched comparison controls the data partition. It compares complete systems with different encoders and fusion heads. We kept official validation out of checkpoint and weight selection and independently matched the archived predictions to the pinned labels. An exact hash check found no byte-identical images across official train and validation.

| System | Hausa (363) | Swahili (372) | Two-language Macro-F1 | Pooled accuracy |
|---|---:|---:|---:|---:|
| Matched CPU TF-IDF text | 0.4921 | 0.5566 | 0.5244 | 0.5701 |
| Matched CPU text + visual ridge | 0.4969 | 0.5395 | 0.5182 | 0.5714 |
| AfroXLMR text | 0.5041 | 0.6060 | 0.5550 | 0.6340 |
| AfroXLMR + caption-conditioned CLIP | 0.5055 | 0.6384 | 0.5720 | 0.6327 |

The GPU multimodal row has the highest observed two-language Macro-F1. Against the same neural text branch, the change is +1.69 points (95% paired artwork-cluster interval −1.52 to +5.32, 10,000 resamples). The text-only GPU point estimate is +3.07 points over matched CPU text (−1.31 to +7.22), and GPU multimodal is +5.38 over matched CPU multimodal (−0.17 to +10.81). Most of the observed image gain is in Swahili (+3.24 points) compared with Hausa (+0.15). Their intervals both include zero. These intervals quantify validation-sample uncertainty conditional on the fitted systems. One training seed was measured.

![Figure 2. Matched focus-language results on the same validation captions.](../results/colab/audit/figures/focus_macro_f1.png){ width=90% }

### Visual grounding and errors

Fusion changed 65 predictions. It corrected 20 and regressed 21, with one fewer correct caption overall. The different weighting of examples under Macro-F1 and accuracy explains how the two metrics can move in opposite directions.

None of the tested GPU weights cleared the inner criterion of three of five local decoy checks. The exploratory weight 1.0 scored best by inner Macro-F1 and passed zero of five inner maps. On official validation it passed one of five local maps. The first map gave 36 real-only and 18 wrong-only correct captions (one-sided exact p = 0.0099). The remaining p-values were 0.2307, 0.3830, 0.7050 and 0.3714. All maps reuse the same captions, so the results measure stability across pairings. The matched CPU fusion passed five inner but zero validation maps. The organizer's hidden control is a separate test.

An exploratory CPU alternative estimated the emotion distribution from similar fit artworks of the same language, using normalized CLIP similarity and smoothing towards the language prior. Of fifteen inner configurations, the selected candidate used 48 neighbors and a fusion weight of 0.4. It passed all five inner maps, then achieved 0.5210 Macro-F1 and passed zero validation maps. It scored below its matched text branch (0.5244). This additional result provides a counterexample to assuming that stronger inner image use will carry over to held-out paintings.

![Figure 3. Paired Macro-F1 uncertainty and sensitivity across local decoy maps.](../results/colab/audit/figures/fusion_effect_and_decoys.png){ width=92% }

Two captions for Paul Reed’s *16J* illustrate the limited role of the artwork. For a Swahili caption describing an attractive red pattern, fusion changed `contentment` to the annotated `awe`. For another caption about red drops resembling blood, fusion changed the correct text prediction `fear` to `disgust`. The same painting can support multiple reported reactions. These examples show two model behaviors and do not estimate their frequency.

### Contrastive follow-up and neutral control

The follow-up adds a fit-only margin term. For each caption, the model sees its correct painting and a same-language mismatched painting. It minimizes cross-entropy on correct-image predictions plus 0.25 times the hinge penalty $\max(0, 0.20-\log p_{\mathrm{real}}(y)+\log p_{\mathrm{wrong}}(y))$ on the gold label $y$. The intervention targets a separation of 0.20 nats between the two gold-label log probabilities. Checkpoint and weight selection still use only the grouped inner split.

The notebook preserves predictions for the correct artwork, a zero visual vector and five wrong-artwork maps. The zero vector removes artwork identity while keeping the caption-conditioned fusion head active. It is a diagnostic input outside the normalized image embedding distribution. The image comparison therefore uses both the neutral condition and the original text branch alongside wrong artworks. A margin objective could increase the real–wrong gap by degrading the wrong-image predictions. The earlier validation results motivated this intervention, so improvements on the same held-out paintings are exploratory.

The follow-up ran on a Tesla T4 with the same text setup and training seed. Its 735 text predictions were identical to the original pilot. The inner split selected weight 0.75 with three local checks passed. On the same official validation captions, multimodal Macro-F1 was 0.5676 and the neutral condition scored 0.5685. The gain over the text-only branch was +1.25 points (95% paired artwork-cluster interval −1.70 to +4.58), and the change from neutral to real was −0.09 points (−1.68 to +1.46). The difference from the original fusion was −0.44 points (−1.87 to +1.02). Fusion corrected 16 predictions and regressed 21, and its pooled accuracy was 0.6272. It passed zero of five validation decoy checks. This result gives no evidence that the contrastive objective made real artwork more useful on the held-out paintings. The follow-up failed the local promotion criterion.

![Figure 4. Follow-up comparisons on the 735 focus captions with 95% paired artwork-cluster intervals.](../results/colab/audit_followup/figures/followup_counterfactuals.png){ width=94% }

## 6. Limitations and evaluation status

Neither images nor captions exhaust the factors behind subjective emotion labels. CLIP was pretrained on broad image-text data and may represent artwork style or subject matter unevenly. Pooling visual targets across languages is sample-efficient but can suppress language-dependent differences. Several captions refer to the same artwork, making paired rows dependent. The internal decoys differ from the hidden organizer pairings, so a local significant result does not certify leaderboard eligibility. The test inputs and official outcome are pending.

The local development ZIP contains both prediction files, each with the required `id,label` header and all 16,114 published input IDs. The text run assigns the same label to each repeated caption in the export. The official scorer requires at least 99% text consistency and a one-sided McNemar p-value below 0.05 on hidden image pairs for multimodal eligibility. Official ranking also requires a submitted system description paper. [Codabench evaluation and terms](https://www.codabench.org/competitions/18466/)

## Reproducibility

The project includes notebooks, an English research log, source code, pinned data and encoder identifiers, a frozen image cache, metric tables and prediction archives. The reference uses CPU inference and training. Both focus GPU runs used a Tesla T4. The follow-up's saved text weights support later inference with the pinned split and configuration. The full-coverage CPU system remains the development submission candidate because the GPU experiments used only the two focus languages and failed the local validation gate. The final run will record the new organizer data revision. [SemEval system-paper guidelines](https://semeval.github.io/system-paper-template.html)

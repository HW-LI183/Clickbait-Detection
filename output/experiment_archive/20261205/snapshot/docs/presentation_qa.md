# Poster Presentation Q&A

## Rehearsal Guide

The assessment assigns 10 points each to **Project Understanding**, **Answers and Evidence**, and **Interpretation**. Strong answers explain choices in relation to the data, use concrete project evidence, and connect findings to specific limitations and implications.

The session allows a three-minute pitch and two minutes of Q&A. Practice the spoken answer first, aiming for about 20-35 seconds. Use the evidence and follow-up notes only when needed. Answer the question immediately, support it with one relevant result or example, and explain what that evidence means.

The Q&A is assessed as a shared team score. Every member should know the core comparisons and their limits, even when another member presents that section.

### Priority Questions from the Rubric

| Rubric prompt | Prepare first | What the answer should demonstrate |
| --- | --- | --- |
| Q1A: Why this model or representation over simpler baselines? Which preprocessing step mattered most? | Question 1 | Data properties, baseline comparison, and a concrete preprocessing choice. |
| Q1B: Describe a specific data challenge and how you addressed it. | Question 13 | An actual problem, the fix, and its remaining limitation. |
| Q2A: Defend one poster figure against noise or an unfair comparison. | Question 8 | Point to the main results panel; give the contrast, interval, and controls. |
| Q2B: Which baseline or ablation result surprised you? | Question 7 | Give the negative headline result and distinguish observation from explanation. |
| Q3A: What is the actionable takeaway, and where does the method break down? | Question 14 | A practical use, a concrete failure mode, and its consequence. |
| Classification follow-up: How did you split the data, and why this metric? | Questions 4 and 5 | Group-preserving splits and minority-class performance. |

### Numbers to Keep Straight

| Evidence | Value | Comparison or scope |
| --- | --- | --- |
| Retained data and split | 19,294 posts; 13,506 / 2,894 / 2,894 | Training / validation / test. |
| Clickbait prevalence | About 24.1% | Retained corpus. |
| Majority-class Macro-F1 | 0.431 | Held-out test; predicts no clickbait. |
| LR Macro-F1, A / B / C | 0.741 / 0.727 / 0.768 | Same 2,894 test posts. |
| SVM Macro-F1, A / B / C | 0.746 / 0.739 / 0.773 | Same 2,894 test posts. |
| LR C minus A | +2.67 points; 95% CI [1.01, 4.48] | Headline and body added to teaser alone. |
| LR C minus B | +4.06 points; 95% CI [2.40, 5.86] | Body added to teaser plus headline; highlighted on the poster. |
| LR false positives, B to C | 268 to 168 | 100 fewer false alarms, relative to B, not A. |
| LR corrected / introduced errors, A to C | 158 / 103 | Net reduction of 55 errors, relative to A. |

Here, A means teaser only, B means teaser plus headline, and C means teaser plus headline plus the first 1,000 body words at most. An F1 point means 0.01 on the 0-1 scale; gains are absolute differences, not relative percentage changes.

## 1. Why did you choose TF-IDF with logistic regression and linear SVM over simpler baselines or stronger models? Which preprocessing step mattered most?

**Spoken answer:** We wanted a controlled test of additional text, not a search for the strongest model. The majority-class baseline scored 0.431 Macro-F1, while teaser-only logistic regression scored 0.741. TF-IDF suits these sparse text inputs and lets us control fields separately. The key leakage-control step was keeping detected duplicates together. We did not measure its performance impact in a separate ablation.

**Evidence:** The [primary evaluation](../output/primary_evaluation.json) records the majority baseline and six text models. The [preprocessing protocol](protocols/protocol.md) documents grouping.

**If asked about BERT or LLMs:** We subsequently ran a fixed DistilBERT benchmark with three seeds per input and length-matched word-TF-IDF controls. Mean Macro-F1 was 0.796, 0.799, and 0.804 for A/B/C, above the matched controls. However, C's gains over A and B had intervals crossing zero, and its AP did not exceed A's. This secondary, two-epoch, 512-subword experiment does not establish a reliable article benefit for Transformers. It is not an LLM comparison; logistic regression remains the predefined primary model. See the [Transformer results](results/transformer_benchmark_results.md).

## 2. Why did you encode the teaser, headline, and body separately instead of combining them into one text?

**Spoken answer:** Separate encoding lets us preserve where a word came from and control each field's contribution. We L2-normalized each field and applied the same frozen relative weights across conditions, so a long body did not dominate simply through raw text length. The trade-off is that this representation does not explicitly model semantic relationships between fields. We did not test it against a single concatenated-text encoder.

**Evidence:** The [TF-IDF protocol](protocols/tfidf_preexperiment_protocol.md) specifies separate vocabularies, per-field normalization, and normalization of the included block weights.

## 3. What were the 24 TF-IDF configurations, and how did you choose one?

**Spoken answer:** We compared three vocabulary sizes, two word n-gram ranges, and four field-weight settings: 24 configurations. We used four-fold, group-aware cross-validation within training data only, averaging Macro-F1 across all six input-model combinations. A predefined rule preferred simpler settings within 0.005 of the highest score. We froze 5,000, 5,000, and 15,000 vocabulary caps, unigrams plus bigrams, and equal relative field weights.

**Evidence:** The [pre-experiment results](results/tfidf_preexperiment_results.md) report a selected mean score of 0.694241 versus 0.696655 for the highest-scoring candidate. The 0.002415 difference was inside the predefined tolerance.

**If asked whether this was the best configuration:** It was the selection under our stated rule and candidate grid, not a global optimum. These were pilot training-fold scores, not the poster's final test scores. The later classifier and threshold search had the same budget for all six combinations.

## 4. How did you split the data and prevent leakage?

**Spoken answer:** We used 13,506 training posts, 2,894 validation posts, and 2,894 test posts, approximately a 70/15/15 split. Records connected by identical teasers, headlines, bodies, or detected near-duplicate bodies stayed in the same split. Vocabulary and IDF were fitted on training data only; classifier parameters and thresholds were selected on validation data. The frozen settings were then evaluated on the test set.

**Evidence:** The [preprocessing protocol](protocols/protocol.md) records seed 20261121, grouping rules, and the label-balanced group allocation procedure.

**If asked how near duplicates were detected:** Candidate bodies were compared using sets of five-word shingles. A match required Jaccard similarity of at least 0.90 and a shorter-to-longer word-count ratio of at least 0.80. This controls detected repetition, not every related story or publisher effect. This was not an outlet-held-out or chronological split.

## 5. Why did you use Macro-F1 instead of accuracy?

**Spoken answer:** Only about 24% of the posts are clickbait. Predicting everything as non-clickbait would achieve roughly 76% accuracy while finding no clickbait. Macro-F1 averages the two class-specific F1 scores, so the minority class matters equally. Our majority baseline scored only 0.431 Macro-F1. We also report clickbait precision and recall because a single aggregate score does not explain the kinds of errors.

**Evidence:** For condition C, LR clickbait precision was 0.707 and recall was 0.580; SVM precision was 0.685 and recall was 0.617. See the [primary evaluation](../output/primary_evaluation.json).

**If asked what 0.773 means:** It is SVM's Macro-F1, not 77.3% accuracy and not the F1 of the clickbait class alone.

## 6. Why did you use the first 1,000 body words? Was this length chosen using test results?

**Spoken answer:** The 1,000-word cap was specified before the main evaluation to balance article coverage and processing cost. It was a consistent input rule, not a test-selected optimum. We kept the full normalized article text for later sensitivity analyses. A limitation is that relevant information after the first 1,000 words is unavailable to the main model.

**Evidence:** The [preprocessing protocol](protocols/protocol.md) fixes the main cap. The [validation sensitivity results](results/validation_sensitivities.md) report LR scores of 0.7403, 0.7548, 0.7690, and 0.7689 at 200, 500, 1,000, and 1,500 words. These are validation scores, not additional held-out test results.

**If asked whether 1,000 words is universally sufficient:** No. The main result applies to this cap and pipeline. Do not describe a supplementary length comparison as proof of an optimal cutoff for all articles.

## 7. Which baseline or ablation result surprised you most? Why did headlines make performance worse?

**Spoken answer:** The surprising result was that adding the headline reduced performance in both models. Logistic-regression Macro-F1 fell from 0.741 to 0.727, and SVM fell from 0.746 to 0.739. For logistic regression, the headline corrected 110 errors but introduced 163. This shows that more text does not automatically help. Redundancy or distracting vocabulary are possible explanations, but we have not isolated the cause.

**Evidence:** Point to the teaser-only scores below the poster's main chart and compare them with its teaser-plus-headline markers. The transition counts are in the [error analysis](../output/report_assets/primary_error_analysis.md).

**If asked what you would test next:** Compare alternative title weights or encoders in a separately defined experiment, using training or validation data for selection. Do not retune the published result against the test set.

**If asked whether the headline decline is universal:** No. It repeated in both frozen linear models on the additional official holdout, but DistilBERT B had slightly higher mean Macro-F1 than A. The negative result is specific to the classical pipeline, not every encoder.

## 8. Point to one poster figure. How do you know the gain is not noise or an unfair comparison?

**Spoken answer:** In the main results panel, adding the body raised logistic-regression Macro-F1 from 0.727 to 0.768: a 4.06-point gain. Its 95% paired group-bootstrap interval was 2.40 to 5.86 points, above zero. Both conditions used the same test posts, split, headline and teaser encoders, and tuning budget. SVM also improved, by 3.33 points. This supports a gain on this held-out split.

**Evidence:** Point to the poster's LR row and interval beneath the chart. The [primary evaluation](../output/primary_evaluation.json) records the intervals; the [evaluation script](../scripts/evaluate_primary.py) implements 2,000 bootstrap resamples of whole duplicate groups. LR C minus A was also positive: +2.67 points, with a 95% interval of 1.01 to 4.48 points.

**If asked why resample groups:** Posts within a duplicate group are related. Resampling whole groups preserves that dependence and compares predictions on the same sampled records. These intervals describe test-sample uncertainty for the fitted models; they do not measure variation across retraining runs or new domains. We have not established that SVM's small advantage over LR is statistically reliable.

## 9. Does the improvement mean the model understands the teaser's suspense or whether the article fulfills its promise?

**Spoken answer:** Our evidence supports better label prediction, not semantic understanding. The linear models weight words and phrases from separate fields; they do not explicitly check whether an article fulfills a teaser's promise. For LR, adding the headline and body corrected 158 teaser-only errors but introduced 103 new ones. Context helps overall, yet it can also add misleading lexical cues.

**Evidence:** The [error analysis](../output/report_assets/primary_error_analysis.md) contains aggregate transitions and selected examples. Some new false positives involved charged political language; this is a case-based interpretation, not a measured causal mechanism.

## 10. If swapping bodies reduces performance, does that prove the correct article is important?

**Spoken answer:** It shows sensitivity to body assignment, but not necessarily semantic matching. In 1,552 matched validation posts, LR Macro-F1 fell from 0.786 to 0.682 after swapping. However, swaps also change label-related vocabulary and source cues. In the stricter reviewed same-host, same-topic subset, there were only 14 posts and no aggregate score change. That subset is too small to establish a correct-body advantage.

**Evidence:** Point to the poster's matched wrong-body table. The [experiment report](results/matched_body_validation.md) gives the larger-sample LR gap of 10.38 points, with a 95% interval of 7.73 to 13.24 points. The 76-post same-host gap had an interval crossing zero.

**If asked what was held fixed:** Each pair exchanged bodies in both directions, keeping recipient teasers, headlines, labels, classifiers, and thresholds fixed. This was exploratory validation analysis, not a new test-set result. Topic review was AI-assisted without independent adjudication. The approved continuation leaves these results unchanged and excludes new body-mechanism or swap experiments.

## 11. Did you use handcrafted features such as question marks, second-person pronouns, or text similarity?

**Spoken answer:** They were not included in the six primary models. In a separate training-only nested group comparison, seven simple writing cues improved Macro-F1 by 2.60 points for logistic regression and 1.87 for SVM. Both models improved in all four outer folds, and average precision also improved. This supports these cues as useful additions in our pipeline, but it is exploratory evidence, not a new test result.

**Evidence:** The [continuation results](results/continuation_results.md) and [complete feature table](../output/exploratory_features/summary.md) report the training-only comparisons. The [continuation protocol](protocols/continuation_protocol.md) defines the nested folds and equal tuning budgets. The [engineered-feature protocol](protocols/engineered_features_protocol.md) defines all 15 numeric features; captions, keywords, and descriptions remain outside the primary models.

**If asked about the earlier relationship-feature result:** In the [validation analysis](results/validation_sensitivities.md), SVM Macro-F1 rose from 0.7723 to 0.7837 but AP fell. The newer training-fold relation experiment improved both mean metrics. It uses different held posts, fitting sizes, and internal tuning, so it does not establish why that AP pattern changed. The word representation was previously selected on all training rows; the new folds assess additions conditional on that choice.

**If asked why a separate shared encoder is needed:** The main field-specific vectors have different vocabularies and coordinate systems. Cross-field cosine similarity needs both texts in the same feature space. Any later numeric scaling must also be fitted on training data only.

**If asked whether the writing cues also helped on validation:** In a follow-up with all settings selected inside training folds, LR Macro-F1 rose from 0.7690 to 0.7808 and SVM from 0.7723 to 0.7848. AP also rose for both models. Recall improved but precision fell, so more clickbait was found at the cost of more false alarms. The validation split was already used, making this exploratory evidence. All 15 numeric features did not improve further on the seven-cue version. See the [follow-up results](results/review_followup_results.md).

## 12. What are the main limitations, and what would you do next?

**Spoken answer:** The main limitations are historical English-news data, one group-based split, subjective labels, and noisy article extraction. Two independent reviewers initially agreed on the clickbait label in 72.5% of 80 selected diagnostic cases. After human adjudication, extraction noise was flagged in 53 cases and four labels remained uncertain. These counts describe selected cases, not the whole corpus. Next, we need newer independent data to assess transfer.

**Evidence:** In the [frozen test error analysis](../output/report_assets/primary_error_analysis.md), LR condition C scored 0.8863 in the low-disagreement group versus 0.7088 in the high-disagreement group, using quartiles of rating standard deviation. Separately, the [validation analysis](results/validation_sensitivities.md) used a three-versus-two rating-half split versus four/five agreement, with LR scores 0.6275 and 0.8407. These are different group definitions and different splits; the validation groups also differ in clickbait prevalence.

**If asked whether this detects misinformation:** No. The target is the published clickbait label. It is not factual accuracy, journalistic quality, or a measurement of human susceptibility to headlines.

**If asked whether the human review proves labels are wrong:** Final human labels differed from the corpus for 30 of 76 determinate cases, while four cases remained uncertain. Those 30 are annotation-review candidates, not proven errors: reviewers assessed the visible teaser, headline, and capped body, and the sample was balanced across selected error strata. No original test label or metric changed. Before adjudication, the corresponding count was 21 differences among 58 jointly determinate judgments; the denominators differ. See the [final adjudication results](results/adjudication_results.md).

**If asked whether we tested another dataset:** We evaluated the six unchanged classical models on 17,450 additional official Webis posts after excluding detected overlap with all original study records. C again outperformed A and B, with all four gain intervals above zero. However, both archives cover December 2016 to April 2017. This tests another partition of the same historical benchmark, not modern-data or unseen-publisher transfer. See the [official holdout results](results/official_holdout_results.md).

## 13. Describe one specific data problem you encountered and how you fixed it.

**Spoken answer:** A nonempty body was not always a usable article. An initial preprocessing run found 190 retained records with fewer than 20 words, including placeholders such as "Still Watching? Rotate Device". Before modeling, we added a minimum-body-length rule and regenerated the split. All three inputs then used the same retained posts. This removes obvious placeholders, although longer bodies can still contain extraction noise.

**Evidence:** The revision history in the [preprocessing protocol](protocols/protocol.md) records the diagnostic finding and the rule change before training. The earlier diagnostic split was not used for modeling.

**If asked about missing text:** We audit absent, null, empty, and whitespace-only values. Empty required teaser, title, or body text excludes the record from all three conditions. Missing optional metadata becomes empty text and does not change the frozen sample. The complete-text requirement improves comparability but narrows the population represented by our conclusions.

## 14. Beyond the metrics, what is the most actionable takeaway, and where does the method break down?

**Spoken answer:** For this classical pipeline, the practical takeaway is to consider the linked article before flagging a teaser. On the same test posts, adding the body reduced LR false alarms from 268 to 168 compared with teaser plus headline. But charged wording can still trigger false alarms, and factual-looking teasers can be missed. LR with article text still missed 293 of 698 clickbait posts, so I would use it for human-assisted screening, not automatic removal.

**Evidence:** Point to the poster's error-analysis section for the false-alarm comparison. The [frozen error analysis](../output/report_assets/primary_error_analysis.md) records the remaining misses and concrete failure cases.

**If asked for a specific failure:** One non-clickbait fitness-advice article was falsely flagged despite containing legitimate advice; its "How to ... and why" wording resembled clickbait patterns. This illustrates a surface-language failure, not evidence that all advice articles are problematic. Before deployment, we would also need live-page extraction and end-to-end cost testing; the offline classification experiment did not evaluate a complete screening service.

## Supporting Project Documents

- [Assessment rubric](<../Project_Assessment_Rubrics(1).pdf>): Q&A criteria, preset questions, and session timing.
- [Research plan](../plan.md): Research question, primary comparisons, and scope.
- [Preprocessing protocol](protocols/protocol.md): Cleaning, duplicate grouping, split, and reproducibility rules.
- [TF-IDF pre-experiment protocol](protocols/tfidf_preexperiment_protocol.md): Candidate grid and selection rule.
- [TF-IDF pre-experiment results](results/tfidf_preexperiment_results.md): Selected configuration and training-only results.
- [Primary evaluation](../output/primary_evaluation.json): Test metrics and confidence intervals.
- [Primary error analysis](../output/report_assets/primary_error_analysis.md): Prediction changes, examples, and annotator disagreement.
- [Validation sensitivity analyses](results/validation_sensitivities.md): Completed length, relationship-feature, and rating-agreement analyses.
- [Continuation protocol](protocols/continuation_protocol.md): Approved scope and training-only feature comparisons.
- [Continuation results](results/continuation_results.md): Completed feature comparisons, reproduction checks, and pending work.
- [Review and feature-validation results](results/review_followup_results.md): Completed human agreement statistics and exploratory feature validation.
- [Human error-review instructions](results/error_review_instructions.md): Completed first-round review and human-adjudication workflow.
- [Adjudication protocol](protocols/adjudication_protocol.md): Input preservation, final-decision merging, and reporting rules.
- [Adjudication results](results/adjudication_results.md): Final diagnostic observations, corpus-label differences, and four uncertain labels.
- [Official holdout protocol](protocols/official_holdout_protocol.md): Additional-data cleaning, overlap exclusion, and frozen inference.
- [Official holdout results](results/official_holdout_results.md): Classical gains on 17,450 same-period posts, without a transfer claim.
- [Transformer benchmark protocol](protocols/transformer_benchmark_protocol.md): Pinned model, three seeds, 512-subword policy, matched controls, and selection lock.
- [Transformer benchmark results](results/transformer_benchmark_results.md): Stronger overall scores with small, uncertain article gains.
- [Matched wrong-body experiment](results/matched_body_validation.md): Swapping results and interpretation.
- [Engineered-feature protocol](protocols/engineered_features_protocol.md): Prepared writing and relationship features.
- [Optional-feature protocol](protocols/optional_features_protocol.md): Separate metadata preparation.

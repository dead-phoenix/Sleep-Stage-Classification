# FIT5149 Assessment 2 — decisions log

Read this before you open the notebook. Section 0 says what is and is not done. Sections 1–9 explain every decision in pipeline order, in the form the examiner will ask it: *what, why, what would change if it were different.*

---

## 0. What you have, and what you still must do

**Delivered**
- `FIT5149_Ass2_Notebook.ipynb`: the template, sections 1–11, with the three existing code cells per section kept as they were and the missing cells added.
- `sleepcrf/`: the module the notebook imports (`io, cleaning, validation, features, models, crf, evaluation, overview, network, plots, submission`).
- `requirements.txt`, `ai_use.txt` (draft), this file.

**Not done, and cannot be done by me**
1. **I never saw `train.csv` / `test.csv`.** Only the PDF, the template and your EDA notebook were uploaded. Every number in this log that describes the data comes from your EDA outputs. I tested the code on synthetic data shaped like yours (`dev/make_synthetic_data.py`): the whole notebook runs top to bottom and the CRF decode matches `crfsuite`'s own Viterbi. That proves the code runs, **not** that the results are good.
2. **The notebook has no results text.** Anywhere I would otherwise quote a number, the markdown says `⟦…⟧`. Run the notebook, read each output, and replace each placeholder with what you see. The assignment says an uninterpreted output earns nothing, and the interview asks you to explain results you wrote yourself. Search the notebook for `⟦` before you export; there should be none left.
3. **Your own `sleepcrf` package.** The template's first cells import `sleepcrf.cleaning`, `sleepcrf.features` and so on, and your memory log says you were implementing D1–D8 in Cursor. That code was not uploaded, so I wrote the package from the names and calls in the template. If you have your own, keep it for sections 1–3 and use mine for the new files (`crf.py`, `evaluation.py`, `network.py`, `submission.py`, `overview.py`). My new files only need this from `FoldPreprocessor`: `.fit(df)`, `.transform(df)`, `.selected_`, and the constructor flags `decorrelate`, `scale`, `subject_norm`.
4. **Interview (Part IV, 10 marks, mandatory).** Non-attendance is zero for the whole assessment, and code you cannot explain loses its marks. Section 9 below lists the questions to rehearse.
5. **AI declaration (section 11 of the notebook, `ai_use.txt`, the AI chat history file).** I pre-filled one row for this chat. Add Cursor and anything else you used, and attach the chat history.
6. Submission mechanics: two separate Moodle uploads (notebook PDF, ZIP), no data files in the ZIP, a selected Kaggle submission. Bundling the PDF inside the ZIP costs 3 marks.

---

## 1. Data cleaning (notebook §1, `cleaning.py`)

**Principle: stateless and column-agnostic.** The spec says the damaged columns in `test.csv` differ from `train.csv` (your EDA confirms it: three string-damaged columns in each, none shared). A rule written as "fix these three columns" crashes on test and you cannot submit. So every rule keys on *value or name pattern*, and none is fitted. Stateless also means it is safe to run before the folds without leaking.

| Rule | Why |
|---|---|
| Non-numeric string → NaN (`SENSOR_ERROR`, `#REF!`, `CHECK_LEAD`), found with `pd.to_numeric(errors="coerce")` on every feature column | These made 3 columns `object` dtype and would stop most models. Found by parsing, so it also catches a column I have never seen. |
| ±inf and magic sentinels (-999, 9999, …) → NaN | Silent poison, runs without error. |
| Physical ranges by feature *family* (name patterns): power ≥ 0, relative power ∈ [0, 1], entropy ≥ 0, Higuchi FD ∈ [1, 2], Katz/Petrosian FD ≥ 1, Hjorth ≥ 0, kurtosis ≥ −2 | Spec: violating a physical constraint is proof of corruption, worth more than an unjustified 3σ rule. |
| Abs/Rel identity: Rel_b = Abs_b / total power, so `Abs_b / Rel_b` is the same for all five bands of one epoch. Per-epoch median of `log(Abs/Rel)` is the total; a band deviating by more than 1e-3 (log units) is corrupt. Both cells set to NaN. | The spec names "exact algebraic relationships" explicitly. Which of the two cells is wrong is undecidable, so both go. |

**Bad cells become NaN, rows are never dropped.** A dropped epoch silently shortens a recording and puts non-adjacent epochs next to each other, which the CRF would treat as neighbours.

**Imputation is deliberately not here.** Imputation learns a median, so it is fitted, so it lives inside the fold (§4).

**Sorting.** `Row_ID` is shuffled and the file is not in time order (your EDA). The last cleaning step sorts by `(Subject_ID, Recording_ID, Epoch_ID)` and resets the index, so row position equals time order and fold indices are positions.

**Check these on the real data (I could not):**
- The cleaning report lists every rule that fired. If a range rule flags thousands of cells, my bound is wrong for that family: look at the column and loosen it in `RANGE_RULES`. I deliberately did not constrain Teager energy (it can be slightly negative) or Hjorth complexity ≥ 1.
- The Abs/Rel tolerance of 1e-3 assumes the CSV keeps enough digits. If every row is flagged, the values are rounded; raise `tol`.
- The EDA found only string corruption. The spec says "more than one kind", so expect the range or identity rules to find something. If they find nothing, say so in the notebook (the placeholder asks for it).

**Duplicates.** The report counts rows with identical features but different IDs (Appendix C asks). They are not dropped, only reported; decide after you see the count.

**Test contiguity.** `check_epoch_contiguity(test, strict=False)` only reports. `segment_ids` splits a recording wherever `Epoch_ID` jumps, so a gap in a test recording starts a new chain instead of letting windows and the decode cross it.

## 2. `System_Calibration_Code` is excluded (notebook §1–2)

Your EDA: 50 distinct codes for 50 subjects, constant within a subject across both nights, no code shared with test. It is a subject fingerprint (Appendix F.1's "second leakage route"). A tree model could memorise person → stage mix. On new test people it is useless. It is excluded from the features always. The ablation in §2 *measures* what it would have been worth, so the decision is evidence-based rather than asserted.

## 3. Validation (notebook §2, `validation.py`)

- **Grouping key = `Subject_ID` only.** Both nights of a person go in the same fold; otherwise night 2 trains on the person that night 1 tests on.
- **Time key = `(Subject_ID, Recording_ID)` sorted by `Epoch_ID`.** Used only for sequences, windows and decodes. These are two different keys; the spec says the interview asks about this.
- **5-fold `StratifiedGroupKFold`, shuffled, seed 0, saved to `artifacts/folds.json`.** 50 subjects gives 10 per fold. 5 folds trains on 40 subjects, which makes CV slightly pessimistic relative to the final 50-subject model (Appendix D: you can quantify this by comparing 5- vs 10-fold; I did not, it is an optional extra). Stratified so the stage mix is comparable across folds, which matters because it varies enormously between people. Leave-one-subject-out was rejected: 50 CRF fits per setting for little gain.
- **Same-stage-probability plot** is the spec's ordering sanity check (should fall with gap).
- **Leakage ablation** (`calibration_ablation`): {subject-independent, random-row} × {code excluded, included}, one fast gradient-boosting model on every third epoch. Random-row vs subject-independent measures route 1; the code's effect measures route 2. Speed trade-off: a subsample and 60 iterations; it is a diagnostic, not a reported model.

## 4. Features and multicollinearity (notebook §3, `features.py`)

Everything here is fitted in `FoldPreprocessor.fit` on the training subjects of one fold. Order of steps, and why that order:

1. **Median imputation** of the NaNs from cleaning. Median because the features are heavy-tailed.
2. **`log1p(x / s)`** on non-negative features whose training skew exceeds 1; `s` is the training median of positives. Plain `log1p(x)` does nothing useful if a feature's scale is 1e-12 (absolute power) or 1e6 (energies); dividing by a fitted scale makes it scale-free. Signed features (skewness etc.) are left alone.
3. **Optional per-subject standardisation** (`subject_norm`). Subject variability is the dominant error source (your EDA and the spec say so). Subtracting each person's own mean and dividing by their s.d. uses no labels and no other person's data. Risk: a person who spends a lot of the night in N3 has their N3 shifted toward zero. So it is a *hyperparameter decided by CV*, not assumed. It is `False` by default.
4. **Cluster then VIF.** Average-linkage clustering on `1 − |r|`, cut at |r| = 0.9; keep the feature with the highest ANOVA F against stage in each cluster (so the survivor is the most informative, not arbitrary); then drop the highest-VIF feature until all VIF ≤ 10. Why both: clustering removes the obvious families (Abs vs Rel power, the three fractal dimensions, sub-band statistics) cheaply and interpretably; VIF catches multi-way redundancy that no single pair shows. PCA was rejected: components cannot be explained feature by feature, and the interview wants "which feature and why".
5. **Standardise** the survivors.

**Who it is for.** The linear-emission models (logistic regression, CRF). The gradient-boosting baseline gets all features (`decorrelate=False, scale=False`): trees are indifferent to collinearity, and the spec asks you to say which model the treatment is for.

**`drop_list_stability`** shows which features were dropped in how many folds. A stable list means the selection reflects the data, not the fold. **`magnitude_report`** applies the fitted pipeline to held-out subjects and reports non-finite cells and extreme z-scores, a check that the fitted transform does not blow up on unseen people. Extreme values are not clipped (heavy tails are real; corruption was handled in §1).

## 5. Baselines (notebook §4, `models.py`)

Spec: at least one model that does not model label transitions, tuned on the same folds, with its type stated. I use three so each answers a different question:

| Baseline | Answers |
|---|---|
| Logistic regression, per-epoch, class-balanced, on the decorrelated features | Same linear family as the CRF emission. The cleanest test of what *transitions* add. |
| Gradient boosting (sklearn `HistGradientBoostingClassifier`), per-epoch, raw features | The best you can do with independent epochs and a nonlinear model. If the CRF only beats LR and not this, the CRF's win is partly just nonlinearity. |
| Gradient boosting + rolling-mean context features | The fair rival to a CRF: it also sees neighbours, but through features not a label chain. Appendix F.3: the large gain lies between per-epoch and anything that sees context. |

Context features (`add_context`): centred rolling means over 5 epochs (2.5 min) and 21 epochs (10 min), computed per contiguous segment, never across a recording boundary.

Grids are small (LR: C × subject_norm; GB: learning rate × leaves; context: window set). **Honest caveat, written in the notebook:** choosing the best setting on the same folds you then report is slightly optimistic. Nested CV would remove it at a cost of several times the compute; I judged it not worth it for grids this small, and said so.

## 6. The CRF (notebook §5, `crf.py`)

- **Shallow, `sklearn-crfsuite`.** The spec: a well-tuned shallow CRF you can fully explain beats a deep one you cannot. Every weight is a number attached to a named feature and a stage, and `A` is a 5×5 matrix you can print and defend.
- **One chain per contiguous recording segment** (`segment_ids`). Training maximises the conditional log-likelihood of the true path (L-BFGS, elastic net `c1`, `c2`).
- **Own decoders.** I extract the fitted emission weights `W` and transitions `A` from crfsuite and decode in numpy: `argmax` (no transition layer), `viterbi` (best path), `marginal` (forward-backward, argmax of per-epoch posteriors). Same parameters, so the differences between decoders are exactly the effect of the transition layer and of the decode type (Appendix F.3 says to measure the Viterbi/marginal difference). I verified `viterbi` equals crfsuite's own `predict` on a test recording.
- **Imbalance (`alpha`).** Path likelihood does not weight rare stages. Rather than retrain with class weights (not available in crfsuite), I add `−α·log(prior)` to the emission scores at decode time. It is one number, swept for α ∈ {0, 0.5, 1} at no extra training cost, and it is chosen by CV. A per-class bias vector tuned on validation data would be a bigger overfit risk.
- **Tuning.** Grid over (c1, c2); α swept per fit; then variants of the winner (per-subject standardisation, context features). The final config is chosen *in code* by best mean CV Macro F1, so Restart & Run All reproduces it.
- **Context in features and in the CRF.** Section 6 reports each alone and both together: `CRF per-epoch features` vs `CRF + context features`, each decoded by argmax, Viterbi and marginal. The spec requires this and Appendix F.2 predicts overlapping gains: your markdown must explain why joint < sum of separate.
- **Transition matrices.** Learned `A` (log-scores) printed next to the empirical `log P(next | current)` counted within recordings (pseudocount 1) and the raw counts. They are on different scales (A interacts with emissions and is not normalised), so the notebook compares patterns and gives an off-diagonal Spearman correlation. Do not call `A` a probability matrix at the interview.

**Compute warning for the real data.** `sklearn-crfsuite` needs Python dicts per epoch, so memory grows with the number of features. Context features triple the dimension. If a fit runs out of memory or is too slow: lower `max_iter` (100 now), reduce the grids in §5, or drop the 21-epoch window. The tuning cells are the slow part; run them once and let them finish.

## 7. Evaluation (notebook §6, `evaluation.py`)

- **Metric:** Macro F1 (the Kaggle metric), mean ± s.d. over 5 folds, with per-class F1, as the spec requires. Accuracy is not reported as a headline: the stage mix varies hugely between people.
- **One fit per fold, many decoders** (`run_cv`): all CRF rows come from the same fitted models, so differences are not training noise.
- **Do not assume the rarest stage is hardest.** The spec says check. The per-class table and the markdown placeholder force you to state which stage actually has the lowest F1.
- **Confusion matrices** are row-normalised (diagonal = recall) for the best baseline and the CRF.
- **Hypnograms:** the median-F1 and the worst recording, chosen by rule (`representative_recordings`), not by how nice they look; true vs baseline vs CRF.
- **Failure modes** (measured, not asserted): errors near true stage changes vs interiors, the rate of isolated one-epoch predictions (flicker), per-subject Macro F1 spread, the worst five subjects.
- **Delta row:** CRF minus best baseline per class: which stages the CRF helped or hurt.

## 8. Kaggle (notebook §7, `submission.py`)

Final model = the selected configuration refitted on all 50 subjects (preprocessing refitted too), saved with joblib, test recordings decoded one at a time. The writer reads the sample file for its column names and ID order and asserts every ID has a prediction. **Select the final submission from CV rank, not from the public board** (8 of 28 subjects, ±0.035; the spec calls chasing it examinable). A CV vs leaderboard gap has two causes (40 vs 50 training subjects; different people); the markdown asks you to say which dominates once you see your score.

Score thresholds for the 5 marks: ≥0.780 → 5, 0.750–0.779 → 4, 0.715–0.749 → 3, 0.670–0.714 → 2. I cannot predict where you land; the reference ladder runs from a per-epoch classifier on raw features up to a tuned sequence model.

## 9. Bayesian network (notebook §8–10, `network.py`)

**Scenario (my own, not Appendix G's):** triage of referrals from a single-channel home night: which referral needs a laboratory study first. Supports triage, not diagnosis. Appendix G warns that copying its scenario scores low; this one uses different variables and queries (N3, efficiency, REM latency, fragmentation, decoder confidence, age, suspected pattern) and a collider on efficiency.

**Variables (7).** CRF-derived (5, spec needs ≥ 2): `N3Share`, `SleepEff`, `REMLatency`, `Fragmentation`, `CRFConf`. External (2, spec needs ≥ 1): `Age`, `Condition`. Summaries use the **out-of-fold** decoded hypnograms, so the CRF has not seen the subject it is summarising.

**Discretisation.** Tertiles of the real recordings for N3, efficiency and fragmentation; `CRFConf` at the median; REM latency at 15 min (sleep-onset-REM range) and 90 min (textbook typical). Tertiles make the real healthy cohort roughly uniform per bin, which is a stated convention rather than a clinical threshold; the REM-latency cut-points are the only clinically anchored ones.

**Where the tables come from (the weakest point — be ready to say this).**
- The 98 real recordings are healthy volunteers, so they cannot give age or disease tables.
- So: a synthetic referral cohort (30,000) whose *baseline* mean and spread per summary come from the real decoded recordings, and whose age/condition *shifts* are assumptions in the `Assumptions` dataclass (in SD units). The *directions* follow the sources named in the assignment's own reference list (Ohayon 2004, Kocevska 2021, Baglioni 2014, ICSD-3-TR, Stephansen 2018). **The magnitudes are mine. I did not read them off the papers, and the notebook says so.** The spec accepts synthetic data if the assumptions are written down and sourced; it penalises a "made-up disease node with arbitrary tables".
- Referral mix (55/35/10) and age mix (30/40/30) are assumed and are the prior of every query (Appendix D: say whose prior your queries assume).
- Tables are counts with a pseudocount of 1 (a prior, visible in the answers, as Appendix D says). Only `CRFConf | Fragmentation` is estimated from real data.
- If you can find real numbers for any effect (e.g. from the CAP database in Appendix G), replace that entry in `Assumptions`; that strengthens the 1-mark "variables, sources and discretisation" item.

**Edges and absent edges**, with the reason for each, are in the notebook. The one most likely to be challenged: **Age → Condition is absent** (referral mix assumed independent of age). It is debatable and it is what keeps the immorality clean (parents non-adjacent).

**Subgraphs (spec needs ≥ 2 of 3; all three are present):** chain Condition → Fragmentation → CRFConf; fork REMLatency ← Condition → Fragmentation; immorality Age → SleepEff ← Condition. `subgraph_checks` verifies each with pgmpy's d-connection test, with and without the middle node observed.

**Independence check against data.** The three implied independences are tested on the real recordings with a permutation test on mutual information (stratified for the conditional one). All real recordings are healthy, so `Condition` is constant there. Recordings from one subject are not independent, so p-values are optimistic; 98 recordings give low power. If a statement is rejected, say so and say which edge is missing, rather than hiding it. A rejection is a good result for the "defend your structure" mark.

**Queries (4).** Q1 marginal, exact. Q2 evidence-based, exact and sampled (likelihood weighting at 100 to 100,000 samples, with the error against the exact answer). Q3 evidence-based, exact: the explaining-away effect of the collider. Q4 MAP, exact (`map_query`) and sampled (most heavy weighted joint among 50,000 samples).

**§10 discussion.** Includes a runnable intervention: `model.do(["SleepEff"])` cuts the edges into efficiency, so `P(Condition | do(SleepEff = Low))` is the prior, while observing `SleepEff = Low` shifts it. This is the observational vs interventional point in the spec.

---

## 10. Questions to rehearse for the interview

You must explain these in your own words; reading code aloud is not an answer.
1. Why is the CV grouping key `Subject_ID` but the sequence key `(Subject_ID, Recording_ID)`? What breaks if you swap them?
2. Where is the scaler fitted? The imputer? The clustering? What happens if you fit it on all of `train.csv` first?
3. Why is `System_Calibration_Code` excluded, and what does the ablation table show?
4. What is the Abs/Rel identity and why does a violation prove corruption?
5. What does `A[N3, REM]` being strongly negative mean? Why is A not a probability matrix? Where do learned and empirical matrices disagree and why?
6. What is the difference between Viterbi and marginal decoding? Between the CRF's emission argmax and the CRF?
7. Why do context features and the CRF give overlapping gains?
8. What does `alpha` do and why does it only change decoding?
9. Why can the CV score and the leaderboard differ? Why not tune on the public board?
10. Why is VIF computed as the diagonal of the inverse correlation matrix?
11. Walk through the three subgraphs. What does conditioning on a collider do? Show it with Q3.
12. What does the pseudocount do to a posterior? What is the prior of Q2 and whose is it?
13. What is the difference between `P(C | SleepEff = Low)` and `P(C | do(SleepEff = Low))`?
14. Which parts of the network are real data and which are assumptions? Why can this not support a diagnosis?
15. For any cell: what does it do, why is it written this way, what changes if this line is removed? Run it in front of the examiner.

---

## 11. Revision after the first real-data run (read this; it supersedes earlier statements)

The first full run on `train.csv` gave CV Macro F1 of 0.652 for the submitted CRF (Viterbi, context features) and a Kaggle score of 0.676. Reading the outputs showed four problems, three fixed here.

1. **Cleaning bug (fixed).** My Higuchi FD range rule [1, 2] was wrong: on the wavelet sub-bands the median is about 2.0 and the maximum about 2.07, so the rule deleted tens of thousands of valid cells in five columns of train and test. The rule is now "≥ 1" only. The Abs/Rel identity tolerance is 1e-6 (it holds to about 1e-12 on train). Real corruption found: 18 string cells and 18 `-9999` sentinels in train, the same kinds in different columns in test, and five `PSD_Rel_Delta` values in the hundreds in test.
2. **Viterbi decoding erased N1 (fixed).** Viterbi gave N1 F1 0.18–0.23 against 0.31–0.34 for marginal decoding, and Macro F1 0.652 against 0.692 on identical fitted parameters. Viterbi returns the single most probable path, which favours long runs and drops short stages; marginal decoding maximises each epoch's posterior and fits a per-class F1 metric better. The final model, the CV comparison and the Part II hypnograms now use marginal decoding. Viterbi is still reported as a comparison row.
3. **α grid was too coarse (fixed).** α = 0.5 and 1.0 collapsed the score (0.51, 0.34). The grid is now {0, 0.05, 0.1, 0.2, 0.3} and uses marginal decoding. On fold 0 the best value was about 0.1.
4. **Linear emissions are weak (not fixed).** The CRF's emission-only argmax scores 0.39–0.44 (REM F1 about 0) while gradient boosting scores 0.67–0.70. This is why the best baseline still beats the CRF.

**Per-subject standardisation** hurt logistic regression (0.634 → 0.615) and the CRF, so it is no longer a CRF variant. It is still tested for logistic regression in section 4.

**Position-in-night features** (fraction of the night, hours from start and to end, recording length; `add_position`, option `position=True`) are now a CRF variant and a gradient-boosting option. They use only `Epoch_ID` and the recording's own length, both known at test time, and are computed within contiguous segments. Measured on the real data: gradient boosting with context 0.703 → 0.709 (full-data fit); on fold 0 the CRF with context and position scored 0.696 (marginal, α = 0) and 0.698 (α = 0.1).

**Tried and rejected on out-of-fold gradient-boosting probabilities:** per-class bias tuning to maximise Macro F1 (0.708, no gain over 0.709) and smoothing with the empirical transition matrix (best 0.7134, +0.004; stronger smoothing or a prior correction was worse). Extra context windows (3, 9, 41 epochs) added about +0.005 (0.7119 vs 0.707 on half the training epochs).

**Not shipped:** a two-stage model (gradient boosting probabilities feeding a CRF). Given the smoothing result above I expect only a few thousandths of gain, and the code was never run end to end, so it is not in the package. Mention it as future work if asked.

**What to expect.** CV around 0.69–0.71 for the CRF. Your first run had Kaggle about 0.024 above CV; if that offset holds, 0.715–0.73 is plausible. That is an extrapolation, not a measurement. The brief requires the Kaggle file to be the CRF's predictions, so do not submit the gradient-boosting model's output.

**You must re-run the whole notebook** (cleaning changed, so every number changes), re-read every output, and fill each `⟦…⟧` placeholder from the new outputs. The section 1 cleaning markdown already states the real-data cleaning findings.

---

## 12. Revision after the second real-data run (Kaggle 0.73742)

Second run: plain CRF (context features, marginal decoding, α = 0.05) CV Macro F1 0.697 ± 0.011; best baseline (boosting + context) 0.710 ± 0.017; Kaggle 0.73742 (about +0.04 above CV, so the test subjects are easier than the average training fold). Reading the outputs:
- The CRF now loses to boosting on W (−0.034), N1 (−0.068) and N3 (−0.041) but wins on N2 and REM. Its emission-only argmax is far below boosting (0.39–0.44), so the linear emission is the bottleneck, not the transitions. The CRF does remove flicker (isolated predictions 5.5 % → 1.0 %).
- Position features did not help the CRF (0.692 vs 0.697) but helped boosting (0.7099 vs 0.7043).
- 53 % of the CRF's errors sit within 2 epochs of a true stage change; per-subject Macro F1 ranges 0.33 to 0.85 (worst: subject 70).
- Per-subject standardisation hurt logistic regression again (0.613 vs 0.632).

**Change: a stacked CRF (`sleepcrf/stacking.py`, used in section 6).** Stage 1 is gradient boosting on context + position features; stage 2 is the same shallow linear-chain CRF, with the stage-1 log-probabilities and their 5- and 21-epoch rolling means as emission features (standardised: raw log-probabilities reach −14 and L-BFGS fails to move otherwise; my first version had this bug and scored 0.10). Stage 2 is trained on **out-of-fold** stage-1 probabilities from 3 inner subject-grouped folds, so it never sees probabilities from a model that trained on the same subject. Stage 1 fits every second epoch (`stride=2`) for speed; on the exploration run this cost about 0.002.
- **Evidence before this change (exploration, not the notebook's nested protocol):** reusing one set of out-of-fold boosting probabilities across the same five folds, the stage-2 CRF scored 0.719–0.720 against 0.709 for boosting alone and 0.697 for the plain CRF. That shortcut leaks a little (stage-1 models for the training subjects had seen the validation subjects), so expect the nested number in the notebook to be somewhat lower; the notebook picks the stacked model only if its nested CV mean beats the plain CRF.
- **Smoke test:** the full class (inner folds, fit, decode, confidence, `fit_final`, save) ran on a 12-subject subset. The 5-fold nested run on all 50 subjects was NOT run by me. It fits about 4 boosting models per outer fold, so expect roughly 25–40 minutes, plus a similar final fit.
- **Compliance with the brief:** the submitted file is still a linear-chain CRF's decode (emissions linear in stage-1 outputs, learned 5×5 transition matrix). Be ready to explain stacking, why out-of-fold inputs are required, and why a plain boosting submission would not satisfy "submit the CRF's predictions".
- Rejected earlier: per-class bias tuning (no gain), stronger smoothing (worse), extra context windows (+0.005 on boosting only).

**What to do:** re-run the notebook from the top. Section 6 now includes the stacked model in the comparison; section 7 uses it automatically if `use_stacked` is true; section 8's network is built from whichever model won. Fill every `⟦…⟧` from the new outputs, including the `use_stacked` value. If the 5-fold stacked cell is too slow for you, lower `inner_folds` to 2 or raise `stride` to 3 in `STACK`.

---

## 13. Third run: Kaggle 0.73712, and the section 9 crash

- **Score.** The nested 5-fold CV of the stacked CRF is **0.720 ± 0.017**, against 0.697 ± 0.011 for the plain CRF and 0.710 ± 0.017 for the best baseline. The stacked model is therefore the right final model (it beats the plain CRF by more than a fold s.d., on honest nested folds). Its Kaggle score (0.73712) is the same as the plain CRF's (0.73742) because the public board uses only 8 of the 28 test subjects and is noisy to about ±0.035, so a 0.02 CV gain is invisible there. The private board uses the other 20 subjects; select the stacked submission on CV, not on the public number.
- **Section 9 crash.** Q2's sampled query called pgmpy's `likelihood_weighted_sample`, which fails inside `sample_discrete_maps` on your pgmpy version ("too many indices for array", pgmpy internals changed between versions). Fix: `network.py` now has its own likelihood-weighted sampler (`likelihood_weighted_samples`): visit nodes parents-first, clamp evidence nodes and multiply the sample weight by P(observed state | sampled parents), draw the others from their CPT column. It uses only the saved CPTs, so it does not depend on pgmpy's sampler. I checked it against exact inference (error 0.004 at 10,000 samples, 0.005 at 100,000 for Q2). `map_query` is now exact variable elimination for the joint posterior then its argmax (same answer as pgmpy's on my test), also to avoid version differences.
- **Not verified on your pgmpy version:** `model.do(...)` and `is_dconnected(...)` (section 10 and the subgraph table; `is_dconnected` already ran fine in your notebook). If section 10 fails, send me the traceback.

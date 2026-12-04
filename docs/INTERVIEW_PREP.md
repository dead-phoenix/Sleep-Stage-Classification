# FIT5149 Assessment 2 — Interview Prep Guide

**Student ID:** 35909684  
**Notebook:** `FIT5149_Ass2_Notebook ver 6.ipynb` (**ver 6_1** report text)  
**Package:** `sleepcrf/`  
**Submitted model:** Stacked CRF (boosting → CRF), marginal decode, **`alpha=0.0`**, `c2=0.1`  
**Plain CRF (not submitted):** context on, marginal, **α = 0.05**, c1 = 0, c2 = 0.05  
**Stack settings:** `inner_folds=3`, stage-1 `stride=2`  
**CV Macro F1:** 0.720 ± 0.017 | **Public Kaggle:** ~0.737

Use this as a speaking script. Aim for the rubric’s top band: (1) what the cell does, (2) why it is written that way, (3) what a named line costs if removed, (4) the follow-up *mechanism* in your own words.

---

## How marks are won (memorise the bar)

| Block | Marks | Top-band answer |
|---|---|---|
| **Q1 Code walkthrough** | 4 | Explain the cell fully *and* what removing a named line would change, then answer the one-step follow-up with a mechanism. |
| **Q2 Concept (I/II)** | 3 | Core of question + follow-up says *what goes wrong* or *why the method works*, not only *what it is*. |
| **Q3 Network** | 3 | Structure/tables/inference clean; limitation is **specific to your network** (not “correlation ≠ causation”). Never claim it diagnoses. |
| **Pitch** | +3 | Problem → solution → value → evidence/limits → close, ≤60s, non-technical, no medical claims. |

**Golden rule for any code cell:**  
“This cell does X. It is written this way because Y. If you remove line Z, then W happens, because …”

---

## Snapshot of YOUR numbers (quote these confidently)

| Item | Value |
|---|---|
| Data | 50 subjects, 98 recordings, 126,118 epochs |
| Best baseline | GradBoost + context: **0.710 ± 0.017** |
| Plain CRF (context, marginal) | **0.697 ± 0.011** |
| Stacked CRF (submitted) | **0.720 ± 0.017** (`inner_folds=3`, `stride=2`) |
| Transitions alone (per-epoch CRF) | argmax 0.437 → marginal **0.680** (+0.243) |
| Flicker | baseline 5.5% → CRF **0.9%** |
| Hardest stage | **N1** (F1 0.392), not rarest N3 (F1 0.775) |
| Leakage ablation | subject→random row: +0.055 F1; calib code on honest folds: ≈0 |
| Network prior | Healthy 55% / Insomnia 35% / Narcolepsy 10% |
| Q2 (short REM + low frag) | Healthy 0.384 / Insomnia 0.088 / Narcolepsy **0.529** |
| Q3 explaining-away | P(Insomnia\|low eff)=**0.482**; older→**0.435**; young→**0.538** |

---

# PART A — Code explanation bank

For each component: **aim · what it does · why · remove-a-line · likely follow-up**.

---

## A1. Cleaning (`clean_stateless` / `sleepcrf/cleaning.py`) — §1

**Aim:** Turn corrupted cells into NaN without breaking time order; rules must work on train *and* test even when damaged columns differ.

**What the cell does:** Loads raw CSVs, applies four rule families, sorts by `(Subject_ID, Recording_ID, Epoch_ID)`, reports what fired.

**Rules (say them in order):**
1. Non-numeric strings (`SENSOR_ERROR`, `#REF!`, …) → NaN via `pd.to_numeric(errors="coerce")`
2. ±inf and magic sentinels (`-9999`, …) → NaN
3. Physical ranges by *name pattern* (power ≥ 0, Rel ∈ [0,1], FD ≥ 1; Higuchi has **no** upper bound — wavelet values reach ~2.1)
4. Abs/Rel identity: for each epoch, `log(Abs_b/Rel_b)` should be the same across bands; outliers → both Abs and Rel of that band → NaN

**Why this way:** Spec says test’s damaged columns differ. Hard-coding “fix these three columns” crashes on test. Stateless = safe *outside* folds (no fitted medians). Never drop rows: a missing epoch makes non-neighbours look adjacent to the CRF.

**If you remove…**
| Line / rule | Cost |
|---|---|
| `errors="coerce"` / string rule | Object dtypes remain; models crash or silently skip columns |
| Sentinel rule | Poison values stay; models treat −9999 as huge real power |
| Higuchi upper bound `[1,2]` (the bug you fixed) | Tens of thousands of valid cells become NaN → worse features |
| Abs/Rel check | Algebraic corruption stays invisible |
| Sort by Epoch_ID | Row order ≠ time; context windows and CRF chains scramble |
| Drop rows instead of NaN | Contiguous chain broken; transitions learn fake neighbours |

**Follow-up (mechanism):** “Why not impute here?”  
Imputation fits a median → fitted step → must live *inside* each fold (`FoldPreprocessor`), otherwise validation subjects leak into the imputed value.

**Abs/Rel one-liner:** Relative power is Abs / total. So Abs/Rel equals total for every band. If one band’s ratio disagrees, at least one of Abs or Rel is corrupt — we blank both because we cannot tell which.

---

## A2. Contiguity check (`check_epoch_contiguity`) — §1

**Aim:** Prove every recording is exactly Epoch_ID `1..n` with no gaps.

**What:** Groups by recording; checks first=1, last−first+1 = n, monotonic.

**Why:** Gaps would let rolling windows and Viterbi treat distant epochs as neighbours.

**If you remove `strict=True` on train:** Silent gaps; CRF trains on false transitions.

**Follow-up:** Test uses `strict=False` because we only report; at decode time `segment_ids` starts a **new chain** wherever Epoch_ID jumps, so a gap never crosses into one window/decode.

---

## A3. Folds (`make_folds` / `StratifiedGroupKFold`) — §2

```python
# grouping key = Subject_ID ALONE
sgkf.split(df, df[LABEL_COL], groups=df[SUBJECT_COL])
```

**Aim:** Honest subject-independent CV; same stage mix across folds; reproducible folds in `artifacts/folds.json`.

**What:** Maps each of 50 subjects → fold 0–4 (10 per fold). Both nights of one person share a fold.

**Why Subject_ID, not Recording_ID:** If nights split across folds, the model sees person A’s night 1 in train and night 2 in val → person-level leakage (same EEG style, calibration fingerprint patterns).

**Why Stratified:** Stage mix varies hugely across people; stratification keeps Wake share gaps ≤ ~6.4 pp so Macro F1 fold variance is not just class mix.

**If you remove…**
| Change | Cost |
|---|---|
| Group by `Recording_ID` instead | Same person in train and val → inflated F1 |
| Drop stratification | Some folds almost no N3 → noisy Macro F1 |
| Fit scaler on all train before splitting | Leakage: val subjects enter fold medians/scalers |
| Don’t save `folds.json` | Later sections may silently use different splits |

**Follow-up (THE classic pair of keys):**  
- **Grouping key** = `Subject_ID` → who can see whom in CV.  
- **Sequence key** = `(Subject_ID, Recording_ID)` sorted by `Epoch_ID` → who is a time neighbour.  
Swap them: grouping by recording leaks people; sequencing by subject alone would glue night 1’s last epoch to night 2’s first as if continuous.

---

## A4. `segment_ids` — used everywhere for windows/CRF

**Aim:** Integer ID of each contiguous run; new ID when recording changes **or** Epoch_ID jumps.

**If you remove the jump check:** A gap of 100 epochs is treated as adjacent → fake transitions and windows that average across a hole.

**Follow-up:** Complexity of Viterbi on a chain of length T with K=5 states is O(T K²) — linear in night length, quadratic in number of stages (tiny here).

---

## A5. Same-stage-probability plot — §2

**Aim:** Sanity-check that Epoch_ID order is real time.

**Result:** P(same stage) 0.90 at gap 1 → 0.48 at gap 40 (20 min), monotonic fall.

**If flat/rising:** Rows are shuffled; context/CRF would be nonsense.

**Follow-up:** This is the redundancy both rolling-mean context *and* the CRF transition matrix exploit.

---

## A6. Calibration ablation — §2

**Aim:** Measure two leakage routes with one fast model.

| Setting | Macro F1 | Interpretation |
|---|---|---|
| Subject-indep, no code | 0.655 | Honest baseline |
| Random-row, no code | 0.711 | **+0.055 = route 1** (same people in train/val) |
| Subject-indep + code | 0.649 | Code useless / slightly harmful on new people |
| Random-row + code | 0.730 | Code helps only when people leak |

**Decision:** Always subject folds; always drop `System_Calibration_Code` (50 codes ↔ 50 subjects = fingerprint; test codes unseen).

**If you include the code in the final model:** On test it is noise or harmful; on leaked CV it looks valuable → classic false confidence.

**Follow-up — both leakage mechanisms:**  
1. **Subject overlap** in folds → memorise person-specific stage mix / EEG quirks.  
2. **Subject ID proxy** (`System_Calibration_Code`) → explicit person fingerprint even under “subject folds” if you ever had overlapping codes (here codes don’t overlap test, so route 2 is “worthless on deployment,” proven by ablation).

---

## A7. `FoldPreprocessor` — §3

**Pipeline order (must recite):**
1. Median impute (heavy tails)
2. `log1p(x / s)` on non-negative skewed cols (`s` = train median of positives) — makes 1e−12 powers and huge energies comparable
3. Optional per-subject standardise (CV said **hurt** LR 0.632→0.613 → off)
4. Cluster on `1−|r|`, cut |r|=0.9, keep highest ANOVA-F per cluster
5. Drop highest VIF until all VIF ≤ 10
6. StandardScaler

**Who uses it:** Logistic regression + plain CRF. Trees get raw features (`decorrelate=False`) — indifferent to collinearity.

**If you remove…**
| Piece | Cost |
|---|---|
| Fit inside fold → fit on all train | Val subjects leak into medians, log scales, clusters, scaler |
| Clustering only, no VIF | Multi-way redundancy survives (VIF 540→8.44 needs both) |
| VIF only, no clustering | Slow/unstable; families less interpretable |
| PCA instead | Interview cannot name “which feature and why” |
| Apply to trees | Unnecessary; may drop useful nonlinear interactions |

**VIF mechanism:** `VIF_i = (R^{-1})_{ii} = 1/(1−R_i²)`. High VIF ⇒ feature nearly linear combo of others ⇒ unstable linear weights.

**Follow-up:** “Why keep highest F in a cluster?” Survivor is the most stage-informative member of a redundant family (e.g. keep best of Abs vs Rel), not an arbitrary pick.

---

## A8. Context features (`add_context`) — §4

**Aim:** Centred rolling means over 5 and 21 epochs (2.5 / 10 min) **within** `segment_ids`.

**Why:** Same-stage plot shows minutes of redundancy; fair rival to CRF without modelling label transitions.

**If you remove segment boundary:** Window averages across nights → leakage / nonsense.

**Result ladder:** LR 0.632 < HGB 0.672 < HGB+context **0.710** (+0.038 from context alone).

---

## A9. Baselines — §4

| Model | Role |
|---|---|
| Class-balanced logistic (decorrelated) | Same linear family as CRF emissions → clean “what do transitions add?” |
| HistGradientBoosting per-epoch | Best independent-epoch nonlinear model |
| HGB + context + position | Fair contextual rival without a label chain |

**If you only compare CRF to LR:** CRF win partly from nonlinearity, not only transitions. Comparing to contextual HGB isolates the transition layer.

**Position features:** Help trees (+0.006); hurt plain linear CRF (0.697→0.692) — trees can use nonlinear “late-night REM” effects; linear emissions cannot.

---

## A10. Plain CRF (`CRFStager` / `crf.py`) — §5

**Path score:**  
`Σ_t w[y_t] · x_t  +  Σ_t A[y_{t−1}, y_t]`

**Training:** Maximise conditional log-likelihood (L-BFGS, c1=0, c2=0.05).  
**Decoding (your code, same W and A):**
| Mode | What |
|---|---|
| `argmax` | Emissions only — **no** transition layer |
| `viterbi` | Single most probable path (favours long runs; crushed N1) |
| `marginal` | Forward–backward; argmax of P(y_t \| x_1..T) — **submitted** |

**α (decode-only):** Add `−α · log(prior)` to emissions. Rare stages get a boost without retraining. Swept {0, 0.05, 0.1, 0.2, 0.3}; with context best **α=0.05**.

**If you remove…**
| Piece | Cost |
|---|---|
| Transition matrix A in decode | Collapse to emission argmax (~0.39–0.44 Macro F1) |
| Own decoders; only crfsuite predict | Cannot ablate transitions on identical parameters |
| α | Rare-stage F1 may suffer; Macro F1 metric cares equally about all stages |
| Use Viterbi for final | N1 F1 ~0.20 vs ~0.35 marginal; Macro ~0.65 vs ~0.70 |
| Cross recording boundary in one chain | Fake transitions between nights |

**Viterbi vs marginal (mechanism):**  
Viterbi maximises P(whole path) → prefers sticky runs, deletes brief N1.  
Marginal maximises each epoch’s posterior → better for **per-epoch Macro F1** (Kaggle metric).

**A is not a probability matrix:** Learned log-potentials interact with emissions and are unnormalised. Compare *patterns* to empirical log P(next\|current); off-diagonal Spearman ρ ≈ **0.79** (p ≈ 4×10⁻⁵). Never say “A[N3,REM] = probability.”

**Negative A[N3,REM]:** Strong penalty for jumping N3→REM in one 30 s step — physiologically rare; model learns that stickiness.

---

## A11. Stacked CRF (`stacking.py`) — submitted — §6–7

**Stage 1:** Gradient boosting (context + position) → class log-probabilities.  
**Stage 2:** Same shallow CRF, but emissions = those log-probs + rolling means (5, 21), standardised (raw log-probs ~ −14 break L-BFGS).  
**Critical:** Stage 2 trains on **out-of-fold** stage-1 probs (`GroupKFold` on Subject_ID, `inner_folds=3`). Stage 1 fits every second epoch (`stride=2`). Submitted stack uses **`alpha=0.0`, `c2=0.1`** (plain CRF’s α = 0.05 is separate). Faster `inner_folds=2`/`stride=3` tied on CV (0.719 vs 0.720); denser kept for OOF fidelity — public board was only a noisy tie-break.

**Why OOF:** If stage 2 saw probs from a booster that trained on the same subject, it learns overconfident “cheating” scores that won’t exist at test time.

**Compliance:** Submitted file is still a linear-chain CRF decode (linear in stage-1 features + learned A). Plain boosting alone would not satisfy “submit the CRF’s predictions.”

**If you remove OOF / train stage 2 on in-fold probs:** Optimistic CV; stage 2 overfits to stage-1 memorisation.

**If you remove StandardScaler on log-probs:** L-BFGS fails to move; score collapsed to ~0.10 in an early bug.

**Numbers (this run):** Stacked **0.720 ± 0.017** vs plain CRF 0.697 vs best baseline 0.710. Delta vs baseline: Macro +0.010; REM +0.058, N2 +0.021, Wake +0.001; N1 −0.027, N3 −0.005. Public LB noisy (±0.035 on 8/28 subjects) — select on CV, not public board.

---

## A12. Evaluation / failure modes — §6

Say four measured modes:
1. **Boundaries:** 56% of CRF errors within 2 epochs of a true change (vs ~50% baseline); interior error rate 0.159 → 0.123  
2. **Flicker:** isolated preds 0.055 → 0.009  
3. **People:** per-subject Macro F1 **0.49–0.85** (worst subjects ~50, 74, 70)  
4. **Pairs:** W↔REM is *small* here (W→REM 0.01, REM→W 0.04) — not the brief’s predicted dominant pair. Large confusions: N1→N2 (0.33), N1→W (0.20), N3→N2 (0.23), REM→N2 (0.18), N1→REM (0.14). Smoothing helps N2/REM recall and costs N1/N3.

**If you cherry-pick pretty hypnograms:** Spec wants median and worst by rule (`representative_recordings`). Median ≈ subject 63 night 2 (F1 ~0.67); worst recording ≠ worst subject (recording-level vs person-level F1).

**Note:** “Worst 5 subjects” pools both nights; “worst hypnogram” is the single worst `(Subject, Recording)`.

---

## A13. Final fit / submission — §7

**Aim:** Refit selected config on all 50 subjects; decode each test recording separately; write `submission.csv` in sample `Row_ID` order.

**If you tune on public LB:** Overfit 8 subjects; private board punishes you. Spec calls this examinable.

**Honest stack choice (say this):** Faster stack (`inner_folds=2`, `stride=3`) tied denser on CV (0.719 vs 0.720). I kept denser because stage-1 OOF is closer to the final full-data stage-1. Public board agreed (0.737 vs 0.721) but was a **tie-break within ±0.035 noise**, not a tuning target. Spec still: select by CV rank first.

**CV vs LB gap:** (1) CV trains on 40 vs final 50 subjects; (2) different people. Public ~0.737 vs CV 0.720 → test slice slightly easier / noisy.

---

## A14. Bayesian network build — §8

**Scenario (your words):** Triage referrals after a single-channel home night — rank who needs lab follow-up. **Not diagnosis.**

**7 variables:**  
CRF-derived (OOF hypnograms): `N3Share`, `SleepEff`, `REMLatency`, `Fragmentation`, `CRFConf`  
External: `Age`, `Condition`

**Edges:** Age→N3Share, SleepEff; Condition→SleepEff, REMLatency, Fragmentation; Fragmentation→CRFConf.  
**Absent:** Age→Condition (keeps collider clean); Condition→N3Share; Age→REMLatency/Fragmentation.

**Tables:** Synthetic cohort 30k with **Assumptions** (directions from literature; **magnitudes are yours**). Pseudocount 1. Only `CRFConf|Fragmentation` from real data.

**CPT examples (this run):** P(REMLatency=Short|Narcolepsy)=**0.560**; P(SleepEff=Low|Insomnia, Older)=**0.898**; P(CRFConf=Low|Fragmentation=High)=**0.629**.

**Decoded healthy cohort (OOF):** median sleep efficiency 0.86, REM latency 83.5 min, fragmentation 8.27/hour.

**If you remove pseudocount:** Zero counts → zero / undefined probabilities; posteriors overconfident on rare combinations.

**If you estimate disease CPTs from the 98 healthy recordings:** Impossible — Condition is constant (all healthy).

**Independence check:** N3Share ⟂ Fragmentation was **rejected** (p=0.001) — honest limitation: graph omits a real dependence.

---

## A15. Queries — §9

| Q | Type | Punchline |
|---|---|---|
| Q1 | Marginal | P(Short)=0.077, P(Typical)=0.412, P(Long)=0.511 |
| Q2 | Evidence + MC | Short REM + low frag → Narcolepsy **0.529** (prior 0.10); Healthy 0.384, Insomnia 0.088; LW max error ~0.10 at N=100, ~0.005 at N=100k |
| Q3 | Collider | Low SleepEff → Insomnia **0.482**; older → **0.435**; young → **0.538** |
| Q4 | MAP | Mode = Insomnia + Older (weighted share **0.350**); Healthy/Older 0.209 — report marginals too |

**Likelihood weighting mechanism:** Clamp evidence nodes; multiply sample weight by P(evidence \| parents); estimate = weighted frequency. More samples → error shrinks ~1/√N.

---

## A16. `model.do(["SleepEff"])` — §10

**Observational:** P(Condition | SleepEff=Low) shifts Insomnia to **0.482** (Healthy 0.418).  
**Interventional:** P(Condition | do(SleepEff=Low)) = prior (0.55/0.35/0.10) — cutting incoming edges to SleepEff.

**Follow-up:** Never treat “low efficiency associated with insomnia” as “forcing efficiency low would change disease rates.” That is the causal mistake.

---

# PART B — Conceptual questions (Q2-style) + answers

Format: **Q → Core answer → Follow-up → Stretch (not required for 3/3).**

---

### B1. Subject folds vs sequence key
**Q:** Why is the CV key `Subject_ID` but sequences use `(Subject_ID, Recording_ID)`?  
**A:** CV asks “will this work on a new person?” so both nights stay together. Sequences ask “who is the previous epoch?” so chains stop at recording boundaries.  
**Follow-up — what goes wrong if swapped?** Recording folds: night 2 tests a person night 1 trained on → inflated score. Subject-as-one-chain: glue end of night 1 to start of night 2 → fake transitions.  
**Stretch:** Exact Viterbi cost O(T K²).

---

### B2. Leakage — both routes
**Q:** What is subject leakage?  
**A:** Train and val share people (or a person proxy), so the model memorises identity-linked patterns instead of staging rules that generalise.  
**Follow-up — two mechanisms:** (1) Same `Subject_ID` in both sides of a split. (2) Features that fingerprint a subject (`System_Calibration_Code`). Ablation: route 1 +0.055 F1; route 2 ≈0 on honest folds.  
**Stretch:** Ablation table design (2×2).

---

### B3. Why Macro F1, not accuracy?
**A:** Stage mix varies wildly across people (N3 0–29%). Accuracy is dominated by Wake/N2. Macro F1 averages per-class F1 equally — matches Kaggle and clinical interest in rare stages.  
**Follow-up:** Rarest ≠ hardest: N3 F1 high, N1 lowest (morphology blends with neighbours).

---

### B4. What does a CRF add over a classifier?
**A:** A linear-chain CRF scores a *path*: emissions from features plus a transition matrix A that prefers realistic sequences (long runs, rare N3→REM jumps).  
**Follow-up — why it works:** Sleep is sticky (P(same) stays high for minutes). Independent classifiers flicker; A penalises flicker. Measured: isolated preds 5.5%→0.9%; Macro +0.24 from adding transitions on the same emissions.  
**Stretch:** Joint gain of context+CRF < sum of separate gains — both attack the same temporal redundancy.

---

### B5. Viterbi vs marginal decoding
**A:** Viterbi = best single path. Marginal = per-epoch posterior from forward–backward.  
**Follow-up — what goes wrong with Viterbi for Macro F1?** Path optimum erases short N1 bouts → N1 F1 collapses; metric averages per-epoch class F1, so marginal wins (0.697 vs ~0.65).

---

### B6. Context features vs CRF transitions
**A:** Context = smooth the *features* over neighbours. CRF = smooth the *labels* via A.  
**Follow-up (say the arithmetic cleanly):** Context alone gives **+0.038** on boosting (0.672 → 0.710). Transitions give **+0.243** on the per-epoch CRF (argmax 0.437 → marginal 0.680). Yet the contextual CRF only reaches **0.697**, so the gains **overlap** — both exploit the same neighbouring-epoch redundancy (same-stage curve). Joint ≪ sum of separate lifts.

---

### B7. What does α do?
**A:** At decode time only, shifts emission scores by `−α log(prior)` so rare classes are not drowned by path likelihood.  
**Follow-up:** Does not retrain W or A; free sweep on fitted models. Too large α (0.5–1.0) destroyed scores in early runs.

---

### B8. Where is the imputer / scaler fitted?
**A:** Inside `FoldPreprocessor.fit` on **training subjects of that fold only**. Transform applies those frozen parameters to val/test.  
**Follow-up — fit on all train.csv first:** Validation subjects influence medians, log scales, clusters, VIF drops, and StandardScaler → optimistic CV that will not match new people.

---

### B9. Why exclude System_Calibration_Code?
**A:** One code per subject = ID. Trees could map code→stage mix. Test carries unseen codes. Ablation shows no gain under subject folds.  
**Follow-up:** Including it under random-row CV falsely looks helpful (+0.019) — that is leakage, not signal.

---

### B10. Why not tune on the public leaderboard?
**A:** Only ~31% of test / ~8 of 28 subjects; noise ~±0.035. Chasing it overfits a tiny slice; private board suffers. Spec: select by CV rank.  
**Follow-up — your stack settings:** “CV tied (0.719 vs 0.720); I kept denser stage-1 for better OOF fidelity. The public board agreed as a tie-break inside its noise — I did not grid-search on Kaggle.”  
**Also:** CV–LB gap from 40 vs 50 training subjects and different people.

---

### B11. Linear emissions bottleneck
**A:** Plain CRF emission-argmax ~0.44 vs boosting ~0.67 — transitions help a lot, but linear w·x is weak.  
**Follow-up:** That motivates stacking: nonlinear stage-1 scores as CRF inputs while keeping an inspectable A and a CRF submission.

---

### B12. Nested / optimistic CV caveat
**A:** Picking hyperparameters on the same folds you report makes CV slightly optimistic. Nested CV would fix it; grids were flat enough that you accepted the bias and stated it.  
**Follow-up:** Stacked model used inner subject folds for stage-1 OOF so the *second* stage is not optimistically trained.

---

### B13. “Can you run the code in front of us?”
**A:** Yes — kernel open, data loaded. Live demos: cleaning report, contiguity check, section 9 queries.  
**Do not** offer to re-run tuning / nested stacked CV (order of an hour). Point at saved outputs / `%%time` walls instead.

### B14. How does generative AI provide feedback, and why is it sometimes unsatisfactory?
**A:** An LLM predicts *likely text*; it does not verify claims against your data or run your code.  
**In this project (examples):** Higuchi [1,2] upper bound wiped valid cells; unscaled stage-1 log-probabilities made L-BFGS fail (~0.10 Macro F1); a pgmpy sampler crash needed a real traceback. Each needed **running and reading outputs** to catch.

### B15. CRF theory (Z(x), discriminative vs HMM)
**A:** The partition function \(Z(x)\) sums the score of all label paths — \(5^T\) of them naively. The **forward algorithm** computes \(Z(x)\) (and marginals) in \(O(T\cdot K^2)\) with \(K=5\).  
A **CRF is discriminative**: it models \(P(y\mid x)\) directly. An **HMM is generative**: it models \(P(x,y)\) / \(P(x\mid y)\) and needs an emission distribution over features.

### B16. Why is emission argmax *lower* with context (0.386 vs 0.437)?
**A (honest):** Weights are trained **jointly** with \(A\), so emission-only decoding is a **diagnostic**, not a fair standalone classifier. Context features change the emission geometry; without \(A\) the argmax can look worse even when the full model is better. This is my reading of the numbers, not a separate ablation of “train without \(A\)”.

### B17. Variable elimination and d-separation
**Variable elimination:** Sum (or max) variables out one at a time, multiplying and caching factors; cost depends on **elimination order** (treewidth). Exact queries in the notebook use this family of algorithms.  
**D-separation:** A path is **blocked** by an observed middle node on a chain or fork, or by an **unobserved** collider; **observing** a collider (or its descendant) **opens** it (explaining-away at SleepEff).

### B18. Your `Assumptions` values (know cold)
| Quantity | Values (SD units of the real cohort, unless noted) |
|---|---|
| Age → N3 | Young **+0.6**, Older **−0.9** |
| Age → efficiency | Young **+0.3**, Older **−0.5** |
| Insomnia → efficiency / frag | **−1.0** / **+0.7** |
| Narcolepsy → REM latency (log-SD) / frag | **−1.5** / **+0.8** |
| Sleep-onset-REM \(P\) | Healthy/Insomnia **0.02**, Narcolepsy **0.50** |
| Priors | Age 30/40/30; Condition 55/35/10 |

Directions from cited papers; **magnitudes are yours**.

### B19. Speed-up helpers (`fit_crf_folds`, `score_crf_alphas`, `cv_from_crf_folds`, `TuningResult.cv_result`)
**A:** One CRF fit per fold (optionally threaded); α and argmax/Viterbi/marginal reuse that fit (decode only). Baseline tables reuse stored fold scores / OOF from `tune_epoch_model` — **no second round of fits**. Reusing fold fits **does not change the numbers**; it only removes duplicate work. Be ready to open each function and say what it returns.

---

# PART C — Network questions (Q3-style) + answers

Rubric killer: **limitation must be about YOUR network**, and never say it diagnoses.

---

### C1. Walk the three subgraphs
1. **Chain:** Condition → Fragmentation → CRFConf. Observing Frag blocks Condition–Conf path.  
2. **Fork:** REMLatency ← Condition → Fragmentation. Condition is common cause; conditioning on Condition blocks.  
3. **Immorality / collider:** Age → SleepEff ← Condition. Age and Condition independent a priori; **conditioning on SleepEff opens** dependence → explaining away.

**Follow-up (Q3 numbers):** Low efficiency → P(Insomnia)=**0.482**. Knowing patient is Older → **0.435** (age explains low efficiency). Young → **0.538** (condition must explain more).

---

### C2. Where do the tables come from?
**A:** Baselines (means/SDs of summaries) from **real OOF decoded** healthy nights. Age/condition **shifts** from `Assumptions` (literature *directions*, your *magnitudes*). Priors = assumed referral mix 55/35/10. Pseudocount 1. Only CRFConf|Frag from real data.  
**Follow-up — whose prior?** A hypothetical clinic’s referral mix you stated — not the general population, not the 98 volunteers.

---

### C3. What does the pseudocount do?
**A:** Adds 1 to every count cell before normalising → a Dirichlet-like prior; prevents zeros; pulls posteriors slightly toward uniform. Visible in every CPT.  
**Follow-up:** Larger pseudo → stronger prior, less data-driven tables.

---

### C4. Observational vs do()
**A:** Observing low SleepEff updates Condition. Intervening with `do(SleepEff=Low)` cuts Age/Condition → SleepEff edges, so Condition stays at prior.  
**Follow-up:** Using observational associations as treatment effects would be wrong — and you showed the numeric contrast in §10.

---

### C5. Why OOF hypnograms for summaries?
**A:** If the CRF saw the subject it summarises, confidence and architecture features are optimistically clean. OOF = same honesty as CV.

---

### C6. Limitation specific to YOUR work (practise this — prefer these over “correlation ≠ causation”)
Use any of: (a) synthetic referral on healthy baselines up to 20 h nights; (b) CRF smoothing → decoded Fragmentation understates true insomnia signature (flicker 5.5%→0.9%); (c) Q2 narcolepsy posterior rests on 10% prior + 50% SOREMP assumption; (d) rejected N3Share⟂Fragmentation → Q4 overstates insomnia when both are low/high; (e) another clinic’s mix shifts every posterior.
Pick one and expand:
- “I would **not** let this network choose medication or label someone narcoleptic. Disease CPTs are assumed SD shifts, not measured in patients.”  
- “The tables describe a **synthetic referral cohort** with my effect sizes on top of **healthy-volunteer** baselines — not a sleep-clinic population with apnoea, meds, and comorbid disease.”  
- “I would **not** put Q2’s ~53% narcolepsy posterior in front of a clinician as a risk score without saying the prior is 10% by assumption and REM-latency CPT magnitudes are mine.”  
- “Independence test rejected N3Share ⟂ Fragmentation — the graph is missing structure I would not hide.”  
- “CRF errors flow into Fragmentation and CRFConf; a fragmented wrong hypnogram looks like disease evidence.”

**Generic answers that score ≤1:** “Correlation is not causation.” / “More data needed.”

---

### C7. Discretisation choices
**A:** Tertiles for N3/Eff/Frag so healthy cohort is roughly balanced (convention, not clinical cut). REM cuts 15 min (SOREMP / ICSD) and 90 min (textbook). CRFConf at median.  
**Follow-up:** Tertiles discard magnitude within bins; a clinical threshold might differ — another reason this is triage framing only.

---

### C8. MAP vs marginals
**A:** MAP = single most probable joint assignment (Insomnia+Older). Marginals average over uncertainty; mode can be only slightly ahead (**0.350** vs 0.209). Prefer marginals for triage ranking.

---

# PART D — Likely “remove this line” drills (rapid fire)

Practise answering in one breath.

1. **`groups=df[SUBJECT_COL]` in StratifiedGroupKFold** → random/row folds; +0.05 fake F1 from person leakage.  
2. **`segment_ids` jump check** → windows/CRF cross epoch gaps.  
3. **`fillna(median_)` fitted on train fold only** → if global, leak; if dropna rows, break chains.  
4. **`decorrelate=True` for LR/CRF** → unstable weights, VIF hundreds.  
5. **`mode="marginal"`** → Viterbi; N1 dies; Macro drops.  
6. **`alpha * log_prior_`** → rare classes under-predicted under Macro F1.  
7. **OOF loop in `StackedStager.fit`** → stage 2 trains on in-sample probs; optimistic CV.  
8. **`scaler2_` on log-probs** → L-BFGS stuck; score collapses.  
9. **`all_possible_transitions=True`** → unseen transitions get −∞ / never used; brittle on rare jumps.  
10. **`pseudo=1` in CPT counting** → zero probabilities; brittle inference.  
11. **`model.do(["SleepEff"])` edges cut** → if you skip do and condition, you confuse association with intervention.  
12. **Exclude `CALIB_COL` from features** → if included, fingerprint; fails on new codes.

---

# PART E — One-minute product pitch (bonus)

**Constraint:** No medical/diagnostic claims. Non-technical. ~150–160 words spoken ≈ 60s. Practise with a timer.

### Script (≈60 seconds)

> **Problem (15s).** Overnight sleep labs are scarce and expensive. Clinics get home EEG referrals and must decide who needs a full lab night first — without a fast, consistent read of the night’s structure.
>
> **Solution (15s).** Our product turns a single-channel home recording into a clear overnight sleep map — wake, light, deep, REM — using a sequence model that respects how sleep actually progresses through the night, then summarises the night for triage questions.
>
> **Value (15s).** Unlike epoch-by-epoch apps that flicker between stages, we cut isolated mis-labels from about six percent of epochs to under one percent in validation, and we keep an inspectable transition layer so a clinical engineer can see *why* a stretch of REM was preferred.
>
> **Evidence & limits (10s).** On held-out people, macro F1 is 0.72. We do **not** diagnose disease; architecture summaries feed a separate triage aid whose disease tables are explicit assumptions, not patient outcomes.
>
> **Close (5s).** If you want home EEG triage that is accurate enough to prioritise scarce lab slots — and honest about what it cannot claim — that’s the product.

### Backup bullets if you blank
- Customers: sleep services / home-EEG programmes  
- Differentiator: sequence model + flicker reduction + inspectable A  
- Evidence: 0.720 CV (`inner_folds=3`, `stride=2`), flicker 5.5%→0.9%  
- Limit: not a diagnostic device; network uses assumed effect sizes  

---

# PART F — 30-minute rehearsal plan

1. **10 min — Code:** Pick three cells at random from A1–A13; for each say aim / why / remove-one-line / follow-up.  
2. **10 min — Concepts:** Drill B1, B2, B4, B5, B8 without notes.  
3. **5 min — Network:** Draw the 7-node graph from memory; explain Q3 explaining-away with numbers; state one *specific* limitation.  
4. **5 min — Pitch:** Record once on your phone; cut anything over 60s.

---

# PART G — Phrases that lose marks (avoid)

| Avoid | Say instead |
|---|---|
| “The network diagnoses narcolepsy.” | “It updates a *suspected pattern* under a stated referral prior for triage.” |
| “A is the probability of going N2→N3.” | “A is an unnormalised log-score; we compare its pattern to empirical log-probabilities.” |
| “We prevented all leakage.” | “Subject folds block route 1; we measured route 2 with the calibration ablation.” |
| “Correlation isn’t causation.” (alone) | Name *your* collider / assumed CPTs / healthy-only baselines. |
| Reading code aloud while scrolling | Name the mechanism, then point to the one line that implements it. |

---

# PART H — Quick graph to redraw from memory

```
Age ----→ N3Share
  \----→ SleepEff ←---- Condition ----→ REMLatency
                         |----→ Fragmentation ----→ CRFConf
```

- Collider at **SleepEff**  
- Chain through **Fragmentation**  
- Fork from **Condition** to REMLatency & Fragmentation  
- No Age → Condition edge (by design)

---

*Synced to ver 6_1 report text (stacked `alpha=0.0`, `c2=0.1`; plain CRF α=0.05; `STACK`: `inner_folds=3`, `stride=2`). Speak in your own words; do not read this file aloud in the interview.*

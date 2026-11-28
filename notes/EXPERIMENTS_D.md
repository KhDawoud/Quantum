# EXPERIMENTS_D: VQC experiments (Member D)

Order: experiment 3, then 1, then 2. Results live in `results/experiments/`, logs in `results/experiments/logs/`, figures in `figures/experiments/`. Index of files: `results/experiments/MANIFEST_D.md`. The model (`src/model_vqc.py`) is frozen: nothing is changed because of a score.

---

## Experiment 3: how the data enters the circuit (angle vs ZZ)

### Prediction (written 2026-11-26 22:42 +0200, before any run)
Written after the exam-0 diagnostic and after seeing the 25-exam main results.

> Angle will score higher than ZZ in balanced accuracy over the first 5 exams, by about 3 to 7 points (ZZ averages 61.4% on those exams, so I expect angle at roughly 64 to 68%). This is based on the exam-0 diagnostic only, where angle fit the study patients much better (0.718 against 0.604). I don't know why. The pair-angle check found that wrap-around is rare (5.7% of patients) and that ZZ is no jumpier than angle at the starting dials, so I don't expect the cause to be the pair angles. Candidate causes are a flat start to training, too few rounds, or limited working dials. With 5 exams and a spread of about 5 points, the difference may not be significant. I expect angle to stay below logistic regression. If angle is less than 2 points better than ZZ, or worse, I'll treat the exam-0 difference as noise.

### Setup
- **What changed:** the encoding only. ZZ (main run) was replaced by **angle encoding: one `RX(x_i)` rotation per qubit**, no pair terms (`make_model(encoding='angle')`).
- **What stayed the same:** 2 trainable layers, the same `PARAM_GRID` (lr {0.02, 0.05} x epochs {20, 40}, 4 combinations tuned per exam by 3-fold inner GridSearchCV on balanced accuracy), all 8 columns (8 qubits), the same first 5 exams (splits 0-4 of the 25, `n_splits_to_run=EXPERIMENT_EVAL_SPLITS`), seed 42, the shared cleaning step.
- **Baseline:** the first 5 rows of `results/vqc_zz_25.csv` (ZZ main run), read into memory, not re-run and not copied.
- Script: `src/run_exp_d.py` (`exp3`, then `exp3-report`). Quick check (1 exam, 2 settings) ran in a scratch folder, then deleted; its numbers were not used.
- Run: 2026-11-26 22:44 to 23:10 +0200 (26 min), nothing else running.

### Results (same 5 exams; mean +/- spread across exams)

| Metric | ZZ (main run, exams 0-4) | Angle (exp 3) | Difference (angle - ZZ) | p-value (Nadeau-Bengio, df = 4) | Verdict |
|---|---|---|---|---|---|
| Balanced accuracy | 61.4% +/- 2.8 | **70.0% +/- 4.0** | **+8.5 points** | **0.001** | significant difference found |
| Accuracy | 64.2% +/- 2.2 | 70.7% +/- 4.0 | +6.5 points | 0.029 | significant difference found |
| Macro F1 | 61.1% +/- 2.6 | 68.9% +/- 4.0 | +7.9 points | 0.003 | significant difference found |
| Train time per exam | 361 s (exams 0-4) | 304 s +/- 14 | about 16% faster | n/a | n/a |

Per exam (balanced accuracy) and the settings that won for angle:

| Exam | ZZ | Angle | Angle winning settings |
|---|---|---|---|
| 0 | 0.584 | 0.646 | epochs 20, lr 0.02 |
| 1 | 0.652 | 0.753 | epochs 20, lr 0.02 |
| 2 | 0.624 | 0.718 | epochs 20, lr 0.02 |
| 3 | 0.591 | 0.681 | epochs 20, lr 0.05 |
| 4 | 0.621 | 0.700 | epochs 20, lr 0.02 |

Angle beat ZZ in all 5 exams. For reference (not part of this experiment's design, no file saved): logistic regression on the same 5 exams averages 74.0%; angle is 4.0 points below it (p = 0.026, significant difference found).

Figure: `figures/experiments/exp3_vqc.png` (each exam as a dot, lines joining the same exam, mean +/- spread).

### Against my prediction
I predicted angle 3 to 7 points higher (64-68%), probably not significant, and still below logistic regression. Measured: +8.5 points (70.0%), significant even with only 5 exams, and still below logistic regression. So the direction and the "below logreg" part were right; the size was larger than predicted, and the difference was significant despite the low power of a 5-exam test (the gap was consistent in every exam, which is what makes the corrected test confident).

### What this means (2-3 sentences)
Changing only the way the data enters the circuit moved the VQC from about 61% to about 70% balanced accuracy on the same patients, so the ZZ encoding, not the trainable layers or the training settings, is the main reason the main-run VQC is weak. Angle encoding also chose the shortest training (20 rounds) in every exam, while ZZ's main run mostly chose 40 rounds. **Hypothesis, not measured:** the ZZ map's pair terms make the patient-to-state mapping harder for 2 layers with one readout qubit to untangle (the earlier check showed wrap-around past a full turn is rare, so it is probably not wrap-around itself); angle encoding keeps each column in its own qubit, which suits data where the columns act mostly separately, as the strong logistic regression result suggests.

### Honest limits
- 5 exams only; the p-value treats them with the Nadeau-Bengio correction but cannot remove the overlap between training sets entirely.
- The ZZ baseline was run earlier (main run) on the same machine; times are comparable but not run back to back.
- The model and the grid were fixed before this run; nothing was tuned because of these scores. The main table keeps ZZ as the planned VQC result.

---

## Experiment 1: number of measurements (columns = qubits)

### Prediction (written 2026-11-26 23:23 +0200, before any run)
Written after the exam-0 diagnostic and after seeing the 25-exam main results.

> I expect 4 and 6 columns to score about the same as 8 columns or slightly higher (roughly 61 to 67% balanced accuracy against 61.4% at 8), with the 4-column version the best of the three. I think the strongest few measurements carry most of the signal, and a smaller circuit should be easier for the VQC to train.

(Also written after experiment 3's result: angle 70.0% vs ZZ 61.4% on the same 5 exams.)

### Setup
- **What changed:** the number of columns, which also sets the number of qubits: 4 and 6 (`n_features=4` and `6`). The shared cleaning step ranks the columns by `f_classif` on each exam's study patients only and keeps the top 4 or 6.
- **What stayed the same:** ZZ encoding (as in the main run), 2 layers, the same `PARAM_GRID` (4 combinations tuned per exam), the same first 5 exams (`n_splits_to_run=EXPERIMENT_EVAL_SPLITS`), seed 42.
- **Baseline:** 8 columns = the first 5 rows of `results/vqc_zz_25.csv`, in memory.
- **Side effect to know about (measured from the code, `src/data.py` lines 207 and 235):** the kept columns come out in rank order (e.g. `plas, mass, age, insu`), not in the original order. So the ZZ neighbour pairs change too: at 4 columns the pairs are plas-mass, mass-age, age-insu, while the 8-column run pairs preg-plas, plas-pres, pres-skin, ... This experiment therefore changes the number of columns AND which columns are paired.
- Script: `src/run_exp_d.py` (`exp1 --q 4`, `exp1 --q 6`, `exp1-dials`, `exp1-report`). Quick checks in a scratch folder, deleted, numbers not used.
- Runs, one after the other, nothing else running: 4 columns 23:25-23:33, 6 columns 23:33-23:45 (2026-11-26 +0200).

### Live dials (quick gradient check, 2 layers, random dials uniform in [0, 2 pi), 20 random inputs x 5 draws)
| Qubits | Dials in total | Live dials (gradient not zero) | Layer 1 | Layer 2 |
|---|---|---|---|---|
| 4 | 24 | 12 | 10 | 2 |
| 6 | 36 | 20 | 16 | 4 |
| 8 | 48 | 28 | 22 | 6 |

Same numbers for ZZ and angle (the encoding does not change which dials can reach qubit 0's measurement). Matches the earlier check (12, 20, 28). So fewer columns also means fewer working dials. Not saved in a results file.

### Results (same 5 exams; mean +/- spread across exams)

| Columns | Balanced accuracy | Accuracy | Macro F1 | Time per exam |
|---|---|---|---|---|
| 4 | **64.6% +/- 3.3** | 66.7% +/- 3.1 | 64.0% +/- 3.1 | 88 s +/- 6 |
| 6 | 59.1% +/- 4.1 | 61.6% +/- 4.4 | 58.4% +/- 3.7 | 139 s +/- 7 |
| 8 (main run) | 61.4% +/- 2.8 | 64.2% +/- 2.2 | 61.1% +/- 2.6 | 361 s +/- 38 |

| Comparison (balanced accuracy) | Difference | p-value (Nadeau-Bengio, df = 4) | Verdict |
|---|---|---|---|
| 4 vs 8 columns | +3.1 points | 0.47 | no significant difference found |
| 6 vs 8 columns | -2.3 points | 0.56 | no significant difference found |
| 4 vs 6 columns | +5.5 points | 0.11 | no significant difference found |

(Accuracy and macro F1 give the same verdicts; full table in `results/experiments/exp1_vqc_comparison.csv`.)

Columns picked (rank order) and winning settings per exam:

| Exam | 4 columns | 4-col settings | 6 columns | 6-col settings |
|---|---|---|---|---|
| 0 | plas, mass, age, insu | 20 epochs, lr 0.05 | plas, mass, age, insu, preg, skin | 20, 0.02 |
| 1 | plas, mass, age, preg | 20, 0.02 | plas, mass, age, preg, skin, insu | 40, 0.05 |
| 2 | plas, mass, age, preg | 40, 0.05 | plas, mass, age, preg, pedi, skin | 40, 0.02 |
| 3 | plas, mass, insu, age | 20, 0.05 | plas, mass, insu, age, skin, preg | 20, 0.02 |
| 4 | plas, mass, age, skin | 40, 0.02 | plas, mass, age, skin, insu, preg | 20, 0.02 |

plas and mass are picked first in every exam; age is in the top 4 every time.

Figure: `figures/experiments/exp1_vqc.png` (each exam as a dot, lines joining the same exam, mean +/- spread).

### Against my prediction
I predicted 4 and 6 columns about the same as 8 or slightly higher (61-67%), with 4 the best. Measured: 4 columns was the best (64.6%), inside my range; 6 columns was lower than 8 (59.1%), below my range. None of the differences is significant: with 5 exams and spreads of 3-4 points the test has little power, so all I can say is "no significant difference found", not that they are equal.

### What this means (2-3 sentences)
Cutting to the 4 strongest columns did not hurt the ZZ VQC and may have helped a little, while it ran about 4 times faster (88 s against 361 s per exam), so most of what the VQC uses sits in a few columns (plas, mass, age). The 6-column result is lower than both, and the 5 exams cannot tell whether that is a real dip or noise (exam 2 at 52.2% pulls the mean down). **Hypothesis, not measured:** because the columns are re-ordered by rank, the ZZ pairs change with the column count, so this experiment cannot separate "fewer columns" from "different pairs"; and fewer columns also means fewer live dials (12, 20, 28), so a smaller circuit is not simply easier to train. All three are still well below the angle VQC (70.0%, experiment 3).

### Honest limits
- 5 exams only; low power.
- Column count, column pairing and live dials all change together; the experiment cannot tell which one matters.

---

## Experiment 2: number of training patients

### Prediction (written 2026-11-27 00:24 +0200, before any run)
Written after the exam-0 diagnostic and after seeing the 25-exam main results.

> I believe that as training patients increases the balanced accuracy will rise with it, with a statistically signifcant jump in accuracy from 30 to 200. This is because the smaller the sample size the less updates of the dials per round, so it'll be more undertrained.

(Also written after the results of experiments 3 and 1.)

### Setup
- **What changed:** the number of training patients: 30, 60, 120, 200, each drawn 10 times at random (stratified) from the training pool.
- **What stayed the same:** ZZ encoding, 2 layers, 8 columns (the main-run model, `make_model()` defaults), seed 42, the shared cleaning step (fitted on each draw's training patients only).
- **Test set:** one fixed 20% test set of 154 patients (`get_fixed_test_split`), the same for every size and draw. This experiment does **not** use the 5 exams.
- **Tuning: once, on the 614-patient pool** (everyone except the fixed test set), with the usual 4 combinations and 3-fold inner CV: winner **epochs 40, lr 0.05** (tuning took 297 s). Every size then used these settings (`fixed_params`), so tiny groups were not tuned on their own. This "tune on the larger pool" rule applies to every model in experiment 2, not only the VQC.
- **Training time** below is the final training only (no tuning), so it must not be compared with the main run's time per exam.
- No `compare_models()` across sizes: the sizes differ, so it does not apply.
- Script: `src/run_exp_d.py` (`exp2`, then `exp2-report`). Quick check (3 draws of 30, no tuning) in a scratch folder, deleted, numbers not used.
- Run: 2026-11-27 00:25 to 00:34 +0200 (9 min: tuning 4 min, the 40 trainings 5 min), one step at a time, nothing else running.

### Results (fixed 154-patient test set; mean +/- spread across 10 draws)

| Training patients | Balanced accuracy | Lowest to highest draw | Accuracy | Macro F1 | Training time (final fit only) |
|---|---|---|---|---|---|
| 30 | 54.5% +/- 3.7 | 50.1% to 59.8% | 56.2% +/- 4.3 | 53.5% +/- 3.9 | 2.1 s |
| 60 | 54.6% +/- 3.1 | 51.2% to 60.6% | 58.1% +/- 3.2 | 54.4% +/- 3.0 | 4.0 s |
| 120 | 57.5% +/- 5.0 | 47.4% to 64.1% | 60.1% +/- 4.3 | 57.1% +/- 4.9 | 8.2 s |
| 200 | **60.5% +/- 3.1** | 55.9% to 65.8% | 62.9% +/- 1.6 | 60.0% +/- 2.5 | 13.7 s |

Full table: `results/experiments/exp2_vqc_comparison.csv`. Figure: `figures/experiments/exp2_vqc.png` (each draw as a dot, mean +/- spread per size).

### Against my prediction
I predicted balanced accuracy would rise with more training patients, with a statistically significant jump from 30 to 200. Measured: it rose from 54.5% (30) to 60.5% (200), about +6 points, flat between 30 and 60 and then climbing. The "statistically significant" part was **not tested**: the agreed method (`compare_models`) does not compare different sizes, and no other test was run. Descriptively, the 200-patient draws are mostly above the 30-patient draws (only 2 of the 30-patient draws, at 59.8%, reach the 200-patient average area), but that is a description, not a test.

### What this means (2-3 sentences)
More training patients helped the ZZ VQC: about +6 points of balanced accuracy from 30 to 200, with no gain between 30 and 60 and most of the gain after 120. At 30 and 60 patients the VQC is only 4-5 points above chance (50%), and the spread across draws (3-5 points) is about as large as the step between neighbouring sizes, so single draws are noisy. **Hypothesis, measured in part:** with mini-batches of 32 and 40 rounds, 30 patients give 1 dial update per round (40 in total) while 200 give 7 per round (280 in total), which is a fact from the code; whether the extra updates or the extra patients cause the gain was not separated (the user's prediction proposed the updates).

### Honest limits
- One fixed test set of 154 patients; a different test set could shift every number.
- Size and number of dial updates change together (see above).
- The settings were tuned on 614 patients, then used for groups of 30-200; settings that suit 614 patients may not suit 30.

"On balanced accuracy over 25 exams, the planned ZZ VQC scored 63.1%, 11.1 points below logistic regression (74.2%, p = 0.0002). Switching the circuit's encoding to simple angle encoding, a variant we added after experiment 3, raised the VQC to 70.6%, still 3.6 points below logistic regression (p = 0.011)."

Two honest caveats to include:

The VQC was tuned over 4 combinations of settings, and the other models over up to 8, so it was tuned somewhat less.
The comparison covers this one dataset and these settings. It doesn't show that quantum models are generally worse.
---

## Experiment 5: curved-data control (make_moons, ARTIFICIAL data, 2 qubits)

### Prediction (written 2026-11-28 13:39 +0200, before any run)
Written after experiments 1 to 3, the 25-exam main results, and after seeing the saved moons results of the other models.

> Both VQCs will score between about 80 and 93%. I expect the ZZ VQC to be at or slightly above the angle VQC, because its pair gate adds a product term that helps with curves, and both to stay below the ZZ kernel (93.9%) and the RBF SVM (96.1%). If either VQC scores at or below logistic regression (85.7%), I'll conclude the VQC struggles even on clearly curved data.

### Setup
- **What changed:** the data. Pima was replaced by the **artificial** two-moons data, `make_moons(n_samples=768, noise=0.2, random_state=42)` from `make_moons_dataset()` in `src/experiment_qkernel.py` (384 + 384 points, 2 columns, so 2 qubits). Floor: 50%.
- **What stayed the same:** the VQC (`src/model_vqc.py`, unchanged), 2 layers, the usual `PARAM_GRID` (lr {0.02, 0.05} x epochs {20, 40}, 4 combinations tuned per exam), seed 42, and exactly the same `evaluate()` arguments as the saved moons results of the other models (`n_features=2`, `zero_as_missing_cols=()`, `n_splits_to_run=EXPERIMENT_EVAL_SPLITS`), so the 5 exams (614-615 training / 153-154 test points) match the saved files.
- **Baselines:** the saved files `results/exp5_logreg_moons.csv`, `results/exp5_rbf_svm_moons.csv`, `results/exp5_qkernel_angle_moons.csv`, `results/exp5_qkernel_moons.csv` (not re-run).
- Script: `src/run_exp_d.py` (`exp5-vqc --enc zz`, `exp5-vqc --enc angle`, `exp5-vqc-report`). Quick checks (1 exam, 2 settings) in a scratch folder, deleted, numbers not used.
- Runs, one after the other, nothing else running: ZZ 13:42-13:46, angle 13:46-13:50 (2026-11-28 +0200).

### Results (ARTIFICIAL moons data, same 5 exams; mean +/- spread across exams)

| Model | Balanced accuracy | Gap to logistic regression | Above the 50% floor | Time per exam |
|---|---|---|---|---|
| Logistic regression | 85.66% +/- 3.35 | 0 | +35.7 points | 0.18 s |
| RBF SVM | 96.10% +/- 1.71 | +10.43 | +46.1 points | 0.16 s |
| Quantum kernel, angle | 86.44% +/- 2.60 | +0.78 | +36.4 points | 0.31 s |
| Quantum kernel, ZZ | 93.88% +/- 1.74 | +8.21 | +43.9 points | 0.34 s |
| **VQC, angle** | **82.80% +/- 2.83** | **-2.86** | +32.8 points | 50.3 s |
| **VQC, ZZ** | **74.09% +/- 4.46** | **-11.58** | +24.1 points | 53.1 s |

| Comparison (balanced accuracy, compare_models, df = 4) | Difference | p-value | Verdict |
|---|---|---|---|
| VQC ZZ vs logistic regression | -11.58 points | 0.0125 | significant difference found |
| VQC angle vs logistic regression | -2.86 points | 0.0224 | significant difference found |
| VQC ZZ vs kernel ZZ | -19.79 points | 0.0007 | significant difference found |
| VQC angle vs kernel angle | -3.64 points | 0.0018 | significant difference found |
| VQC ZZ vs VQC angle | -8.71 points | 0.0125 | significant difference found |

Full table: `results/experiments/exp5_vqc_comparison.csv`. With only 5 exams these tests have little power; these gaps were still consistent enough across the 5 exams to come out significant.

Per exam (balanced accuracy) and winning settings:

| Exam | VQC angle | Angle settings | VQC ZZ | ZZ settings |
|---|---|---|---|---|
| 0 | 0.844 | 40 epochs, lr 0.05 | 0.727 | 20, 0.05 |
| 1 | 0.805 | 40, 0.05 | 0.747 | 40, 0.05 |
| 2 | 0.844 | 20, 0.02 | 0.747 | 20, 0.05 |
| 3 | 0.856 | 20, 0.02 | 0.804 | 40, 0.05 |
| 4 | 0.791 | 20, 0.05 | 0.680 | 20, 0.05 |

Figure: `figures/experiments/exp5_vqc.png` (all six models, mean +/- spread, each exam as a dot, dotted line at 50%).

### Against my prediction
I predicted both VQCs between about 80 and 93%, ZZ at or slightly above angle, both below the ZZ kernel and the RBF SVM, and said that a VQC at or below logistic regression (85.7%) would mean the VQC struggles even on clearly curved data. Measured: angle 82.8% (inside the range), ZZ 74.1% (below the range), **ZZ well below angle** (the opposite of my prediction), both below the two kernels and the RBF SVM (as predicted), and **both below logistic regression**, significantly. By my own rule, the VQC struggles even on clearly curved data.

### What this means (2-3 sentences)
On artificial data with an obvious curved boundary, both VQCs learned a lot (24-33 points above the 50% floor) but scored significantly below a straight-line logistic regression, while the quantum kernel with the same ZZ map reached 93.9%. So the ZZ feature map itself can describe the curve (the kernel shows it), and the weak part is the trained VQC on top of it, and ZZ again does worse than angle in the VQC, as on Pima (experiment 3). **Hypotheses, not measured:** with 2 qubits the VQC has very few working dials (only 12 live dials were found at 4 qubits; the 2-qubit count was not checked) and a single readout qubit, and training with 20-40 rounds of Adam may stop in a poor spot, so the VQC cannot shape a curved boundary that the kernel (which fits an SVM on all pairwise similarities) finds directly.

### Honest limits
- Artificial data, 5 exams only.
- The VQC training time (about 50 s per exam) is not comparable in kind with the kernels' (under 0.4 s); both include tuning.
- The live-dial count at 2 qubits was not measured.

## Experiment 6 (added after seeing results): circuit structure vs training, moons control (ARTIFICIAL data)

Question: on the moons control, is the ZZ VQC below logistic regression because of the circuit's structure or because of its training? One change at a time against the saved experiment 5 ZZ VQC (`results/experiments/exp5_vqc_zz_moons768_5ex.csv`, 74.1%, first 5 exams). Run A adds one trainable final rotation on the readout qubit (usual settings grid). Run B keeps the circuit and trains longer (100 or 200 rounds).

### Prediction for run A (extra final rotation)
Recorded here 2026-11-28 16:59 +0200. I gave this prediction to Claude Code after run A's result had already been shown to me. I say I wrote it earlier elsewhere; that earlier record is **unverified**.

> I expected the ZZ VQC with the extra final rotation to score higher in balanced accuracy than the saved ZZ VQC on moons (74.1%, first 5 exams). My reasoning: the extra rotation adds trainable dials that can affect the reading, so the circuit can fit more.

### Prediction for run B (longer training)
Recorded here 2026-11-28 16:59 +0200. Given to Claude Code while run B was still running, **before its result was seen**.

> I expect longer training (100 or 200 rounds) to raise the ZZ VQC's balanced accuracy on moons above 74.1% (first 5 exams). Reason (hypothesis): on Pima the ZZ VQC mostly chose the longer setting (40 rounds) and underfitted even its own training patients, so it may be stopping too early.

Note: the claim "on Pima the ZZ VQC mostly chose 40 rounds" was checked on 2026-11-28 by re-counting `results/vqc_zz_25.csv`: 40 rounds won in 17 of 25 exams (20 rounds in 8).

### Setup
- **Label:** the whole experiment was **added after seeing results** (after experiment 5). The main 25-exam table is unchanged.
- **What changed (one change per run):**
  - **Run A:** `final_rotation=True`: one extra trainable `qml.Rot` (3 angles) on the readout qubit (wire 0), after the StronglyEntanglingLayers and before measuring `<Z0>`. The 3 angles start at normal(0, 0.1), drawn after the main weights, and are trained by the same Adam optimiser. Usual `PARAM_GRID` (lr {0.02, 0.05} x epochs {20, 40}).
  - **Run B:** circuit unchanged (`final_rotation=False`), longer training: grid lr {0.02, 0.05} x epochs {100, 200} (4 combinations).
- **What stayed the same:** ZZ encoding, 2 layers, 2 qubits, seed 42, the same artificial moons data (`make_moons_dataset()`, 768 points) and exactly the same `evaluate()` arguments as experiment 5 (`n_features=2`, `zero_as_missing_cols=()`, `n_splits_to_run=EXPERIMENT_EVAL_SPLITS`), so the same 5 exams (614-615 training / 153-154 test points) and 4 combinations tuned per exam by 3-fold inner GridSearchCV.
- **Default model unchanged:** with `final_rotation=False` the VQC gives bit-identical weights, predictions and loss to the code before the option existed (tests in `tests/test_vqc.py`). A rerun of the default ZZ VQC on moons exam 0 (scratch folder, deleted) matched exam 0 of the saved experiment 5 file exactly (balanced accuracy 0.7273, settings 20 epochs, lr 0.05).
- **Baselines (saved files, not re-run):** `results/experiments/exp5_vqc_zz_moons768_5ex.csv` (experiment 5 ZZ VQC) and `results/exp5_logreg_moons.csv` (logistic regression).
- **Script:** `src/run_exp_d.py` (`exp6 --run A`, `exp6 --run B`, `exp6-report`), code at commit `f9cc8ea`.
- **Runs** (from `results/experiments/logs/`), one at a time, nothing else running, 2026-11-28 +0200: A 16:46-16:51, B 16:51-17:11.

### Results (ARTIFICIAL moons data, same 5 exams; mean +/- spread across exams)

| Model | Balanced accuracy | Gap to exp 5 ZZ VQC | Gap to logistic regression | Time per exam | Settings chosen |
|---|---|---|---|---|---|
| Logistic regression (saved) | 85.66% +/- 3.35 | +11.58 | 0 | 0.2 s | - |
| Experiment 5 ZZ VQC (saved) | 74.09% +/- 4.46 | 0 | -11.58 | 53.1 s | 20 epochs x3, 40 x2 |
| **A: + final rotation** | **81.25% +/- 1.88** | **+7.16** | **-4.42** | 59.0 s | 20 epochs x4, 40 x1 |
| **B: longer training** | **72.53% +/- 5.75** | **-1.55** | **-13.13** | 238.4 s | 200 epochs x3, 100 x2 |

| Comparison (balanced accuracy, compare_models, df = 4) | Difference | p-value | Verdict (as returned) |
|---|---|---|---|
| A vs experiment 5 ZZ VQC | +7.16 points | 0.0451 | significant difference found (p < 0.05) |
| A vs logistic regression | -4.42 points | 0.1132 | no significant difference found |
| B vs experiment 5 ZZ VQC | -1.55 points | 0.3197 | no significant difference found |
| B vs logistic regression | -13.13 points | 0.0087 | significant difference found (p < 0.05) |

Full table: `results/experiments/exp6_vqc_comparison.csv` (recomputed with `compare_models()` from the saved CSVs; identical). A's p = 0.045 is **borderline** with only 5 exams: it sits just under 0.05, and these tests have little power.

Per exam (balanced accuracy) and winning settings:

| Exam | Exp 5 ZZ VQC | A: final rotation | A settings | B: longer training | B settings |
|---|---|---|---|---|---|
| 0 | 0.727 | 0.812 | 20 epochs, lr 0.05 | 0.721 | 200, 0.02 |
| 1 | 0.747 | 0.805 | 20, 0.02 | 0.701 | 100, 0.05 |
| 2 | 0.747 | 0.792 | 20, 0.05 | 0.740 | 100, 0.05 |
| 3 | 0.804 | 0.843 | 20, 0.05 | 0.811 | 200, 0.02 |
| 4 | 0.680 | 0.810 | 40, 0.02 | 0.654 | 200, 0.05 |

Underfitting check, exam 0 only: the winning model was refitted on its 614 training points (same pipeline and seed; each refit reproduced the saved test score exactly) and scored on those same training points.

| Model (exam 0 settings) | Balanced accuracy on its own training points | On test points |
|---|---|---|
| Experiment 5 ZZ VQC (20 epochs, lr 0.05) | 0.7508 | 0.7273 |
| A: final rotation (20 epochs, lr 0.05) | 0.8127 | 0.8117 |
| B: longer training (200 epochs, lr 0.02) | 0.7459 | 0.7208 |

No figure was made for this experiment.

### Against my predictions
- **Run A** (recorded 2026-11-28 16:59 +0200; given after run A's result had already been shown, earlier record unverified): "I expected the ZZ VQC with the extra final rotation to score higher in balanced accuracy than the saved ZZ VQC on moons (74.1%, first 5 exams)." **Held:** A scored 81.25%, +7.16 points, significant difference found (p = 0.0451, borderline). Because this prediction was given after the result was seen, it is not a test of the prediction.
- **Run B** (recorded 2026-11-28 16:59 +0200; given while run B was running, before its result was seen): "I expect longer training (100 or 200 rounds) to raise the ZZ VQC's balanced accuracy on moons above 74.1% (first 5 exams)." **Did not hold:** B scored 72.53%, -1.55 points, no significant difference found (p = 0.3197). Exam 0's training-point score did not rise either (0.7459 at 200 epochs against 0.7508 at 20).

### What this means (2-3 sentences)
On the moons data, adding one trainable rotation before the reading raised the ZZ VQC by about 7 points (borderline significant), while training 5 to 10 times longer did not raise it and did not raise its score on its own training points; all three models score about the same on training and test points, so they underfit rather than overfit. **Hypothesis, not shown:** the limit is the circuit, specifically the direction in which qubit 0 is read, not the number of training rounds. Run A also adds 3 trainable dials, so "more dials" and "a better reading direction" were not separated by this experiment, and with A still 4.42 points below logistic regression (no significant difference found, 5 exams) it does not show that the VQC has caught up.

### Honest limits
- Added after seeing results; the run A prediction was given after its result was shown.
- Artificial data, 2 qubits, 5 exams only, so low power; A's p = 0.045 is borderline. **Not shown for Pima** (8 qubits, real data).
- Run A changes two things at once: the reading direction and the number of dials (+3). They were not separated.
- The underfitting check is exam 0 only.
- Run B uses a different settings grid (epochs {100, 200}) from experiment 5 (epochs {20, 40}); the learning rates are the same.
- Only the ZZ encoding was run; the angle versions were not run.


Prediction for run C (written 2026-11-28 17:48 +0200, before run C). Written after the 25-exam main results, experiments 1, 2, 3 and 5, experiment 6 runs A and B, and after seeing the live-dial counts for run C's circuit (28 → 38 of 48 at 8 qubits).

I expect the ZZ VQC with chain wiring (cable_ranges=[1, 1]) to score significantly higher in balanced accuracy than the main ZZ VQC on the same 5 Pima exams (61.4%), meaning compare_models gives p < 0.05, with a gain of about 9 points, to about 70%. I expect it to stay below logistic regression (74.0% on the same 5 exams).

Reason (hypothesis): on the moons data, adding a rotation at the reading qubit (run A) raised the ZZ VQC by about 7 points, while training longer (run B) did not. That suggests the circuit limits it more than the training does. Run C lets 10 more dials affect the reading.
### Run C setup
- **Label:** part of experiment 6, **added after seeing results**. The main 25-exam table is unchanged.
- **Question:** on Pima, does rewiring the second trainable layer so that more dials can affect the reading help the ZZ VQC? One change only.
- **What changed:** `cable_ranges=[1, 1]`, passed as the `ranges` argument of `qml.StronglyEntanglingLayers`. The default for 8 qubits and 2 layers is ranges (1, 2): layer 2 links each qubit to the one two places further on (CNOT i -> i+2). With (1, 1), layer 2 uses the same chain as layer 1 (CNOT i -> i+1, and 7 -> 0).
- **What stayed the same:** Pima, ZZ encoding, all 8 columns (8 qubits, original column order), 2 layers, reading qubit 0, the usual `PARAM_GRID` (lr {0.02, 0.05} x epochs {20, 40}, 4 combinations tuned per exam by 3-fold inner GridSearchCV), seed 42, first 5 exams (`n_splits_to_run=EXPERIMENT_EVAL_SPLITS`), and every other `evaluate()` argument as in the main run.
- **Default model unchanged:** with `cable_ranges=None` the VQC gives bit-identical weights, predictions and loss to the earlier code, for both encodings (tests in `tests/test_vqc.py`).
- **Live dials** (printed check, not saved as a result; same gradient check and random draws as experiment 1; ZZ and angle gave the same counts):

| Ranges (8 qubits, 2 layers) | Live dials (of 48) | Layer 1 (of 24) | Layer 2 (of 24) |
|---|---|---|---|
| Default (1, 2), main run | 28 | 22 | 6 |
| (1, 1), run C | 38 | 24 | 14 |

- **Baselines (saved files, not re-run):** the first 5 rows of `results/vqc_zz_25.csv` (main ZZ VQC) and of `results/logreg.csv` (logistic regression); split ids 0-4 and training/test sizes match run C.
- **Script:** `src/run_exp_d.py` (`exp6c`, `exp6c-report`), code at commit `fffdc45`. A 1-exam quick check ran in a scratch folder first, was deleted, and its numbers were not used.
- **Run:** one at a time, nothing else running, 2026-11-28 17:54-18:21 +0200 (from `results/experiments/logs/exp6_pima_ranges11.txt`), inside the 60-minute cut-off. The prediction above was committed (`3150f00`, 17:49:59) before the run started.

### Run C results (Pima, same 5 exams; mean +/- spread across exams)

| Model | Balanced accuracy | Accuracy | Time per exam |
|---|---|---|---|
| Logistic regression (first 5 exams) | 74.00% +/- 3.83 | 74.60% | 0.2 s |
| Main ZZ VQC (first 5 exams) | 61.43% +/- 2.76 | 64.19% | 360.6 s |
| **Run C: chain wiring (1, 1)** | **60.46% +/- 4.68** | 62.24% | 325.3 s |

| Comparison (balanced accuracy, compare_models, df = 4) | Difference | p-value | Verdict (as returned) |
|---|---|---|---|
| Run C vs main ZZ VQC | -0.97 points | 0.8505 | no significant difference found |
| Run C vs logistic regression | -13.54 points | 0.0593 | no significant difference found |

Full table: `results/experiments/exp6_pima_ranges11_comparison.csv` (recomputed from the saved CSVs; identical). With only 5 exams these tests have little power: run C is 13.5 points below logistic regression, but p = 0.059 is just above 0.05.

Per exam (balanced accuracy) and winning settings:

| Exam | Main ZZ VQC | Main settings | Run C | Run C settings | Run C time |
|---|---|---|---|---|---|
| 0 | 0.584 | 20 epochs, lr 0.02 | 0.626 | 40, 0.05 | 282 s |
| 1 | 0.652 | 40, 0.02 | 0.558 | 20, 0.02 | 329 s |
| 2 | 0.624 | 20, 0.02 | 0.591 | 20, 0.02 | 258 s |
| 3 | 0.591 | 40, 0.02 | 0.675 | 20, 0.02 | 331 s |
| 4 | 0.621 | 40, 0.02 | 0.574 | 20, 0.02 | 426 s |

Run C was higher in 2 exams and lower in 3.

Underfitting check, exam 0 only: run C's winning model was rebuilt on its 614 training patients (same pipeline and seed; the rebuilt model's test score matched the saved one exactly, 0.6256) and scored on those same patients.

| Model (exam 0 settings) | Balanced accuracy on its own training patients | On test patients |
|---|---|---|
| Main ZZ VQC (20 epochs, lr 0.02; from the earlier diagnostic in `notes/DESIGN_D.md`) | 0.604 | 0.584 |
| Run C (40 epochs, lr 0.05) | 0.6433 | 0.6256 |

No figure was made for run C.

### Run C against my prediction
Prediction (written 2026-11-28 17:48 +0200, before run C): "I expect the ZZ VQC with chain wiring (cable_ranges=[1, 1]) to score significantly higher in balanced accuracy than the main ZZ VQC on the same 5 Pima exams (61.4%), meaning compare_models gives p < 0.05, with a gain of about 9 points, to about 70%. I expect it to stay below logistic regression (74.0% on the same 5 exams)."
- **Did not hold:** run C scored 60.46%, -0.97 points against the main ZZ VQC, no significant difference found (p = 0.8505), not the predicted gain of about 9 points.
- **Below logistic regression, as predicted:** 13.54 points below, but with 5 exams the difference is not significant (p = 0.0593).

### Run C: what this means (2-3 sentences)
On Pima, letting 38 instead of 28 dials affect the reading did not raise the ZZ VQC: run C and the main ZZ VQC are within about 1 point (no significant difference found), and on exam 0 run C still scores about the same on its own training patients as on test patients (0.643 and 0.626), so it still underfits. **Hypotheses, not shown:** a dial that *can* affect the reading is not necessarily one that training uses well, which also fits experiment 1 (4 qubits, 12 live dials, scored no lower than 8 qubits with 28); and run A's gain on moons may come from changing the reading itself (a rotation just before the measurement) rather than from how many dials reach it, but run A was on artificial 2-qubit data and changed the reading and the dial count together, so runs A and C do not test the same thing.

### Run C: honest limits
- Added after seeing results (experiment 6 runs A and B, and the live-dial counts).
- 5 exams only, so low power: a real difference of a few points could come out as "no significant difference found".
- The live-dial count only says a dial can affect the reading, not that it helps the score.
- The underfitting check is exam 0 only, and run C and the main run chose different settings on exam 0 (40 epochs, lr 0.05 against 20 epochs, lr 0.02).
- Only the ZZ encoding and the (1, 1) wiring were run; reading a different qubit (for example qubit 7) was checked for live dials only and not run.

Prediction for run D (written 2026-11-28 18:58 +0200, before run D). Written after the 25-exam main results, experiments 1, 2, 3 and 5, and experiment 6 runs A, B and C (run C: chain wiring on Pima, 60.5%, no significant difference found from the main ZZ VQC).

I expect the ZZ VQC with one extra trainable rotation on qubit 0 before the reading (final_rotation=True, default wiring) to score significantly higher in balanced accuracy than the main ZZ VQC on the same 5 Pima exams (61.4%), meaning compare_models gives p < 0.05, with a gain of about 9 points, to about 70%. I expect it to stay below logistic regression (74.0% on the same 5 exams).

Reason (hypothesis): run C let 10 more dials affect the reading and did not help, so the number of active dials does not seem to be the limit. On moons, run A added a rotation on the reading qubit itself and raised the ZZ VQC by about 7 points. So I think the gain comes from the extra rotation on qubit 0 changing how the answer is read out, not from extra active dials.
### Run D setup
- **Label:** part of experiment 6, **added after seeing results** (including run C). The main 25-exam table is unchanged.
- **Question:** on Pima, does one extra trainable rotation on the reading qubit, the change that helped on moons in run A, help the ZZ VQC? One change only.
- **What changed:** `final_rotation=True`: one extra trainable `qml.Rot` (3 angles) on qubit 0, after the StronglyEntanglingLayers and just before measuring `<Z0>`, trained with the main weights by the same Adam optimiser (start values normal(0, 0.1), drawn after the main weights).
- **What stayed the same:** Pima, ZZ encoding, all 8 columns (8 qubits), 2 layers, **default wiring** (`cable_ranges=None`, ranges (1, 2), not run C's chain), reading qubit 0, the usual `PARAM_GRID` (lr {0.02, 0.05} x epochs {20, 40}, 4 combinations tuned per exam by 3-fold inner GridSearchCV), seed 42, first 5 exams (`n_splits_to_run=EXPERIMENT_EVAL_SPLITS`), and every other `evaluate()` argument as in the main run. No model code was changed for this run (`final_rotation` already existed and was tested).
- **Baselines (saved files, not re-run):** the first 5 rows of `results/vqc_zz_25.csv` (main ZZ VQC) and of `results/logreg.csv` (logistic regression); split ids 0-4 and training/test sizes match run D.
- **Script:** `src/run_exp_d.py` (`exp6d`, `exp6d-report`), code at commit `86f650b`. A 1-exam quick check ran in a scratch folder first, was deleted, and its numbers were not used.
- **Run:** one at a time, nothing else running from this project, 2026-11-28 19:02-19:43 +0200 (from `results/experiments/logs/exp6_pima_finalrot.txt`), inside the 60-minute cut-off. The prediction above was committed (`2666c9b`, 18:59:29) before the run started; the log records its timestamp.

### Run D results (Pima, same 5 exams; mean +/- spread across exams)

| Model | Balanced accuracy | Accuracy | Time per exam |
|---|---|---|---|
| Logistic regression (first 5 exams) | 74.00% +/- 3.83 | 74.60% | 0.2 s |
| Main ZZ VQC (first 5 exams) | 61.43% +/- 2.76 | 64.19% | 360.6 s |
| Run C: chain wiring (for reference) | 60.46% +/- 4.68 | 62.24% | 325.3 s |
| **Run D: final rotation** | **62.03% +/- 5.58** | 64.20% | 487.0 s +/- 199.3 |

| Comparison (balanced accuracy, compare_models, df = 4) | Difference | p-value | Verdict (as returned) |
|---|---|---|---|
| Run D vs main ZZ VQC | +0.60 points | 0.9178 | no significant difference found |
| Run D vs logistic regression | -11.97 points | 0.1213 | no significant difference found |

Full table: `results/experiments/exp6_pima_finalrot_comparison.csv` (recomputed from the saved CSVs; identical). With only 5 exams these tests have little power.

Per exam (balanced accuracy) and winning settings:

| Exam | Main ZZ VQC | Run D | Run D settings | Run D time |
|---|---|---|---|---|
| 0 | 0.584 | 0.663 | 40 epochs, lr 0.05 | 318 s |
| 1 | 0.652 | 0.525 | 40, 0.02 | 736 s |
| 2 | 0.624 | 0.641 | 40, 0.02 | 662 s |
| 3 | 0.591 | 0.654 | 40, 0.02 | 311 s |
| 4 | 0.621 | 0.618 | 40, 0.02 | 408 s |

Run D was higher in 3 exams and lower in 2 (exam 1 by about 13 points), and chose 40 rounds in all 5 exams.

Underfitting check, exam 0 only: run D's winning model was rebuilt on its 614 training patients (same pipeline and seed; the rebuilt model's test score matched the saved one exactly, 0.6633) and scored on those same patients.

| Model (exam 0 settings) | Balanced accuracy on its own training patients | On test patients |
|---|---|---|
| Main ZZ VQC (20 epochs, lr 0.02; from the earlier diagnostic in `notes/DESIGN_D.md`) | 0.604 | 0.584 |
| Run D (40 epochs, lr 0.05) | 0.6605 | 0.6633 |

No figure was made for run D.

### Run D against my prediction
Prediction (written 2026-11-28 18:58 +0200, before run D): "I expect the ZZ VQC with one extra trainable rotation on qubit 0 before the reading (final_rotation=True, default wiring) to score significantly higher in balanced accuracy than the main ZZ VQC on the same 5 Pima exams (61.4%), meaning compare_models gives p < 0.05, with a gain of about 9 points, to about 70%. I expect it to stay below logistic regression (74.0% on the same 5 exams)."
- **Did not hold:** run D scored 62.03%, +0.60 points against the main ZZ VQC, no significant difference found (p = 0.9178), not the predicted gain of about 9 points.
- **Below logistic regression, as predicted:** 11.97 points below, but with 5 exams the difference is not significant (p = 0.1213).

### Run D: what this means (2-3 sentences)
On Pima, the extra rotation on the reading qubit did not raise the ZZ VQC: run D and the main ZZ VQC are within about 1 point (no significant difference found), as was run C, and on exam 0 run D scores about the same on its own training patients as on test patients (0.661 and 0.663), so it still underfits. So neither run C (more dials reaching the reading) nor run D (a change to the reading itself) reproduced run A's gain from the moons data on Pima. **Hypothesis, not shown:** on Pima the limit may be how well the ZZ encoding separates the patients rather than how the answer is read out, which would fit experiment 3 (the angle encoding reached about 70% with the same trainable layers), but none of these runs tests that directly.

### Run D: honest limits
- Added after seeing results (experiment 6 runs A, B and C); this is the fourth follow-up run after the main results, and with 5 exams any single follow-up could come out positive or negative by chance.
- 5 exams only, so low power: a real difference of a few points could come out as "no significant difference found".
- Training time varied a lot between exams (311 to 736 s; exams 1 and 2 took about twice as long as the others). The cause is **unverified** (possibly other activity on the laptop during those exams), so run D's time per exam is a noisy measurement.
- The underfitting check is exam 0 only, and run D and the main run chose different settings on exam 0 (40 epochs, lr 0.05 against 20 epochs, lr 0.02).
- Only the ZZ encoding was run with the final rotation on Pima.

Prediction for experiment 4 (19:59, after seeing the live-dial counts at 1 and 3 layers (14, 28, 51), before any depth run; after seeing the main results and experiment 6).
I expect neither 1 nor 3 layers to change the ZZ VQC's balanced accuracy on Pima by 4 points or more from 2 layers (61.4%, first 5 exams); within 3 points means no clear change.

1 layer (14 live dials): about the same as 2 layers or slightly lower.
3 layers (51 live dials): about the same on test patients, but possibly a higher score on its own training patients for exam 0, since the earlier 20-patient check showed deeper circuits fit training data better.

Reason (hypothesis): run C added live dials (28 to 38) with no effect, and run D's readout rotation also had none, while changing the encoding did (experiment 3). So I think the ZZ encoding is the main limit on Pima, not the depth. Note: in PennyLane's default, going to 3 layers also adds a new cable pattern (spacing 3), so this experiment changes depth and wiring together. If 3 layers rises by 4 points or more, I'll conclude depth (or the wiring that comes with it) was also a limit.
### Experiment 4 setup (circuit depth)
- **Label:** experiment 4 was planned as a spare in `PROJECT_CONTEXT.md` ("Circuit Depth: VQC with 1, 2, 3 layers") and was **run after seeing results** (the main results and experiments 1, 2, 3, 5 and 6). The main 25-exam table is unchanged.
- **What changed:** the number of trainable layers, `n_layers` 2 -> 1 and 2 -> 3. PennyLane's default wiring changes with depth (CNOT spacing (1) at 1 layer, (1, 2) at 2 layers, (1, 2, 3) at 3 layers), so going to 3 layers adds a layer and a new wiring pattern together.
- **What stayed the same:** Pima, ZZ encoding, all 8 columns (8 qubits), `final_rotation` off, `cable_ranges` default, reading qubit 0, the usual `PARAM_GRID` (lr {0.02, 0.05} x epochs {20, 40}, 4 combinations tuned per exam by 3-fold inner GridSearchCV), seed 42, first 5 exams (`n_splits_to_run=EXPERIMENT_EVAL_SPLITS`), and every other `evaluate()` argument as in the main run. No model code was changed (`n_layers` already existed).
- **Live dials** (printed check before the runs, not saved as a result; same gradient check as experiment 1, 8 qubits; ZZ and angle gave the same counts):

| Layers | Default wiring | Live dials | Per layer, first to last |
|---|---|---|---|
| 1 | (1) | 14 of 24 | 14 |
| 2 (main run) | (1, 2) | 28 of 48 | 22, 6 |
| 3 | (1, 2, 3) | 51 of 72 | 24, 21, 6 |

- **Baselines (saved files, not re-run):** 2 layers = the first 5 rows of `results/vqc_zz_25.csv`; logistic regression = the first 5 rows of `results/logreg.csv`; split ids 0-4 and training/test sizes match both runs.
- **Script:** `src/run_exp_d.py` (`exp4 --layers 1`, `exp4 --layers 3`, `exp4-report`); both runs started from code commit `f870e9a`. A 1-exam quick check per depth ran in a scratch folder first, was deleted, and its numbers were not used.
- **Runs** (from `results/experiments/logs/`), one after the other, 2026-11-28 +0200: 1 layer 20:05-20:20; 3 layers 20:20-22:22. The prediction above was written at 19:59 and committed (`4024736`, 20:07:47) during the 1-layer run, before any result existed.
- **Cut-off:** the planned cut-off was 21:45. The automatic stop failed (on Windows it stopped only the `.venv` launcher, not the Python process doing the training), and when this was found after 21:45 I chose to let the 3-layer run finish rather than stop it. Its scores are complete and valid (all 5 exams, same code and seed; the exam-0 rebuild below matched exactly).

### Experiment 4 results (Pima, same 5 exams; mean +/- spread across exams)

| Model | Live dials | Balanced accuracy | Accuracy | Time per exam |
|---|---|---|---|---|
| Logistic regression (first 5 exams) | - | 74.00% +/- 3.83 | 74.60% | 0.2 s |
| **1 layer** | 14 | **54.56% +/- 3.85** | 58.20% | 182.9 s +/- 45.3 |
| 2 layers, main ZZ VQC (first 5 exams) | 28 | 61.43% +/- 2.76 | 64.19% | 360.6 s |
| **3 layers** | 51 | **60.14% +/- 5.29** | 63.41% | not usable (see limits); median 418 s |

| Comparison (balanced accuracy, compare_models, df = 4) | Difference | p-value | Verdict (as returned) |
|---|---|---|---|
| 1 layer vs 2 layers | -6.86 points | 0.1916 | no significant difference found |
| 1 layer vs logistic regression | -19.44 points | 0.0162 | significant difference found (p < 0.05) |
| 3 layers vs 2 layers | -1.28 points | 0.7569 | no significant difference found |
| 3 layers vs logistic regression | -13.86 points | 0.0198 | significant difference found (p < 0.05) |

Full table: `results/experiments/exp4_depth_comparison.csv` (recomputed from the saved CSVs; identical). With only 5 exams these tests have little power: 1 layer is about 7 points below 2 layers, but that is not significant.

Per exam (balanced accuracy) and winning settings:

| Exam | 2 layers | 1 layer | 1-layer settings | 3 layers | 3-layer settings |
|---|---|---|---|---|---|
| 0 | 0.584 | 0.602 | 40 epochs, lr 0.05 | 0.577 | 20, 0.05 |
| 1 | 0.652 | 0.497 | 40, 0.02 | 0.652 | 40, 0.05 |
| 2 | 0.624 | 0.539 | 40, 0.05 | 0.555 | 20, 0.02 |
| 3 | 0.591 | 0.559 | 20, 0.02 | 0.665 | 20, 0.02 |
| 4 | 0.621 | 0.531 | 20, 0.05 | 0.558 | 40, 0.05 |

1 layer was below 2 layers in 4 of 5 exams (exam 1 at 0.497, below the 50% floor); 3 layers was higher or equal in 2 exams and lower in 3.

Underfitting check, exam 0 only: each depth's winning model was rebuilt on its 614 training patients (same pipeline and seed; both rebuilt models' test scores matched the saved ones exactly) and scored on those same patients.

| Depth (exam 0 settings) | Balanced accuracy on its own training patients | On test patients |
|---|---|---|
| 1 layer (40 epochs, lr 0.05) | 0.5844 | 0.6020 |
| 2 layers (20 epochs, lr 0.02; from the earlier diagnostic in `notes/DESIGN_D.md`) | 0.604 | 0.584 |
| 3 layers (20 epochs, lr 0.05) | 0.6693 | 0.5772 |

No figure was made for experiment 4.

### Experiment 4 against my prediction
Prediction (19:59, written before any depth run): "I expect neither 1 nor 3 layers to change the ZZ VQC's balanced accuracy on Pima by 4 points or more from 2 layers (61.4%, first 5 exams); within 3 points means no clear change."
- **3 layers: held.** -1.28 points, within 3 points (no clear change), no significant difference found (p = 0.7569).
- **1 layer: did not hold.** -6.86 points, more than the 4 points I said it would not reach; I had expected "about the same as 2 layers or slightly lower". The difference is not significant with 5 exams (p = 0.1916).
- **3 layers on exam 0's own training patients:** I said possibly higher; it was higher (0.669 against 0.604 at 2 layers), while its test score was not (0.577 against 0.584).
- **My rule** ("if 3 layers rises by 4 points or more, I'll conclude depth was also a limit"): not triggered.

### Experiment 4: what this means (2-3 sentences)
On Pima, going from 2 to 3 layers (28 to 51 live dials) did not raise the ZZ VQC's test score, and going down to 1 layer (14 live dials) lowered it by about 7 points (not significant with 5 exams); all three depths stay well below logistic regression. At 3 layers exam 0 scored clearly higher on its own training patients than on test patients (0.669 against 0.577), the first such gap we have seen for the ZZ VQC. **Hypotheses, not shown:** 1 layer may be too limited to learn much (on exam 1 it did no better than guessing), and 3 layers may start fitting its training patients without generalising (one exam only); together with runs C and D this fits the idea that the ZZ encoding, not depth or the number of live dials, is the main limit on Pima, but none of these runs tests the encoding directly.

### Experiment 4: honest limits
- Run after seeing results, although planned as a spare in `PROJECT_CONTEXT.md`.
- 5 exams only, so low power: the 1-layer drop of about 7 points is not significant.
- Going to 3 layers also changes the wiring (PennyLane's default adds CNOT spacing 3), so depth and wiring were not separated.
- The 3-layer run finished at 22:22, after the planned 21:45 cut-off (the automatic stop failed; I chose to let it finish).
- **The 3-layer time per exam is not usable:** exams 0 and 2 took 2727 s and 3466 s while the laptop gave the run little CPU (cause **unverified**, possibly sleep or power saving); the other three exams took 345-418 s. The scores are not affected.
- The underfitting check is exam 0 only, and the depths chose different settings on exam 0.

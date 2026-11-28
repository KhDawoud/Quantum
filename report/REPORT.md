# Can Quantum Classifiers Earn Their Keep on Clinical Data?

### A Fair Benchmark of Quantum Kernels and Variational Circuits on Pima Indians Diabetes

Q//Horizon 2026 · The American University in Cairo · Afretec Network  
Team: Mohamed Greida · Hamza Mohamed · Khaled Dawoud · Yousef Khater · Code: [github.com/KhDawoud/Quantum](https://github.com/KhDawoud/Quantum)

---

> **Abstract:** We compared a Quantum Kernel SVM and a Variational Quantum Classifier (VQC) against Logistic Regression and an RBF SVM on 768 diabetes patients across 25 identical stratified splits. On real clinical data, Logistic Regression, RBF SVM, and the ZZ Quantum Kernel finished in a tight three-way statistical tie near 74–75% balanced accuracy with no significant difference found, whereas the ZZ VQC dropped to 63.1% and ran ~1,600 times slower. Switching to single-qubit Angle rotations lifted VQC significantly by 7.5 points while halving runtime, whereas removing entanglement left the Quantum Kernel statistically unchanged. On artificial two-moons data, the ZZ Quantum Kernel matched RBF SVM and beat Logistic Regression, yet both VQCs trailed Logistic Regression. Follow-up circuit-depth, rewiring, and readout-rotation experiments confirmed that dead trainable dials were a real flaw in default VQC wiring, though fixing them did not rescue ZZ VQC on clinical data.

---

## 1. Problem & Dataset

Can near-term quantum classifiers learn useful decision boundaries on real medical records, and when is the extra circuit complexity worthwhile? We evaluated every model on the **Pima Indians Diabetes** dataset from OpenML and the US NIDDK. It contains 768 patients and 8 numeric clinical columns measuring pregnancies, glucose, blood pressure, skin thickness, insulin, BMI, diabetes pedigree, and age, with 34.9% positive prevalence. Because nearly two-thirds of patients are negative, always guessing no diabetes scores 65.10% raw accuracy and 50.00% balanced accuracy, the floor every classifier must beat.

We screened 10 candidate public datasets using structural rules requiring 400 to 1,500 rows, 4 to 10 columns so circuits fit within 10 qubits without compression, minimal duplicates, and signal above chance. Only Pima satisfied every rule. **Screening caveat:** we originally preferred datasets where a nonlinear model beat a linear baseline, which Pima did not satisfy in early screening under different preprocessing, where RBF SVM scored 76.5% against 77.1% for Logistic Regression. Those screening numbers are reported solely as context and never as benchmark results; we relaxed that preference rather than abandon the sole surviving dataset.

---

## 2. Fair Comparison Protocol

Every classical and quantum classifier runs inside one shared harness wrapping scikit-learn's Pipeline so that all preprocessing and tuning rules are learned strictly from training folds with zero test leakage:

| Pipeline Step | Rule Learned on Training Rows Only | Purpose for Fairness & Quantum Circuits |
| :--- | :--- | :--- |
| 1. Hidden zeros to NaN | Convert 0 to missing in glucose, blood pressure, skin, insulin, BMI; keep pregnancies intact. | Zero glucose or insulin means "not measured", whereas 0 pregnancies is real. |
| 2. Median fill | Impute missing entries with training medians before clipping. | Medians resist heavily skewed clinical outliers without distortion. |
| 3. Percentile clipping | Clip each feature to its training 1st–99th percentiles. | Prevents extreme outliers from compressing normal patients into narrow angles. |
| 4. [0, pi] rescaling | Rescale to [0, pi] and clamp test values inside [0, pi]. | Prevents single-qubit wrap-around while feeding identical numbers to all models. |
| 5. Top-k selection | Rank columns inside training folds via ANOVA F-score in Exp 1. | Ensures identical feature subsets at 4 and 6 qubits without test leakage. |

- **Splits & weighting:** Main benchmarks run on 25 deterministic stratified splits from 5 repeats of 5-fold cross-validation at seed 42, while controlled ablations use the first 5 splits unless noted. Every model fixes balanced class weighting inversely proportional to class frequency so balanced accuracy is directly optimized without spending tuning budget on weights.
- **Tuning & significance tests:** Inner 3-fold GridSearchCV scores balanced accuracy over 8 combinations for Logistic Regression, RBF SVM, and Quantum Kernel, and 4 combinations for VQC due to ~6-minute simulator runtimes, openly disclosed. Paired tests use the Nadeau–Bengio corrected resampled t-test; comparisons with p >= 0.05 are reported strictly as **no significant difference found**.

---

## 3. Models & Quantum Design

| Model | Plain-Language Mechanism | Settings Grid Tuned Inside Training Folds |
| :--- | :--- | :--- |
| Logistic Regression | Fits a weighted linear sum and draws one flat dividing hyperplane. | lbfgs solver, L2 penalty; 8 C values [0.01 to 30.0]. |
| RBF SVM | Measures smooth Gaussian similarity `exp(-gamma * ||x_i - x_j||^2)` between patients. | C in [1, 10] × gamma in [0.01, 0.1, 0.5, 1.0] (8 combos). |
| Quantum Kernel SVM | Encodes each patient into an n-qubit statevector, forms exact overlap `K_ij = |<psi(x_i)|psi(x_j)>|^2`, and trains a convex SVM. | 2-rep ZZ or RY Angle, batched default.qubit; C in [0.1..100] × gamma in [0.5, 1.0] (8 combos). |
| Variational Quantum Classifier (VQC) | Passes encoded states through 2 trainable StronglyEntanglingLayers (48 dials), maps qubit-0 `<Z_0>` to probability, and trains via Adam. | 2-rep ZZ or RX Angle; lr in [0.02, 0.05] × epochs in [20, 40] (4 combos). |

Our **ZZ feature map** applies two repetitions of Hadamard and Z-rotations followed by linear nearest-neighbour entanglement without wrap-around. Quantum Kernel enforces gamma <= 1.0 and trains an exact convex solver, whereas VQC optimizes a non-convex landscape from qubit-0 expectation gradients; both passed independent 2-qubit hand-algebra and finite-difference gradient checks.

---

## 4. Main 25-Split Benchmark

![Main 25-Split Benchmark: Accuracy, Balanced Accuracy, and Compute Time per Split](../figures/report_main_benchmark.png)

Visually across the main chart above, Logistic Regression, RBF SVM, and ZZ Quantum Kernel sit nearly aligned well past the 65.1% majority floor with widely overlapping whiskers. In sharp contrast, the crimson ZZ VQC bar drops visibly left so its raw accuracy barely clears the majority floor, while its log-scale compute bar extends over three orders of magnitude past every other model. Following Experiment 3, we also ran 25-split Angle confirmations shown as striped blue bars while ZZ remains our planned main track.

| Model (8 Qubits / Features) | Track | Accuracy | Balanced Accuracy | Macro F1 | Time / Split | p vs. LogReg |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | Planned Main | 75.05% ± 3.74% | 74.21% ± 3.77% | 73.32% ± 3.86% | 0.23 s | Baseline |
| **RBF SVM** | Planned Main | 74.76% ± 3.82% | 74.99% ± 3.70% | 73.47% ± 3.80% | 0.22 s | 0.6846 (no sig. diff.) |
| **Quantum Kernel (ZZ)** | Planned Main | 73.93% ± 3.50% | 73.97% ± 3.50% | 72.53% ± 3.50% | 0.83 s | 0.8919 (no sig. diff.) |
| **VQC (ZZ, 2 layers)** | Planned Main | 65.39% ± 3.97% | 63.07% ± 4.65% | 62.65% ± 4.44% | 366.4 s | 0.0002 (sig. diff.) |
| **Quantum Kernel (Angle RY)** | Post-Exp 3 Follow-Up | 74.42% ± 4.06% | 74.68% ± 3.99% | 73.15% ± 4.08% | 0.26 s | 0.7860 (no sig. diff.) |
| **VQC (Angle RX, 2 layers)** | Post-Exp 3 Follow-Up | 71.33% ± 3.71% | 70.56% ± 3.66% | 69.54% ± 3.71% | 194.9 s | 0.0105 (sig. diff.) |

Paired tests across all 25 splits confirm the chart visually: no significant difference was found among Logistic Regression, RBF SVM, ZZ Quantum Kernel, and Angle Quantum Kernel, whereas ZZ VQC trails classical baselines significantly. Notably, inner tuning selected gamma = 0.5 on **all 25 splits** of the ZZ Quantum Kernel, pointing directly to the encoding mechanism examined next.

---

## 5. Controlled Experiments

### 5.1 Data Encoding: Angle vs. ZZ

![Split-0 Training Loss and Quantum Kernel Similarity Diagnostics](../figures/report_encoding_diagnostics.png)

Switching solely from entangled ZZ encoding to unentangled single-qubit rotations produced opposite effects across our two quantum architectures:

- **VQC recovered strongly with Angle RX:** Balanced accuracy rose by +8.53 points on the planned 5 splits, p = 0.0011, and by +7.49 points across all 25 splits, p = 0.0160, while nearly halving training time. Visually in the left panel, the red ZZ training loss flattens immediately near the coin-flip baseline, whereas the blue Angle RX curve descends steadily. Pair-angle wrap-around past 2*pi affects only 0.9% of terms and starting sensitivity matches Angle, ruling out wrap-around or jumpiness. **Hypothesis:** ZZ entanglement scrambles the 8-qubit optimization landscape beyond what 2 variational layers untangle within 20 to 40 Adam epochs.
- **Quantum Kernel stayed unchanged and turned classical under Angle:** Angle RY and ZZ differed by +1.80 points on 5 splits and +0.71 points on 25 splits, with no significant difference found in either test. Without entanglement, Angle RY matches a closed-form classical product of cosines to machine precision, conferring no quantum advantage. In the right histogram, unscaled ZZ at gamma = 1.0 spikes near zero similarity and starves the SVM of contrast, whereas gamma = 0.5 spreads patient similarities cleanly across the teal curve.

### 5.2 Feature & Sample Scaling

![Experiment 1 Qubit/Feature Scaling and Experiment 2 Training Size Curves (All 4 Models)](../figures/report_scaling_and_data.png)

In **Experiment 1** on the left across 4, 6, and 8 columns on the first 5 splits, all four lines stay nearly flat within wide overlapping whiskers, with no significant difference found for any model. Every model ranked glucose, BMI, and age highest inside training folds, confirming most signal sits in those top features while quantum runtime drops roughly fourfold at 4 qubits. Notice the inset: at gamma = 1.0, off-diagonal ZZ kernel variance drops **7.0×** from 4 to 8 qubits, whereas gamma = 0.5 preserves steady contrast. Note that top-k selection outputs columns in rank order, altering adjacent ZZ pairs, while live VQC dials scale from 12 to 20 and 28 across 4, 6, and 8 qubits.

In **Experiment 2** on the right across 10 draws from 30 to 200 training patients against one shared 154-patient test set, classical models lead at every sample count, with settings tuned once on the 614-patient pool and reused. Neither quantum model required less data: Quantum Kernel tightened steadily toward 200 patients, while ZZ VQC hovered near 50% balanced chance at 30 to 60 patients before climbing 6 points, partly because mini-batch size 32 yields 7× more Adam updates at 200 patients than at 30.

| Benchmark Slice | Logistic Reg. | RBF SVM | Quantum Kernel (ZZ) | VQC (ZZ) | Key Statistical Finding |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Exp 1: 4 / 6 / 8 cols** (5 splits) | 72.8 / 72.5 / 74.0% | 76.0 / 73.6 / 73.7% | 75.5 / 72.8 / 72.0% | 64.6 / 59.1 / 61.4% | All models vs. 8q: p = 0.33–0.94 (no sig. diff.) |
| **Exp 2: n=30 -> n=200** (10 draws) | 69.2% -> 69.9% | 69.4% -> 72.2% | 66.3% -> 69.7% | 54.5% -> 60.5% | Classical leads throughout; quantum spread tightens |

### 5.3 Artificial Curved Control & VQC Depth / Wiring Diagnostics

![Artificial make_moons Boundaries (768 Points) and Exp 5 / Exp 6 Balanced Accuracy](../figures/report_moons_and_exp6.png)

To verify whether our quantum circuits detect curves when non-linearity unmistakably exists, **Experiment 5** evaluated all four models on **artificial** two-moons data scaled to 768 points at 2 qubits over the first 5 splits against a 50% chance floor. On the left contour plot, Logistic Regression's straight cut slices across both crescent tips, whereas the ZZ Quantum Kernel wraps smoothly around the moons, matching RBF SVM with no significant difference found and beating both Logistic Regression and unentangled Angle Kernel significantly. **Scientific limit:** this proves our ZZ kernel captures curves when present, though alone it cannot tell whether Pima's ~74–75% ceiling reflects linear structure or heavy 8-dimensional overlap, which remains a **hypothesis**.

Because **both VQCs trailed linear Logistic Regression on artificial moons**, we ran **post-hoc Experiment 6** and **planned-spare Experiment 4** to isolate training length, depth, and layer wiring. A gradient check showed that **20 of the VQC's 48 trainable dials could never change its output**. Most came from how PennyLane wires the last layer: each qubit links to the qubit two places along, splitting the 8 qubits into two separate rings, an even ring (0, 2, 4, 6) and an odd ring (1, 3, 5, 7), shown on the left below. We read the answer from qubit 0, and the odd ring never connects to it; on the even ring, qubit 0's own signal loops back and cancels out. Thus only qubits 2, 4, and 6 could affect the answer in the last layer, leaving all 15 dials on the other five qubits dead. The remaining 5 dead dials are final rotations an up/down reading cannot detect: 3 in the last layer and 2 in the first.

![Layer 2 Default Wiring: Ranges (1, 2) Split Rings, 28/48 Live Dials (Layer 1 chain identical)](../figures/report_wiring_default.png)
![Layer 2 Chain Wiring: Ranges (1, 1) Single Ring, 38/48 Live Dials (Layer 1 chain identical)](../figures/report_wiring_chain.png)

We tried two fixes. First, **rewiring** the last layer to chain each qubit to the next forms one ring through all 8 qubits and lifts working dials from 28 to 38 without adding dials, shown on the right above. Second, keeping original wiring and adding **one extra rotation** on qubit 0 before readout adds 3 dials and changes the readout direction. Neither fix improved VQC on Pima: chain wiring scored 60.5% balanced accuracy and the extra rotation 62.0%, against 61.4% for the original, with no significant difference found in either case. On artificial moons, the extra rotation did help, from 74.1% to 81.3%, a significant difference (p = 0.045, borderline with 5 exams), while training 100–200 epochs in Run B had no effect. **Experiment 4** varied depth across 1, 2, and 3 layers with 14, 28, and 51 live dials on Pima: 1 layer dropped to 54.6% and 3 layers scored 60.1%, neither differing significantly from 2 layers while both trailed Logistic Regression significantly. So giving more dials a way to affect the answer was not enough to fix VQC on Pima; the dead dials were a real flaw, not the main reason it scored low.

| Experiment Slice (First 5 Splits, df = 4) | Balanced Accuracy | Paired Comparison Notes (Nadeau–Bengio) |
| :--- | :---: | :--- |
| **Exp 5 (artificial moons): RBF / ZZ Kernel** | 96.10% / **93.88%** | ZZ vs. RBF: p = 0.1887 (no sig. diff.); vs. LogReg: +8.21%, p = 0.0203 |
| **Exp 5 (artificial moons): Angle Kernel / LogReg** | 86.44% / **85.66%** | ZZ Kernel vs. Angle Kernel: +7.44%, p = 0.0099 (sig. diff.) |
| **Exp 5 (artificial moons): Angle VQC / ZZ VQC** | 82.80% / **74.09%** | Both VQCs trail LogReg significantly (p = 0.0224 and p = 0.0125) |
| **Exp 6A / 6B (moons): +Rot / 100–200 Ep.** | **81.25%** / 72.53% | 6A +7.16% (borderline p = 0.0451); 6B -1.55% (p = 0.3197, no sig. diff.) |
| **Exp 6C / 6D (Pima): Chain (38/48) / +Rot** | 60.46% / **62.03%** | vs. 2L ZZ 61.43%: p = 0.8505 and p = 0.9178 (no sig. diff.) |
| **Exp 4 (Pima): 1L (14/24) / 3L (51/72)** | 54.56% / **60.14%** | vs. 2L ZZ: p = 0.1916 and p = 0.7569 (no sig. diff.); vs. LogReg p <= 0.0198 |

---

## 6. Takeaways & Limitations

- **Where quantum worked:** Statevector Quantum Kernel SVM matched strong classical baselines across 25 Pima splits and decisively beat linear and unentangled models on artificial curved moons, because convex optimization exploits kernel contrast once gamma = 0.5 prevents collapse.
- **Where quantum struggled & why:** ZZ VQC underfit both Pima and curved moons at ~1,600× classical runtime. Rewiring the last layer, adding a readout rotation, training 5–10× longer, and varying depth from 1 to 3 layers left ZZ VQC statistically unchanged on Pima, whereas Angle encoding gained +7.5 points on Pima and readout rotation lifted artificial moons by +7.2 points, pointing toward ZZ encoding scramble and readout geometry rather than depth or dead dials alone as a **hypothesis**.
- **Consolidated caveats:** Our nonlinear-preference screening filter was relaxed before benchmarking; VQC tuned 4 combinations versus 8 for other models due to runtime; Exp 2 tuned once on the 614-patient pool with one shared 154-patient test set; Exp 1 rank ordering alters ZZ pairs; Exp 4 mixed depth with default CNOT stride and suffered host CPU throttling on 3-layer wall times while scores remained valid; and 25-split Angle, Exp 4, and Exp 6 followed earlier results, with Run A's prediction recorded post-result and mixing +3 dials with readout axis.

---

## 7. AI Use, Sources & Team

- **AI Tool Usage:** AI assistants, including Antigravity, Codex, and Claude Code, assisted with code implementation, test scaffolding, auditing, bottleneck diagnosis, and generating and formatting this report; all seeds, anti-leakage checks, math identities, and metrics were verified by the team against executed code.
- **Sources:** Pima Indians Diabetes dataset, OpenML ID 37 from US NIDDK; IBM Quantum Learning, *Introduction to Quantum Machine Learning*; Havlíček et al., *Nature* 567, 209–212 (2019); Nadeau & Bengio, *Machine Learning* 52, 239–281 (2003); PennyLane 0.45.1 and scikit-learn 1.9.1 documentation.

| Team Member | Model & Experiments |
| :--- | :--- |
| **Mohamed Greida** | Logistic Regression, shared harness, combined notebook, Exps 1–2 |
| **Hamza Mohamed** | RBF SVM, README & install guide, Exps 1–2 |
| **Khaled Dawoud** | Quantum Kernel SVM, report lead, Exps 1–3 & 5, 25-split Angle |
| **Yousef Khater** | Variational Quantum Classifier (VQC), AI-use curation, Exps 1–6, 25-split Angle |

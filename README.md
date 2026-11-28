# Q//Horizon 2026 — Quantum vs. Classical Classification Benchmark

Fair, zero-leakage benchmark comparing **Logistic Regression**, **RBF SVM**, **Quantum Kernel SVM**, and **Variational Quantum Classifier (VQC)** on the **Pima Indians Diabetes** dataset (`768` patients × `8` clinical columns; OpenML `'diabetes'` ID `37`, original source: US National Institute of Diabetes and Digestive and Kidney Diseases).

**Team:** Mohamed Greida · Hamza Mohamed · Khaled Dawoud · Yousef Khater  
**Submission Deliverables:** [**4-Page Competition Report (PDF)**](report/QHorizon_2026_Report.pdf) ([Markdown source](report/REPORT.md)) · [**9-Slide Presentation Deck (PDF)**](report/QHorizon_2026_Slides.pdf) · [**Executed Benchmark Notebook**](notebooks/main.ipynb)

---

## Key Verified 25-Split Results (8 Features = 8 Qubits, `seed = 42`)

*Always-guess raw accuracy floor: `65.10%` (`500 / 768`); balanced-accuracy chance floor: `50.00%`.*

| Model | Track | Accuracy (`mean ± SD`) | Balanced Accuracy (`mean ± SD`) | Macro F1 (`mean ± SD`) | Time / Split |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | Planned Main | `75.05% ± 3.74%` | `74.21% ± 3.77%` | `73.32% ± 3.86%` | `0.23s ± 0.01s` |
| RBF SVM | Planned Main | `74.76% ± 3.82%` | `74.99% ± 3.70%` | `73.47% ± 3.80%` | `0.22s ± 0.00s` |
| Quantum Kernel (`ZZ`) | Planned Main | `73.93% ± 3.50%` | `73.97% ± 3.50%` | `72.53% ± 3.50%` | `0.83s ± 0.02s` |
| VQC (`ZZ`, 2 layers) | Planned Main | `65.39% ± 3.97%` | `63.07% ± 4.65%` | `62.65% ± 4.44%` | `366.36s ± 82.73s` |
| Quantum Kernel (`Angle RY`) | Post-Exp 3 Follow-Up | `74.42% ± 4.06%` | `74.68% ± 3.99%` | `73.15% ± 4.08%` | `0.26s ± 0.01s` |
| VQC (`Angle RX`, 2 layers) | Post-Exp 3 Follow-Up | `71.33% ± 3.71%` | `70.56% ± 3.66%` | `69.54% ± 3.71%` | `194.92s ± 9.53s` |

- **Headline statistical verdict (Nadeau–Bengio paired t-test on balanced accuracy, `df = 24`):** No significant difference was found among Logistic Regression, RBF SVM (`p = 0.6846`), Quantum Kernel ZZ (`p = 0.8919`), and Quantum Kernel Angle (`p = 0.7860`). ZZ VQC trailed the classical baselines significantly (`p = 0.0002` vs. LogReg) at ~1,600× classical runtime.

---

## Controlled Experiments Summary (Exps 1–6)

| Experiment | Scope | Headline Finding (Balanced Accuracy & Statistical Verdict) |
| :--- | :--- | :--- |
| **Exp 1: Feature / Qubit Scaling** | `4, 6, 8` top columns (`5` splits) | Flat across all 4 models (`p = 0.33–0.94`, no sig. diff.); unscaled ZZ kernel variance (`gamma = 1.0`) shrinks **`7.0×`** from 4q to 8q (`0.0491` → `0.0070`), explaining why inner CV selected `gamma = 0.5` on `25/25` splits. |
| **Exp 2: Training Size** | `30, 60, 120, 200` pts (`10` draws) | Classical models lead at every sample count (`LogReg 69.2%→69.9%`, `RBF 69.4%→72.2%`, `QKernel ZZ 66.3%→69.7%`, `VQC ZZ 54.5%→60.5%`); neither quantum model needed less data. |
| **Exp 3: Data Encoding** | `Angle` vs. `ZZ` (`8` qubits) | Switching to single-qubit `RX` lifted VQC by **`+8.53%`** (`p = 0.0011`, 5 splits) and **`+7.49%`** (`p = 0.0160`, 25 splits); Quantum Kernel showed no significant difference (`p = 0.6773`, 25 splits) and `Angle RY` equals a classical cosine product to `< 1e-12`. |
| **Exp 4: VQC Circuit Depth** | `1, 2, 3` layers on Pima (`5` splits) | `1L` (`54.56%`, `14/24` live dials) and `3L` (`60.14%`, `51/72` live dials) showed no significant difference vs. `2L` (`61.43%`, `28/48` live dials; `p = 0.1916`, `0.7569`) and both trailed LogReg (`p <= 0.0198`). |
| **Exp 5: Curved Control (`make_moons`)** | Artificial `768`-pt moons (`2q`, `5` splits) | ZZ Quantum Kernel (`93.88%`) matched RBF SVM (`96.10%`, `p = 0.1887`) and beat LogReg (`85.66%`, `p = 0.0203`) & Angle Kernel (`86.44%`, `p = 0.0099`), while Angle VQC (`82.80%`) & ZZ VQC (`74.09%`) trailed LogReg. |
| **Exp 6: VQC Dead Dials & Readout** | Wiring / `+Rot` / `100–200` epochs | Default Layer-2 stride `(1, 2)` leaves `20/48` dials with zero gradient; chain rewiring `(1, 1)` (`38/48` live, `60.46%`) and `+Rot` (`62.03%`) did not lift Pima (`p >= 0.85`), while `+Rot` lifted artificial moons (`81.25%`, `+7.16%`, `p = 0.0451`) and `100–200` epochs did not (`72.53%`, `p = 0.3197`). |

---

## Fair Comparison Protocol

- **Quantum & Simulation Constraints:** At most `10` qubits, noiseless PennyLane `default.qubit` statevector simulator, and fixed `RANDOM_SEED = 42` across all data splits, model initializations, and synthetic controls.
- **Zero-Leakage `[0, pi]` Preprocessing (`src/data.py`):** Inside each outer and inner training fold only: (1) convert biological zeros in `plas`, `pres`, `skin`, `insu`, `mass` (never `preg`) to `NaN`, (2) impute column medians, (3) clip to training 1st–99th percentiles, (4) rescale to `[0, pi]` (clamping test values), and (5) rank top-`k` features via training-only `f_classif` when `n_features < 8`.
- **Single Shared Harness (`src/evaluate.py`):** Every classifier runs through `evaluate()` using identical `RepeatedStratifiedKFold(5, 5, random_state=42)` splits (`25` splits for main benchmarks, first `5` splits for controlled experiments), fixed `class_weight='balanced'`, inner 3-fold `GridSearchCV` optimizing `balanced_accuracy` (`<= 8` combinations; `<= 4` for VQC due to simulator runtime), and Nadeau–Bengio (2003) corrected resampled paired t-tests (`p >= 0.05` reported strictly as `"no significant difference found"`).

---

## Quick Setup & Reproduction

```bash
git clone https://github.com/KhDawoud/Quantum.git
cd Quantum
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt

# 1. Verify dataset integrity and zero-leakage [0, pi] preprocessing
python -m src.data

# 2. Run automated unit, anti-leakage, math, and contract tests
pytest -v
# Fast suite skipping slow full VQC training loops (~35s):
pytest tests/test_data.py tests/test_evaluate.py tests/test_logreg.py tests/test_rbf_svm.py tests/test_qkernel.py tests/test_experiment_logreg.py tests/test_experiment_rbf.py -v
```

### Run Models, Experiments, Notebook & Report

```bash
# Consolidated benchmark notebook (loads verified CSVs, runs paired tests, renders charts, runs quick=True smoke check)
jupyter nbconvert --to notebook --execute --inplace notebooks/main.ipynb

# Individual 25-split model runs (shared harness src/evaluate.py)
python -m src.evaluate                      # Logistic Regression -> results/logreg.csv
python run_rbf_svm.py                       # RBF SVM (--quick for 5-split dev run) -> results/rbf_svm.csv
python -m src.model_qkernel                 # Quantum Kernel circuit diagrams, math sanity checks & timing

# Controlled experiments (Exps 1/3/4/5/6 on first 5 splits; Exp 2 on 10 draws against fixed 154-patient test set)
python -m src.experiment_logreg exp1 exp2   # Logistic Regression Exp 1 & Exp 2
python -m src.experiment_rbf exp1           # RBF SVM Exp 1 (omit 'exp1' to run RBF Exp 2)
python -m src.experiment_qkernel --exp 1    # Quantum Kernel Exp 1 (--exp 2, --exp 3, --exp 5 make_moons)
python -m src.run_exp_d exp3                # VQC Exp 3 (also exp1, exp2, exp4, exp5-vqc, exp6, exp6c, exp6d, *-report)

# Regenerate report figures & compile PDFs (report/export_*.py require optional reportlab + pillow)
python report/make_report_figures.py
python report/export_pdf.py                 # Exports report/REPORT.md -> report/QHorizon_2026_Report.pdf
python report/export_slides.py              # Exports report/QHorizon_2026_Slides.pdf
```

---

## Repository Layout

```text
Quantum/
├── README.md                          # Overview, results, protocol, reproduction, AI disclosure
├── requirements.txt                   # Canonical pinned Python dependencies
├── run_rbf_svm.py                     # RBF SVM 25-split / --quick benchmark runner
├── data/raw/pima_diabetes.csv         # Verified Pima Indians Diabetes snapshot (OpenML ID 37)
├── notebooks/main.ipynb               # Executed end-to-end benchmark & diagnostics notebook
├── report/
│   ├── QHorizon_2026_Report.pdf       # Final 4-page competition report
│   ├── QHorizon_2026_Slides.pdf       # Final 9-slide presentation deck
│   ├── REPORT.md                      # Editable report Markdown source
│   ├── make_report_figures.py         # Generates figures/report_*.png charts
│   ├── export_pdf.py                  # Compiles REPORT.md -> QHorizon_2026_Report.pdf
│   └── export_slides.py               # Compiles QHorizon_2026_Slides.pdf
├── src/
│   ├── data.py                        # load_pima() and leakage-free PimaPreprocessor
│   ├── evaluate.py                    # RepeatedStratifiedKFold, evaluate(), compare_models()
│   ├── model_logreg.py                # Logistic Regression classical linear baseline
│   ├── model_rbf_svm.py               # RBF SVM classical nonlinear baseline
│   ├── model_qkernel.py               # Quantum Kernel SVM (PennyLane default.qubit)
│   ├── model_vqc.py                   # Variational Quantum Classifier (PennyLane default.qubit)
│   ├── experiment_logreg.py           # Logistic Regression Exp 1 & Exp 2
│   ├── experiment_rbf.py              # RBF SVM Exp 1 & Exp 2
│   ├── experiment_qkernel.py          # Quantum Kernel Exps 1, 2, 3, and 5 (768-pt make_moons)
│   ├── run_exp_d.py                   # VQC Exps 1–6 runners & comparison reports
│   ├── vqc_sanity.py                  # VQC quick dev diagnostics (overfit, easy, loss, timing)
│   └── experiments.py                 # Shared Exp 3 kernel runner & Exp 2 RBF export
├── tests/                             # pytest suites (data, evaluator, models, experiments)
├── results/                           # Verified benchmark & Exp 1–6 CSV results
├── figures/                           # Combined notebook charts & publication report figures
└── notes/EXPERIMENTS_{A,B,C,D}.md     # Per-model controlled experiment logs & predictions
```

---

## AI Tool Usage, Sources & Team

- **AI Tool Usage & Verification:** AI coding assistants (Antigravity, Codex, and Claude Code) assisted with code implementation, test scaffolding, bottleneck diagnosis, and report/slide formatting. Every random seed, anti-leakage boundary, hand-algebra quantum identity, statistical test, and reported metric was verified by the team against executed code and saved CSV outputs.
- **Dataset:** Pima Indians Diabetes (`OpenML 'diabetes'`, ID `37`), originally from the US National Institute of Diabetes and Digestive and Kidney Diseases.
- **Quantum ML & Circuits:** IBM Quantum Learning, *Introduction to Quantum Machine Learning*; Havlíček et al., *Supervised learning with quantum-enhanced feature spaces*, *Nature* **567**, 209–212 (2019).
- **Statistical Comparison:** Nadeau, C. & Bengio, Y., *Inference for the Generalization Error*, *Machine Learning* **52**, 239–281 (2003).
- **Libraries:** PennyLane (`0.45.1`) `default.qubit`, `qml.state`, `StronglyEntanglingLayers`, `AdamOptimizer`; scikit-learn (`1.9.1`) `Pipeline`, `GridSearchCV`, `LogisticRegression`, `SVC`.

| Team Member | Primary Contributions |
| :--- | :--- |
| **Mohamed Greida** | Logistic Regression baseline, shared evaluation harness, combined notebook, Exps 1–2 |
| **Hamza Mohamed** | RBF SVM baseline, documentation & install guide, Exps 1–2 |
| **Khaled Dawoud** | Quantum Kernel SVM, report & slide lead, Exps 1–3 & 5, 25-split Angle follow-up |
| **Yousef Khater** | Variational Quantum Classifier (VQC), circuit wiring/depth diagnostics, Exps 1–6, 25-split Angle follow-up |

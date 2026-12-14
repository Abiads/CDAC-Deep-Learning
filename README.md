# CDAC Deep Learning — Next-Gen AI: Deep Neural Networks

Course materials, labs, capstone assignments, PyTorch/TensorFlow implementations, and compiled MCQ study guides for **CDAC PGCP-AI (O10 — Deep Learning)**.

---

## Repository Structure

| Day | Folder | Topics & Key Files |
| :--- | :--- | :--- |
| **Day 1** | `Day1/` | Perceptron & DL basics (`O01_pytorch.py`, `O02_pytorch_assignment.py`, `O03_tensorflow.py`), `Day1_All_Content.ipynb`, `MCQS_answers.txt` |
| **Day 2** | `Day2/` | Neural Network Foundations & Binary Classification (`O04_pytorch_binary_classification.py`, `O05_tensorflow_binary.py`, loan processing assignment), `Day2_All_Content.ipynb`, `MCQ_1_answers.txt` |
| **Day 3** | `Day3/` | Single-Layer Neural Networks & Data Flow (`O08`–`O12` scripts, `Day3_All_Content.ipynb`, `support/`) |
| **Day 4** | `Day4/` | Activations, Backpropagation & Cost Functions (`O13_Activations.py`, `O14_dnn_activations.ipynb`, `O15_backpropagation.ipynb`, `O17_cost.py`, `Day4_All_Content.ipynb`) |
| **Day 5** | `Day5/` | TensorFlow, PyTorch & Sigmoid Models (`01`–`07` scripts/notebooks, `Day5_All_Content.ipynb`, `support/`) |
| **Day 6** | `Day6/` | Hidden Layers, Shallow NNs & Customer Churn Lab (`07`–`13` scripts/notebooks, `Day6_All_Content.ipynb`, `support/`) |
| **Day 7** | `Day7/` | L1/L2 Regularization, Frobenius Norm & Hyperparameters (`01`–`06` scripts/notebooks, `Day7_All_Content.ipynb`, `Day7_Revision_and_Test.md`, `support/`) |
| **Day 8** | `Day8/` | Dropout, Early Stopping, Data Augmentation, Vanishing/Exploding Gradients & Gradient Checking (`01`–`04` notebooks, `Day8_All_Content.ipynb`, `support/`) |
| **Day 9** | `Day9/` | Batch Normalization, LayerNorm & Feature Standardization (`01`–`07` scripts/notebooks, `support/`) |
| **Day 10** | `Day10/` | Regularized PyTorch Capstones (`O01_t20_cricket`, `O02_SLA`, `O03_voltage`, `O04_ThermalCellRisk`) & CNN Faster R-CNN detection (`CNN_network/`) |
| **Day 11** | `Day11/` | Mini-Batch GD & Adam (`01`–`03` Python/TF/PyTorch labs), Exam Pattern (`pattern/`), RNNs/Transformers, CNNs/Grad-CAM, GANs & Diffusion (`support/`) |

---

## Day 10 Capstone Assignments & Checkpoints

Each folder under `Day10/Problem_Assignments/` contains the problem prompt (`Q.txt`), dataset (`.csv`), notebooks (`.ipynb`), practice notebook with traps & variations (`practice.ipynb`), and a modular Python solution (`.py`) with atomic PyTorch checkpoint saving & reload verification:

- **T20 Match Outcome:** `Day10/Problem_Assignments/O01_t20_cricket/t20_solution.py` (`T20OutcomeNet`, `t20_match_outcomes.csv`)
- **Microservice SLA Breach:** `Day10/Problem_Assignments/O02_SLA/sla_solution.py` (`SlaBreachNet`, `cloud_sla_breaches.csv`)
- **Grid Voltage Sag:** `Day10/Problem_Assignments/O03_voltage/grid_solution.py` (`GridSagNet`, `grid_sag_events.csv`)
- **Battery Thermal Risk:** `Day10/Problem_Assignments/O04_ThermalCellRisk/battery_solution.py` (`BatteryRiskNet`, `battery_pack_events.csv`)

---

## Day 11 Exam Pattern & Model Saving Template

Inside `Day11/codes/pattern/`:
- `Question.txt` — Practical exam specification (40 marks)
- `capstone_sla_todo.py` — Structured TODO starter template
- `solutions.py` — Complete solution preserving all `# TODO 1`–`# TODO 10` markers
- `model_saving.py` — Standalone PyTorch checkpoint saving & loading template (`state_dict`, full resumable checkpoint, atomic `.tmp` writes, and error handling)
- `requirements.txt` — Pattern dependencies and `venv` / `uv` setup reference

---

## Compiled MCQ Study Guides

- Root compiled study materials:
  - `all_mcqs.txt` — Day-wise compiled MCQs
  - `all_mcqs.pdf` — Formatted A4 PDF with embedded math formulas
  - `all_mcqs_slides.pptx` — Widescreen slides (Question → Answer & Explanation)
- Course archive folder: `MCQS/` (`CDAC_Deep_Learning_MCQ_Study_Guide.pdf`, `all_mcqs.txt`, `all_mcqs_slides.pptx`)

---

## Setup & Running Locally

### 1. Create & Activate Virtual Environment

**PowerShell (Windows):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Fast `uv` alternative:**
```powershell
uv venv .venv
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

### 2. Run Python Solutions & Notebooks

```powershell
# Example: Run Day 10 SLA solution (saves checkpoint under checkpoints/)
python Day10/Problem_Assignments/O02_SLA/sla_solution.py

# Example: Run Day 11 PyTorch Adam lab
python Day11/codes/03_adam_pytorch_lab.py

# Launch Jupyter for .ipynb notebooks
jupyter notebook
```

---

## Git Workflow

- **`upstream`:** `https://github.com/alilog/O10_cdac_DL_23_nov_2026.git`
- **`origin`:** `https://github.com/Abs6187/O10_cdac_DL_23_nov_2026.git`
- **`abiads`:** `https://github.com/Abiads/CDAC-Deep-Learning.git`

```powershell
git pull upstream main
git push origin main
```

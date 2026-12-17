# ArabiziSense — Cross-Lingual Code-Switching Analyzer (Option 1)

End-to-end NLP system for **Arabic–English / Franco-Arabic (Arabizi)** code-switched social media text:
1. **Word-level Language Identification (LID):** `Arabic`, `English`, `Other`
2. **Script & Variant Normalization:** Franco/Arabizi → Arabic script, dialect normalization, and English written in Arabic letters → English (`AR_ENGLISH`)
3. **Downstream Task:** Sentiment analysis (`positive`, `neutral`, `negative`)

See [docs/PROJECT_SPEC.md](docs/PROJECT_SPEC.md) for the complete Option 1 requirements, grading rubric, and checklist.

---

## Final Model Comparison (Test Set)

All models were trained and evaluated on the exact same leak-free splits (`data/processed/`), selected strictly on validation macro-F1:

| Model | Best Config (by Val) | LID Test Macro-F1 | Sentiment Test Macro-F1 | Avg Test Macro-F1 | Total Parameters | Train Time |
|---|---|---:|---:|---:|---:|---:|
| **Model 1:** Pure PyTorch Transformer *(2 separate encoders + Seq2Seq)* | LID: `chars=True`; Sent: `chars=False` | `0.910` | `0.723` *(0.750 w/ chars)* | `0.816` | `652,550` | `0.48 min` |
| **Model 2:** Fine-tuned `xlm-roberta-base` *(2 separate encoders)* | LID: `norm=False, chars=False`; Sent: `norm=True, chars=False` | **`0.955`** *(0.958 w/ norm)* | `0.789` | `0.872` | `555,501,318` | `3.52 min` |
| **Model 3:** Multitask `xlm-roberta-base` *(1 shared encoder + 2 heads)* | `norm=True, chars=True` (`lr=3e-5`, `w_lid=0.5`) | `0.948` | **`0.872`** | **`0.910`** | **`278,112,838`** | **`1.65 min`** |

### Key Findings
- **Multitask positive transfer:** Jointly training LID and Sentiment on one shared XLM-R encoder improved Sentiment test macro-F1 by **`+8.3` points** over separate fine-tuning (`0.789 → 0.872`, with `SESA-CSD = 0.931` and `franco_synthetic = 0.754`), confirmed across 3 random seeds (`0.833 ± 0.029` vs. `0.800 ± 0.031` baseline).
- **Efficiency:** Model 3 achieves the highest overall average F1 (`0.910`) with **50% fewer parameters** (`278.1M` vs. `555.5M`) and **53% less training time** than Model 2, running both tasks in a single forward pass.
- **Ablations:** Franco normalization + character-level CNN features consistently improved code-switched Sentiment on XLM-R, while switch-point error analysis confirmed accuracy drops right at intra-sentence switch boundaries across all models (`79.7%` Model 1, `88.1%` Model 2, `85.3%` Model 3 vs. `93.8%–96.8%` away from switch points).
- **Franco Normalizer (Seq2Seq from scratch):** `82.8%` word accuracy on `norm_val` / `43.8%` on `norm_test` (rule/lexicon normalizer: `84.9%` / `50.5%`).

---

## Self-Annotated Real-World Evaluation (OOD Test Set)

51 manually collected, anonymized code-switched posts (`38` Reddit + `13` WhatsApp, `850` tokens), independently annotated by 2 team members (**Sentiment Cohen's $\kappa = 0.6688$**, **LID Cohen's $\kappa = 0.9366$**, **Normalization exact match `82.7%`**) and adjudicated into `data/self_annotated/sentences.csv` and `tokens.csv` (`results/self_annotated_eval/comparison.csv`):

| Model | LID Macro-F1 | LID Switch-Point Acc | Sentiment Macro-F1 | Avg Macro-F1 |
|---|---:|---:|---:|---:|
| **Model 1:** Scratch Transformer | `0.886` | `80.0%` | `0.361` | `0.623` |
| **Model 2:** XLM-R Separate | **`0.928`** | **`90.4%`** | `0.383` | `0.656` |
| **Model 3:** Multitask XLM-R *(baseline)* | `0.902` | `86.4%` | `0.282` | `0.592` |
| **Model 3:** Multitask XLM-R *(best: norm + chars)* | `0.917` | `87.2%` | **`0.455`** | **`0.686`** |

- **Franco normalization on 552 real Franco tokens:** Rule/Lexicon = `44.9%`, Model 1 Seq2Seq = `40.4%`.
- **OOD domain-shift insight:** LID transfers cleanly (`0.886–0.928`), while Sentiment drops across all models on real noisy/sarcastic Franco compared to synthetic training data — where **Model 3 (`norm + chars`)** achieves the strongest generalization (`0.455` vs. `0.282` baseline and `0.383` Model 2).

---

## Repository Structure

```text
ArabiziSense/
├── README.md                              # Overview, final results, setup, and status
├── requirements.txt                       # Python dependencies
├── .gitignore                             # Excludes large XLM-R weights/tokenizers & temp files
│
├── docs/
│   └── PROJECT_SPEC.md                    # Complete Option 1 specification & rubric
│
├── app/
│   ├── app.py                             # Interactive Streamlit app (Analyze Text, Compare Models, Upload File)
│   └── inference.py                       # VRAM-safe lazy inference engine for Models 1, 2, 3 & normalizers
│
├── scripts/
│   ├── self_annotation_helper.py          # Prepare annotation sheets, validate labels, compute Cohen's kappa
│   └── evaluate_self_annotated.py         # Evaluate Models 1, 2, 3 + normalizers on self-annotated OOD test set
│
├── notebooks/
│   ├── 01_data_exploration.ipynb          # Step 1: Dataset quality checks & EDA visualizations
│   ├── 02_splits_and_preprocessing.ipynb  # Step 2: Leak-free group splits & Franco normalization
│   ├── 03_model1_transformer.ipynb        # Step 3 (Model 1): Pure PyTorch Transformer & Seq2Seq (no nn.Transformer*)
│   ├── 04_model2_xlmr.ipynb               # Step 4 (Model 2): Fine-tuned XLM-R + char features + ablations
│   └── 05_model3_multitask.ipynb          # Step 5 (Model 3): Shared XLM-R + joint LID & Sentiment heads
│
├── data/
│   ├── README.md                          # Dataset sources, sizes, licenses, and caveats
│   ├── raw/                               # Original datasets (language_id, sentiment, franco_normalization)
│   ├── splits/                            # Leak-free train / val / test splits
│   ├── processed/                         # Parallel ablation splits (with_franco_norm / without_franco_norm)
│   └── self_annotated/                    # Team annotation guidelines (+ annotated CSVs once completed)
│
└── results/
    ├── eda_figures/                       # 13 EDA visualizations from notebook 01
    ├── model1_transformer/                # Model 1 checkpoints, loss curves, hyperparam & ablation CSVs
    ├── model2_xlmr/                       # Model 2 loss curves, tokenizer plot, hyperparam & ablation CSVs
    ├── model3_multitask/                  # Model 3 loss curves, comparison chart, multiseed & ablation CSVs
    └── self_annotated_eval/               # 3-model + normalizer evaluation on the 51-post self-annotated set
```

> **Note on large checkpoints:** Multi-gigabyte pretrained weights (`.safetensors`, `results/model2_xlmr/*.pt`, `results/model3_multitask/*.pt`) are ignored via `.gitignore` and stored separately (e.g., Google Drive) for live demos. All notebooks auto-detect the repository root whether run locally or on Google Colab.

---

## Setup & Reproduction

```bash
pip install -r requirements.txt
```

Run notebooks in order (`01` → `05`). For `04_model2_xlmr.ipynb` and `05_model3_multitask.ipynb`, a GPU with ≥16 GB VRAM (e.g., Google Colab T4 / L4 / A100) is recommended.

### Interactive Streamlit App (Bonus 5.1)

Launch the interactive web application wired to all 3 trained models:

```bash
streamlit run app/app.py
```

Features:
- **Analyze Text:** Word-level LID chips with switch-point (`⚡`) markers, Franco / `AR_ENGLISH` normalization toggle, Model 1 Seq2Seq transliteration, sentiment confidence bars, and user feedback logging (`app/feedback_log.csv`).
- **Compare Models:** Runs the same input across Model 1, Model 2, and Model 3 with sentiment/token agreement summary and token-level disagreement breakdown.
- **Upload File:** Batch analysis of `.txt` or `.csv` files with downloadable results CSV.
- **VRAM-Safe Engine:** Lazy-loads heavy XLM-R models one at a time in FP16 so it runs smoothly on 4 GB GPUs (`~554 MB` for Model 3, `~1.1 GB` for Model 2, `~16 MB` for Model 1).

---

## Academic Integrity & Disclosures
- **Synthetic data disclosure:** `data/raw/sentiment/franco_egyptian_synthetic.csv` is an LLM-generated public dataset from `nancyahmed114/Egyptian-Arabizi-Sentiment-Analysis` (documented in [data/README.md](data/README.md)).
- **AI assistance disclosure:** AI coding assistants were used to assist with repository organization, debugging, and scaffolding; all code, experiments, and results were reviewed, executed, and verified by the team.

---

## Project Checklist
- [x] Data exploration, leak-free splits, and Franco/dialect/AR-English normalization (`01`, `02`)
- [x] Model 1: Pure PyTorch Transformer + Seq2Seq normalizer (`03`)
- [x] Model 2: Fine-tuned XLM-R + character features (`04`)
- [x] Model 3: Multitask XLM-R + unified 3-model comparison (`05`)
- [x] Self-annotated sample (`data/self_annotated/` — 51 posts, 850 tokens, Cohen's $\kappa$, and 3-model OOD evaluation — also satisfies **Bonus 5.3 Dataset Release**)
- [x] Interactive Streamlit web application connected to all 3 trained models (`app/app.py` — **Bonus 5.1**)
- [ ] 8-section written report, presentation slides, and live demo

# NLP Final Project — Option 1 Specification & Blueprint

> **Source:** Extracted directly from [NLP_Final_Project (2).pdf](file:///D:/coding/Nlp_Final_Project/NLP_Final_Project%20(2).pdf).  
> **Selected Option:** **Option 1 — Cross-Lingual Code-Switching Analyzer**

---

## 1. Team Formation & General Rules

- **Team size:** 4–5 members.
- **Project selection:** Each team selects ONE of the three project options (Option 1 chosen).
- **Dataset responsibility:** Teams selecting Option 1 are responsible for selecting a suitable dataset for their chosen task (no specific data URLs are provided in the PDF for Option 1).
- **Contribution rule:** All team members must contribute to implementation, experimentation, evaluation, and documentation.

---

## 2. Project Overview

Develop a complete end-to-end NLP system—from dataset selection and preprocessing, through model implementation and training, to evaluation, comparison, and reporting.

Teams selecting Option 1 must implement and compare **THREE** different modeling approaches (defined in Section 3.4 below).

---

## 3. Option 1: Cross-Lingual Code-Switching Analyzer

### 3.1 Project Description

Develop a system that takes social media text mixing languages (**Arabic and English**, or **Franco + dialect + English**) and performs **three tasks**:

1. **Word-level language identification (LID):** Tag each token as `Arabic`, `English`, or `Other / Named Entity`.
2. **Script and variant normalization:** Handle **Franco / Arabizi** (e.g., `"3ayez"`, `"7aga"`), **Arabic script**, **dialect spellings**, and **English written in Arabic letters**.
3. **Downstream task:** **Sentiment** or **toxicity detection** that stays robust on mixed-language text.

**Example:**
- **Input:** `"el movie كانت gamda gedan"`
- **Expected Output:**
  - A language tag for each token
  - Normalized forms of the Franco and dialect words
  - Predicted sentiment (or toxicity) of the sentence

### 3.2 Main Objectives

- Understand sequence labeling and how it differs from classification.
- Handle non-standard spelling, mixed scripts, and transliteration.
- Compare feature-based, recurrent, and pretrained multilingual approaches.
- Understand multitask learning with a shared encoder.
- Evaluate token-level and sentence-level performance, and analyze errors by where the language switch happens.

### 3.3 Dataset Requirements

- **Language identification:** The **LinCE benchmark** (includes MSA–Egyptian code-switching) or any other suitable dataset.
- **Downstream task:** A public Arabic or code-switched **sentiment** or **toxicity** dataset of your choice.
- **Self-annotated sample:** A small sample collected from public sources and annotated by the team, accompanied by **annotation guidelines**.

### 3.4 The Three Required Modeling Approaches (Implement All Three)

#### Model 1: Traditional Baseline Transformer Encoder Built from Scratch (for Tagging)
**Strict PyTorch Implementation Restrictions:**
- Must be implemented by the students using **PyTorch**.
- You **must implement** the following yourselves:
  - Attention mechanism
  - Multi-head attention
  - Encoder
  - Decoder
  - Masking operations (padding mask, causal mask)
- **Strictly FORBIDDEN:**
  - `nn.Transformer`
  - `nn.TransformerEncoder`
  - `nn.TransformerDecoder`
  - `nn.MultiheadAttention`
  - Loading an existing complete Transformer architecture and presenting it as your own implementation.
- **Allowed:** Existing tokenization libraries, standard PyTorch tensor/autograd/GPU operations (`nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, etc.).
- Must explain the architecture and demonstrate understanding of its individual components.

#### Model 2: Fine-Tuned Multilingual Encoder
- Fine-tune **XLM-R**, **mBERT**, or an **Arabic model** using **Hugging Face Transformers** separately for:
  1. Token-level language identification
  2. Downstream task (sentiment or toxicity)
- Use the model's own tokenizer and **explain how it splits Arabic and Arabizi (Franco) words**.

#### Model 3: Multitask Model
- **One shared encoder** with **two heads**:
  1. Language identification head
  2. Downstream task head (sentiment or toxicity)
- Trained **jointly**.
- Compare directly against the separately trained models from **Model 2**.

### 3.5 Required Ablations

Every relevant model/experiment should evaluate:
1. **With vs. without Franco / transliteration normalization.**
2. **With vs. without character-level features.**

### 3.6 Evaluation & Error Analysis (Option 1 Specific)

- **Metrics:**
  - **Token-level F1** for language identification.
  - **Macro-F1** for sentiment or toxicity.
- **Error Analysis:**
  - By **switch point** (within a sentence vs. between sentences).
  - By **script** (Arabic script vs. Franco).
  - By **dialect** where possible.
- **Reporting:** Quantitative tables and qualitative examples of both correct and incorrect predictions.

---

## 4. Common Technical Requirements (Mandatory Pipeline Steps)

### 4.1 Dataset Selection and Exploration
- Load and explore the selected datasets.
- Identify missing, duplicated, or incorrectly formatted samples.
- Provide visualizations explaining dataset characteristics.
- Explain any limitations or biases in the selected datasets.

### 4.2 Data Preprocessing
- Apply preprocessing appropriate for the task and language.
- **Caution:** Do **not** remove punctuation or normalize text blindly, especially when doing so can alter meaning (e.g., sentiment punctuation, numbers inside Franco like `3`, `7`, `2`, `5`).

### 4.3 Tokenization
- Implement or select an appropriate tokenizer for the from-scratch model and build its vocabulary from training data (handling `<unk>` and `<pad>` tokens).
- Use the pretrained model's tokenizer for Models 2 & 3.
- Explain the differences between the tokenization approaches used.

### 4.4 Model Training (For Each of the Three Models)
- Train or fine-tune using the training split.
- Monitor **training and validation loss**.
- Use an appropriate optimizer (e.g., Adam / AdamW).
- Experiment with relevant hyperparameters (tuned on validation, never test).
- Apply regularization techniques and **early stopping** where appropriate.
- Save the **best-performing model** checkpoint.
- Plot **training and validation loss curves**.

### 4.5 Model Evaluation
- Evaluate all three models using the appropriate metrics (`Token-level F1` for LID, `Macro-F1` for sentiment/toxicity).

### 4.6 Model Comparison and Analysis
Compare all three approaches across:
- Which model achieved the best results?
- How did the from-scratch Transformer compare with the pretrained/multitask models?
- How did the pretrained model compare with the multitask model?
- What effect did model architecture have on the outputs?
- How did training time and computational requirements differ?
- What were the main challenges encountered during training?
- What limitations were observed in each model?

Include quantitative tables and qualitative examples. *(Note from PDF: Understanding architectural differences and explaining experimental results are equally important as achieving the highest score.)*

---

## 5. Optional Extensions (BONUS)

These components are **optional** and credited as bonus points:

### 5.1 Interactive Application
- Web-based, desktop-based, or mobile-based app connected to your **actual trained models** (not hardcoded/predefined outputs).
- Suggested features:
  - Entering or uploading text
  - Selecting among the three implemented models
  - Submitting text for processing
  - Displaying generated outputs (LID tags, normalized text, sentiment/toxicity)
  - Comparing outputs across models
  - Providing appropriate user feedback

### 5.2 Documentation-Based Chatbot (RAG System)
- Write documentation explaining the application and its features as a knowledge base.
- Implement a Retrieval-Augmented Generation (RAG) retrieval pipeline grounded in that documentation.
- Allow users to ask questions about app instructions, model functionality, and features.
- Demonstrate the retrieval process and provide example Q&As.

### 5.3 Research Bonus (Option 1 Only — Pick One or More)
- **Zero-shot transfer:** Train on Arabic–English and test on an unseen language pair (e.g., Hindi–English or Spanish–English), then analyze what transfers.
- **Robustness study:** Generate synthetic code-switched text by swapping words with translations at controlled rates and measure performance degradation as the switching ratio rises.
- **Dataset release:** Publish your self-annotated sample with annotation guidelines and an **inter-annotator agreement score** (e.g., Cohen's kappa).

---

## 6. Deliverables & Report Requirements

### 6.1 Code & Presentation Deliverables
- Organized and documented **notebooks / repository**.
- Presentation (slides) + **live demonstration** covering:
  1. Selected NLP task
  2. Selected dataset(s)
  3. The three model architectures/approaches
  4. Training and evaluation results
  5. Live demonstration of outputs
  6. Comparison between the three models
  *(Plus app, RAG chatbot, and their documentation/demo if bonus extensions are implemented.)*
- **Individual oral discussion:** Each team member must explain their own part and the whole project, and answer follow-up questions.

### 6.2 Written Report Structure (8 Required Sections)
1. **Introduction**
2. **Dataset Description**
3. **Data Preprocessing**
4. **Model Architectures** *(explain all three models; include architectural diagrams where appropriate)*
5. **Model Training** *(training config, hyperparameters, train/val loss curves, training difficulties)*
6. **Model Evaluation** *(metrics, quantitative results, output examples, error analysis, quality discussion)*
7. **Model Comparison**
8. **Conclusion**
*(If optional extensions are implemented, add sections explaining the Interactive Application and the RAG Chatbot.)*

---

## 7. Grading Rubric (30 Points Total: Project 20 + Report 10)

| Component | Criterion | Points | What Earns Full Marks |
|---|---|---:|---|
| **Project** | Implementation | 4 | All three models or approaches are correctly implemented. |
| **Project** | Experiments & evaluation | 4 | Proper training (loss curves, early stopping, hyperparameter tuning), suitable metrics, quantitative & qualitative results for all three models. |
| **Project** | Cleanliness | 3 | Readable, organized, and documented notebooks and code; reproducible results. |
| **Project** | Look & presentation | 3 | Clean slides and visuals, clear story, good delivery, and a working live demo. |
| **Project** | Individual discussion | 6 | Each member explains their own part and the whole project, and answers follow-up questions confidently *(graded per member)*. |
| **Report** | Completeness | 4 | All required report sections, experiments, and results are present. |
| **Report** | Consistency | 3 | Numbers, terminology, and citations agree with each other and with the code. |
| **Report** | Coherence | 3 | Clear logical flow, and a model comparison well supported by the results. |
| **Total** | | **30** | **Project 20 + Report 10** *(Section 5 extensions credited as bonus)* |

---

## 8. Academic Integrity

- Plagiarism, unauthorized collaboration, and uncritical/blind use of generative AI tools are heavily penalized.
- **All AI-assisted work** (code, text, synthetic data, or analysis) **must be explicitly disclosed and properly cited** in the README and report.
- Every student must fully understand and be able to defend any submitted work during the individual discussion.

---

## 9. Recommended Project Repository Structure

*(Suggested layout tailored to satisfy all Option 1 deliverables cleanly and reproducibly.)*

```text
Nlp_Final_Project/
├── README.md                          # Overview, setup, reproduction steps, AI disclosure, contribution table
├── PROJECT_SPEC_OPTION1.md            # This specification & checklist
├── requirements.txt                   # Pinned dependencies for reproducibility
│
├── data/
│   ├── README.md                      # Dataset sources, sizes, licenses, caveats
│   ├── raw/                           # Original unmodified datasets (LID, Sentiment, Franco pairs)
│   ├── splits/                        # Leak-free train / val / test splits
│   ├── processed/
│   │   ├── without_franco_norm/       # Ablation A: raw cleaned text
│   │   └── with_franco_norm/          # Ablation B: Franco-normalized text
│   └── self_annotated/
│       ├── guidelines.md              # Team annotation rules + IAA methodology
│       ├── sentences.csv              # Hand-annotated sentences (sentence-level labels)
│       └── tokens.csv                 # Hand-annotated tokens (LID + normalized forms)
│
├── notebooks/
│   ├── 01_data_exploration.ipynb      # EDA, quality checks, distributions, switch-point stats, biases
│   ├── 02_preprocessing_splits.ipynb  # Group splits, Franco normalizer, augmentation, overlap checks
│   ├── 03_model1_scratch_transformer.ipynb  # Pure PyTorch Transformer + Seq2Seq normalizer + ablations
│   ├── 04_model2_pretrained_xlmr.ipynb      # Fine-tuned XLM-R/mBERT/Arabic + tokenizer analysis + ablations
│   ├── 05_model3_multitask_xlmr.ipynb       # Shared encoder + LID & Sentiment heads + comparison vs Model 2
│   └── 06_evaluation_and_comparison.ipynb   # Unified metrics, switch-point/script/dialect error analysis, self-annotated eval
│
├── results/
│   ├── figures/                       # EDA plots, loss curves, confusion matrices, comparison charts
│   ├── tables/                        # Hyperparameter search, ablations, cross-model comparison CSVs
│   └── checkpoints/                   # Saved best model weights + vocabularies
│
├── app/                               # [OPTIONAL BONUS 5.1 & 5.2]
│   ├── app.py                         # Interactive web UI wired to the 3 real trained models
│   ├── docs/                          # App & model documentation (RAG knowledge base)
│   └── rag_chatbot.py                 # Documentation-grounded RAG pipeline
│
└── report/
    ├── final_report.pdf               # 8-section technical report (+ bonus sections if applicable)
    └── slides.pdf                     # 5–7 min presentation + live demo script
```

---

## 10. Quick Readiness Checklist

- [ ] **Datasets:** LID dataset + Sentiment/Toxicity dataset + Franco normalization pairs + Self-annotated sample (`guidelines.md` + annotated CSVs)
- [ ] **EDA & Preprocessing:** Quality checks, EDA plots, bias notes, leak-free splits, normalization without blind punctuation stripping
- [ ] **Model 1 (From-Scratch PyTorch):** Custom attention, MHA, encoder, decoder, masks (no forbidden `nn.Transformer*` / `nn.MultiheadAttention`)
- [ ] **Model 2 (Pretrained Encoder):** Separate fine-tuned XLM-R / mBERT / Arabic models + subword tokenization analysis for Arabic vs. Arabizi
- [ ] **Model 3 (Multitask):** Shared encoder with joint LID + Sentiment/Toxicity heads, compared against Model 2
- [ ] **Ablations:** `(With vs. Without Franco norm)` × `(With vs. Without char-level features)`
- [ ] **Evaluation & Error Analysis:** Token-level F1 (LID), Macro-F1 (downstream), switch-point / script / dialect error analysis, qualitative examples
- [ ] **Deliverables:** Clean notebooks, `README.md`, 8-section Report, Slides + Live Demo, AI disclosures, Individual oral prep
- [ ] **Optional Bonus (if attempted):** Interactive App, RAG Chatbot, and/or Research Bonus (zero-shot transfer / robustness curve / dataset release with IAA)

# Self-Annotation Guidelines (Option 1)

## 1. Data Collection & Privacy Rules
- **Sources:** Public social media posts/comments only (e.g., public Reddit threads, YouTube comments, public Facebook/X posts) containing Arabic–English or Franco–Dialect–English code-switching.
- **Target size:** At least **50 sentences** (recommended: balance across Arabic+English, Franco+English, and English-written-in-Arabic-letters).
- **Privacy / Anonymization:** Remove all personal names, `@handles`, email addresses, phone numbers, and URLs before adding sentences to the dataset.

---

## 2. Token-Level Language Identification (`lang`)
Use the exact three canonical tags matching the project models:

| Tag | When to Use | Examples |
|---|---|---|
| `Arabic` | Standard/Dialect Arabic script **and** Franco (Arabizi) words | `كانت`, `جدا`, `3ayez`, `gamda`, `gedan`, `7aga`, `el` |
| `English` | English words **and** English words transliterated in Arabic letters | `movie`, `meeting`, `deadline`, `ميتنج`, `اوكي`, `لابتوب` |
| `Other` | Named entities (people/brands/places), punctuation, emojis, pure numbers, or other languages | `Egypt`, `Cairo`, `!`, `؟`, `😂`, `2026`, `merci` |

### Mixed Intra-Word Tokens
- If a single token mixes an Arabic prefix/article with an English stem (e.g., `el+meeting` written as `elmeeting` or `الميتنج`):
  - **Rule:** Label by the **stem** (`English`) and record the split/normalized form in `normalized` (`ال meeting`).
  - Keep a brief note if any ambiguous intra-word switches appear.

---

## 3. Token-Level Normalization (`normalized`)
- **Franco / Arabizi words:** Write in one consistent Egyptian/standard Arabic spelling (e.g., `3ayez` → `عايز`, `7aga` → `حاجة`, `gamda` → `جامدة`, `gedan` → `جدا`).
- **Dialect spellings / elongated Arabic:** Normalize stretched letters or dialectal variants consistently where helpful while preserving meaning (e.g., `جدااااا` → `جدا`).
- **English written in Arabic letters:** Normalize to the standard English word (e.g., `ميتنج` → `meeting`, `لابتوب` → `laptop`, `الميتنج` → `ال meeting`).
- **Plain English & `Other` tokens:** Leave unchanged (copy token as-is).

---

## 4. Sentence-Level Sentiment (`sentiment`)
Use the exact lowercase labels matching the project pipeline:
- `positive` — favorable attitude, praise, excitement, satisfaction.
- `negative` — criticism, frustration, complaint, disappointment.
- `neutral` — purely informational, factual questions, or balanced/ambiguous attitude.

Judge from the **writer's overall attitude**, not individual isolated words.

---

## 5. Inter-Annotator Agreement (IAA) Workflow
1. Collect at least **50 anonymized public sentences** into `data/self_annotated/raw_posts.txt` (one post per line, or `source<TAB>text`).
2. Run `python scripts/self_annotation_helper.py prepare` to generate `sentences_ann1.csv`, `tokens_ann1.csv`, `sentences_ann2.csv`, and `tokens_ann2.csv`.
3. **Two team members** independently label the **same 50 sentences** (without seeing each other's labels).
4. Run `python scripts/self_annotation_helper.py validate-iaa` to check label validity and compute **Cohen's kappa ($\kappa$)** for both sentence-level `sentiment` and token-level `lang`.
5. Resolve any disagreements together to produce the final adjudicated `sentences.csv` and `tokens.csv`.

"""VRAM-safe lazy-loading inference engine for ArabiziSense (Models 1, 2, and 3).

Supports:
- Model 1: Pure PyTorch Transformer (LID + Sentiment) & Seq2Seq Franco Normalizer
- Model 2: Fine-tuned XLM-R (separate LID & Sentiment encoders)
- Model 3: Multitask XLM-R (shared encoder + dual heads + optional char CNN)
- Rule/Lexicon + AR_ENGLISH normalizer from Notebook 02
"""

from __future__ import annotations

import gc
import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoModel,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_AMP = DEVICE == "cuda"

LID_LABELS = ["Arabic", "English", "Other"]
SENT_LABELS = ["positive", "neutral", "negative"]

PAD, UNK, BOS, EOS = 0, 1, 2, 3
MAX_WORDS, MAX_CHARS = 128, 20
D_CHAR = 64
WORDS_PER_CHUNK, MAX_LEN_LID, MAX_LEN_SENT = 40, 256, 128

TOKEN_RE = re.compile(r"\d+:\d+|\w+(?:['’]\w+)*|[^\w\s]", re.UNICODE)

MODEL_REGISTRY = {
    "model3": "Model 3 — Multitask XLM-R (Shared Encoder + Chars, Recommended)",
    "model2": "Model 2 — Fine-Tuned XLM-R (Separate LID & Sentiment)",
    "model1": "Model 1 — From-Scratch PyTorch Transformer",
}


@dataclass
class AnalysisResult:
    raw_text: str
    model_key: str
    model_label: str
    tokens: list[dict[str, Any]]
    normalized_rule: str
    normalized_seq2seq: str
    sentiment: str
    probabilities: dict[str, float]
    num_switches: int
    latency_ms: float


# ---------- Preprocessing & Rule/Lexicon + AR_ENGLISH Normalizer (Notebook 02) ----------
def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = text.replace("#", " ").replace("_", " ")
    text = re.sub(r"[ً-ٰٟـ]", "", text)
    text = re.sub(r"[إأآ]", "ا", text).replace("ى", "ي")
    text = re.sub(r"([ء-ي])\1{2,}", r"\1", text)
    text = re.sub(r"([a-z])\1{2,}", r"\1\1", text)
    return " ".join(text.split())


def tokenize_display(text: str) -> list[str]:
    tokens = TOKEN_RE.findall(str(text).strip())
    return tokens if tokens else ["."]


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)


class RuleNormalizer:
    """Exact training-only lexicon + Franco digit rules + AR_ENGLISH mapping from Notebook 02."""

    def __init__(self) -> None:
        articles = {"el", "al", "il", "l"}
        self.fixed = {**{a: "ال" for a in articles}, "w": "و", "we": "و"}

        def merge_articles(words: list[str]) -> list[tuple[str, bool]]:
            out, art = [], False
            for w in words:
                if w in articles:
                    art = True
                    continue
                out.append((w, art))
                art = False
            return out

        votes: dict[str, Counter] = defaultdict(Counter)
        norm_train = DATA / "splits" / "norm_train.csv"
        if norm_train.exists():
            for r in _read_csv(norm_train).itertuples():
                src, tgt = merge_articles(clean_text(r.arabizi).split()), clean_text(r.arabic).split()
                if len(src) == len(tgt):
                    for (s, art), t in zip(src, tgt):
                        if art:
                            if not t.startswith("ال"):
                                continue
                            t = t[2:]
                        if t:
                            votes[s][t] += 1
        self.lexicon = {s: c.most_common(1)[0][0] for s, c in votes.items()}
        self.lexicon.update(self.fixed)

        seen: dict[str, Counter] = defaultdict(Counter)
        lid_train = DATA / "splits" / "lid_train.csv"
        if lid_train.exists():
            df_lid = _read_csv(lid_train)
            for tok, lang in zip(df_lid.token, df_lid.lang):
                seen[clean_text(tok)][lang] += 1
        self.english = {w for w, c in seen.items() if c["English"] > c["Arabic"]}

        self.multi = [
            ("3'", "غ"), ("7'", "خ"), ("sh", "ش"), ("ch", "ش"), ("kh", "خ"),
            ("gh", "غ"), ("th", "ث"), ("ee", "ي"), ("oo", "و"), ("ou", "و"),
        ]
        self.single = dict(zip("23456789", ["ء", "ع", "ش", "خ", "ط", "ح", "ق", "ص"]))
        self.single.update(dict(zip("btjghdrzsfqklmnhwy", "بتججهدرزسفقكلمنهوي")))
        self.single.update({"a": "ا", "e": "", "i": "ي", "o": "و", "u": "و", "c": "ك", "p": "ب", "v": "ف", "x": "كس"})

        self.ar_english = dict(pair.split(":") for pair in (
            "ميتنج:meeting ميتنغ:meeting ميتينج:meeting ميتينغ:meeting اوكي:ok اوكيه:ok ثانكس:thanks "
            "بليز:please لابتوب:laptop موبايل:mobile كمبيوتر:computer انترنت:internet اونلاين:online اوفلاين:offline "
            "ابديت:update ايميل:email باسورد:password اكونت:account لينك:link فيديو:video جروب:group بروجكت:project "
            "بروجيكت:project تاسك:task ديدلاين:deadline برزنتيشن:presentation بريزنتيشن:presentation "
            "انترفيو:interview كورس:course سيشن:session فيدباك:feedback شوبينج:shopping ويكند:weekend "
            "ويكيند:weekend لايك:like كومنت:comment ستوري:story"
        ).split())

    def _by_rules(self, word: str) -> str:
        start = "ا" if word[0] in "aei" else ""
        if start:
            word = word[1:]
        for lat, ar in self.multi:
            word = word.replace(lat, ar)
        return start + "".join(self.single.get(ch, ch) for ch in word)

    def _arabic_english(self, word: str) -> str:
        if word in self.ar_english:
            return self.ar_english[word]
        if word.startswith("ال") and word[2:] in self.ar_english:
            return "ال " + self.ar_english[word[2:]]
        return word

    def normalize_word(self, raw_word: str) -> str:
        word = clean_text(raw_word)
        if not word:
            return raw_word
        if self._arabic_english(word) != word:
            return self._arabic_english(word)
        if word in self.fixed:
            return self.fixed[word]
        if not re.fullmatch(r"[a-z23456789']+", word) or not re.search(r"[a-z]", word):
            return word
        for form in (word, re.sub(r"(.)\1+$", r"\1", word)):
            if form in self.english:
                return word
            if form in self.lexicon:
                return self.lexicon[form]
        if re.search(r"[23579]", word) and not re.fullmatch(r"\d+(st|nd|rd|th|s|k|m)?|[a-z]{1,2}\d+", word):
            return self._by_rules(word)
        return word

    def normalize_text(self, text: str) -> str:
        out = " ".join(self.normalize_word(w) for w in clean_text(text).split())
        return re.sub(r"(^| )ال (?=[\u0621-\u064A])", r"\1ال", out)


# ---------- Model 1: Pure PyTorch Transformer & Seq2Seq (Notebook 03) ----------
def _attention(q, k, v, mask=None, dropout=None):
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = F.softmax(scores, dim=-1)
    if dropout is not None:
        weights = dropout(weights)
    return weights @ v


class _MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        self.h, self.d_k = n_heads, d_model // n_heads
        self.q, self.k, self.v, self.out = (nn.Linear(d_model, d_model) for _ in range(4))
        self.drop = nn.Dropout(dropout)

    def split(self, x):
        B, L, _ = x.shape
        return x.view(B, L, self.h, self.d_k).transpose(1, 2)

    def forward(self, query, key, value, mask):
        x = _attention(self.split(self.q(query)), self.split(self.k(key)), self.split(self.v(value)), mask, self.drop)
        x = x.transpose(1, 2).reshape(query.size(0), query.size(1), -1)
        return self.out(x)


def _padding_mask(ids):
    return (ids != PAD)[:, None, None, :]


def _causal_mask(ids):
    L = ids.size(1)
    lower = torch.tril(torch.ones(L, L, dtype=torch.bool, device=ids.device))
    return _padding_mask(ids) & lower


def _positional_encoding(length, d_model):
    pos = torch.arange(length).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
    pe = torch.zeros(length, d_model)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe


class _FeedForward(nn.Sequential):
    def __init__(self, d_model, d_ff, dropout):
        super().__init__(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))


class _EncoderLayer(nn.Module):
    def __init__(self, d, h, d_ff, p):
        super().__init__()
        self.attn, self.ff = _MultiHeadAttention(d, h, p), _FeedForward(d, d_ff, p)
        self.n1, self.n2, self.drop = nn.LayerNorm(d), nn.LayerNorm(d), nn.Dropout(p)

    def forward(self, x, mask):
        y = self.n1(x)
        x = x + self.drop(self.attn(y, y, y, mask))
        return x + self.drop(self.ff(self.n2(x)))


class _DecoderLayer(nn.Module):
    def __init__(self, d, h, d_ff, p):
        super().__init__()
        self.self_attn = _MultiHeadAttention(d, h, p)
        self.cross_attn = _MultiHeadAttention(d, h, p)
        self.ff = _FeedForward(d, d_ff, p)
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(p)

    def forward(self, x, memory, self_mask, memory_mask):
        y = self.n1(x)
        x = x + self.drop(self.self_attn(y, y, y, self_mask))
        x = x + self.drop(self.cross_attn(self.n2(x), memory, memory, memory_mask))
        return x + self.drop(self.ff(self.n3(x)))


class _CharFeaturesM1(nn.Module):
    def __init__(self, n_chars, d_model, d_char=32):
        super().__init__()
        self.emb = nn.Embedding(n_chars, d_char, padding_idx=PAD)
        self.conv = nn.Conv1d(d_char, d_model, kernel_size=3, padding=1)

    def forward(self, chars):
        B, L, C = chars.shape
        flat = chars.view(B * L, C)
        x = self.conv(self.emb(flat).transpose(1, 2))
        x = x.masked_fill((flat == PAD).unsqueeze(1), -1e4).amax(dim=2)
        x = x.masked_fill((flat == PAD).all(1, keepdim=True), 0.0)
        return F.gelu(x).view(B, L, -1)


class _TransformerModel(nn.Module):
    def __init__(self, n_words, n_chars, n_labels, token_task, use_chars, d=128, heads=4, layers=2, d_ff=256, p=0.2):
        super().__init__()
        self.token_task, self.use_chars = token_task, use_chars
        self.word_emb = nn.Embedding(n_words, d, padding_idx=PAD)
        if use_chars:
            self.char = _CharFeaturesM1(n_chars, d)
        self.register_buffer("pe", _positional_encoding(MAX_WORDS, d))
        self.layers = nn.ModuleList([_EncoderLayer(d, heads, d_ff, p) for _ in range(layers)])
        self.norm, self.drop = nn.LayerNorm(d), nn.Dropout(p)
        self.head = nn.Linear(d, n_labels)

    def forward(self, words, chars):
        x = self.word_emb(words) * math.sqrt(self.word_emb.embedding_dim)
        if self.use_chars:
            x = x + self.char(chars)
        x = self.drop(x + self.pe[:words.size(1)])
        mask = _padding_mask(words)
        for layer in self.layers:
            x = layer(x, mask)
        x = self.norm(x)
        if not self.token_task:
            keep = (words != PAD).unsqueeze(-1)
            x = (x * keep).sum(1) / keep.sum(1).clamp(min=1)
        return self.head(self.drop(x))


class _Seq2Seq(nn.Module):
    def __init__(self, n_src, n_tgt, d=128, heads=4, layers=2, d_ff=256, p=0.1):
        super().__init__()
        self.src = nn.Embedding(n_src, d, padding_idx=PAD)
        self.tgt = nn.Embedding(n_tgt, d, padding_idx=PAD)
        self.register_buffer("pe", _positional_encoding(256, d))
        self.enc = nn.ModuleList([_EncoderLayer(d, heads, d_ff, p) for _ in range(layers)])
        self.dec = nn.ModuleList([_DecoderLayer(d, heads, d_ff, p) for _ in range(layers)])
        self.n_enc, self.n_dec, self.out, self.scale = nn.LayerNorm(d), nn.LayerNorm(d), nn.Linear(d, n_tgt), math.sqrt(d)

    def encode(self, src):
        x = self.src(src) * self.scale + self.pe[:src.size(1)]
        for layer in self.enc:
            x = layer(x, _padding_mask(src))
        return self.n_enc(x)

    def decode(self, tgt, memory, src):
        x = self.tgt(tgt) * self.scale + self.pe[:tgt.size(1)]
        for layer in self.dec:
            x = layer(x, memory, _causal_mask(tgt), _padding_mask(src))
        return self.out(self.n_dec(x))


# ---------- Model 3: Multitask XLM-R (Notebook 05) ----------
class _CharFeaturesM3(nn.Module):
    def __init__(self, n_chars, d_out, d_emb=32):
        super().__init__()
        self.emb = nn.Embedding(n_chars, d_emb, padding_idx=0)
        self.conv = nn.Conv1d(d_emb, d_out, kernel_size=3, padding=1)

    def forward(self, chars):
        B, W, C = chars.shape
        flat = chars.reshape(B * W, C)
        x = self.conv(self.emb(flat).transpose(1, 2))
        x = x.masked_fill((flat == 0).unsqueeze(1), -1e4).amax(dim=2)
        x = x.masked_fill((flat == 0).all(1, keepdim=True), 0.0)
        return F.gelu(x).view(B, W, -1)


class _MultiTaskXLMR(nn.Module):
    def __init__(self, model_name, n_lid=3, n_sent=3, use_chars=False, n_chars=0, dropout=0.1):
        super().__init__()
        self.use_chars = use_chars
        try:
            self.base = AutoModel.from_pretrained(model_name, add_pooling_layer=False, local_files_only=True)
        except OSError:
            self.base = AutoModel.from_pretrained(model_name, add_pooling_layer=False)
        H = self.base.config.hidden_size
        in_dim = H + (D_CHAR if use_chars else 0)
        if use_chars:
            self.char = _CharFeaturesM3(n_chars, D_CHAR)
        self.drop = nn.Dropout(dropout)
        self.lid_head = nn.Linear(in_dim, n_lid)
        self.sent_dense = nn.Linear(in_dim, H)
        self.sent_out = nn.Linear(H, n_sent)

    def forward(self, task, input_ids, attention_mask, chars=None, widx=None, wmask=None):
        h = self.base(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if task == "lid":
            if self.use_chars:
                cf = self.char(chars).to(h.dtype)
                idx = widx.clamp(min=0).unsqueeze(-1).expand(-1, -1, cf.size(-1))
                g = torch.gather(cf, 1, idx) * (widx >= 0).unsqueeze(-1)
                feat = torch.cat([h, g], dim=-1)
            else:
                feat = h
            return self.lid_head(self.drop(feat))
        if self.use_chars:
            cf = self.char(chars).to(h.dtype)
            m = wmask.unsqueeze(-1)
            mean = (cf * m).sum(1) / m.sum(1).clamp(min=1)
            feat = torch.cat([h[:, 0], mean], dim=-1)
        else:
            feat = h[:, 0]
        return self.sent_out(self.drop(torch.tanh(self.sent_dense(self.drop(feat)))))


def _first_pieces(word_ids: list[int | None]) -> list[int]:
    out, prev = [], None
    for w in word_ids:
        out.append(w if (w is not None and w != prev) else -1)
        prev = w
    return out


def compute_switch_flags(langs: list[str]) -> list[bool]:
    prev, flags = None, []
    for lang in langs:
        flags.append(lang != "Other" and prev is not None and lang != prev)
        if lang != "Other":
            prev = lang
    return flags


# ---------- Unified Lazy Engine (VRAM-Safe for 4 GB GPUs) ----------
class ArabiziSenseEngine:
    """Manages rule normalizer, lightweight Model 1, and single-slot heavy XLM-R models."""

    def __init__(self) -> None:
        self.normalizer = RuleNormalizer()
        self._m1: dict[str, Any] | None = None
        self._heavy_key: str | None = None
        self._heavy_obj: dict[str, Any] | None = None

    @staticmethod
    def available_models() -> dict[str, bool]:
        return {
            "model3": (RESULTS / "model3_multitask" / "best_multitask_chars.pt").exists()
                      and (RESULTS / "model3_multitask" / "tokenizer").exists(),
            "model2": (RESULTS / "model2_xlmr" / "best_lid").exists()
                      and (RESULTS / "model2_xlmr" / "best_sent").exists(),
            "model1": (RESULTS / "model1_transformer" / "best_lid.pt").exists()
                      and (RESULTS / "model1_transformer" / "best_sent.pt").exists(),
        }

    def _ensure_model1(self) -> dict[str, Any]:
        if self._m1 is not None:
            return self._m1
        ck_lid = torch.load(RESULTS / "model1_transformer/best_lid.pt", map_location=DEVICE, weights_only=False)
        m_lid = _TransformerModel(
            len(ck_lid["word_vocab"]), len(ck_lid["char_vocab"]), 3,
            token_task=True, use_chars=ck_lid["use_chars"], **ck_lid["config"]
        ).to(DEVICE)
        m_lid.load_state_dict(ck_lid["state"]); m_lid.eval()

        ck_sent = torch.load(RESULTS / "model1_transformer/best_sent.pt", map_location=DEVICE, weights_only=False)
        m_sent = _TransformerModel(
            len(ck_sent["word_vocab"]), len(ck_sent["char_vocab"]), 3,
            token_task=False, use_chars=ck_sent["use_chars"], **ck_sent["config"]
        ).to(DEVICE)
        m_sent.load_state_dict(ck_sent["state"]); m_sent.eval()

        norm_bundle = None
        norm_path = RESULTS / "model1_transformer/best_normalizer.pt"
        if norm_path.exists():
            ck_n = torch.load(norm_path, map_location=DEVICE, weights_only=False)
            m_norm = _Seq2Seq(len(ck_n["src_vocab"]), len(ck_n["tgt_vocab"])).to(DEVICE)
            m_norm.load_state_dict(ck_n["state"]); m_norm.eval()
            norm_bundle = {
                "model": m_norm,
                "src_vocab": ck_n["src_vocab"],
                "itos": {i: c for c, i in ck_n["tgt_vocab"].items()},
            }

        self._m1 = {
            "lid": m_lid, "lid_meta": ck_lid,
            "sent": m_sent, "sent_meta": ck_sent,
            "norm": norm_bundle,
        }
        return self._m1

    def _release_heavy(self) -> None:
        if self._heavy_obj is not None:
            self._heavy_obj.clear()
            self._heavy_obj = None
            self._heavy_key = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _ensure_heavy(self, key: str) -> dict[str, Any]:
        if self._heavy_key == key and self._heavy_obj is not None:
            return self._heavy_obj
        self._release_heavy()

        if key == "model3":
            tok = AutoTokenizer.from_pretrained(RESULTS / "model3_multitask/tokenizer")
            ck = torch.load(RESULTS / "model3_multitask/best_multitask_chars.pt", map_location="cpu", weights_only=False)
            cv = ck["char_vocab"]
            model = _MultiTaskXLMR(
                ck["model_name"], n_lid=3, n_sent=3,
                use_chars=ck["use_chars"], n_chars=(len(cv) + 2) if ck["use_chars"] else 0,
            )
            model.load_state_dict(ck["state"])
            if USE_AMP:
                model = model.half()
            model = model.to(DEVICE).eval()
            self._heavy_obj = {"model": model, "tok": tok, "cv": cv, "use_chars": ck["use_chars"], "use_norm": ck["franco_norm"]}
            self._heavy_key = "model3"
        elif key == "model2":
            lid_dir = RESULTS / "model2_xlmr/best_lid"
            sent_dir = RESULTS / "model2_xlmr/best_sent"
            tok_lid = AutoTokenizer.from_pretrained(lid_dir)
            tok_sent = AutoTokenizer.from_pretrained(sent_dir)
            m_lid = AutoModelForTokenClassification.from_pretrained(lid_dir)
            m_sent = AutoModelForSequenceClassification.from_pretrained(sent_dir)
            if USE_AMP:
                m_lid = m_lid.half()
                m_sent = m_sent.half()
            self._heavy_obj = {
                "lid": m_lid.to(DEVICE).eval(), "tok_lid": tok_lid,
                "sent": m_sent.to(DEVICE).eval(), "tok_sent": tok_sent,
            }
            self._heavy_key = "model2"
        else:
            raise ValueError(f"Unknown heavy model key: {key}")
        return self._heavy_obj

    @torch.no_grad()
    def _seq2seq_normalize_word(self, raw_word: str, lang: str) -> str:
        low = clean_text(raw_word)
        if lang != "Arabic" or not re.fullmatch(r"[a-z23456789'’]+", low) or not re.search(r"[a-z]", low):
            return raw_word
        m1 = self._ensure_model1()
        nb = m1["norm"]
        if nb is None:
            return raw_word
        sv, itos, model = nb["src_vocab"], nb["itos"], nb["model"]
        src = torch.tensor([[sv.get(c, UNK) for c in low[:80]]], device=DEVICE)
        mem = model.encode(src)
        out = torch.tensor([[BOS]], device=DEVICE)
        for _ in range(40):
            nxt = model.decode(out, mem, src)[:, -1].argmax(-1)
            if nxt.item() == EOS:
                break
            out = torch.cat([out, nxt[:, None]], dim=1)
        return "".join(itos.get(i, "") for i in out[0, 1:].tolist()) or raw_word

    @torch.no_grad()
    def _run_model1(self, raw_text: str, raw_tokens: list[str]) -> tuple[list[str], str, dict[str, float]]:
        m1 = self._ensure_model1()
        ck_l, m_lid = m1["lid_meta"], m1["lid"]
        wv, cv = ck_l["word_vocab"], ck_l["char_vocab"]
        lid_in = [self.normalizer.normalize_word(w) if ck_l["franco_norm"] else (clean_text(w) or w) for w in raw_tokens]

        lid_preds = []
        for i in range(0, len(lid_in), MAX_WORDS):
            chunk = lid_in[i:i + MAX_WORDS]
            w_ids = torch.tensor([[wv.get(x.lower(), UNK) for x in chunk]], device=DEVICE)
            c_ids = torch.tensor([[[cv.get(ch, UNK) for ch in x.lower()[:MAX_CHARS]] + [PAD] * (MAX_CHARS - len(x.lower()[:MAX_CHARS])) for x in chunk]], device=DEVICE)
            preds = m_lid(w_ids, c_ids)[0].argmax(-1).cpu().tolist()
            lid_preds.extend(LID_LABELS[p] for p in preds)

        ck_s, m_sent = m1["sent_meta"], m1["sent"]
        wv_s, cv_s = ck_s["word_vocab"], ck_s["char_vocab"]
        sent_words = re.findall(r"[\w']+|[^\w\s]", clean_text(raw_text))[:MAX_WORDS] or ["."]
        w_ids = torch.tensor([[wv_s.get(x.lower(), UNK) for x in sent_words]], device=DEVICE)
        c_ids = torch.tensor([[[cv_s.get(ch, UNK) for ch in x.lower()[:MAX_CHARS]] + [PAD] * (MAX_CHARS - len(x.lower()[:MAX_CHARS])) for x in sent_words]], device=DEVICE)
        probs = F.softmax(m_sent(w_ids, c_ids)[0].float(), dim=-1).cpu().tolist()
        prob_map = dict(zip(SENT_LABELS, probs))
        return lid_preds, SENT_LABELS[int(max(range(3), key=lambda i: probs[i]))], prob_map

    @torch.no_grad()
    def _run_model2(self, raw_text: str, raw_tokens: list[str], apply_norm: bool) -> tuple[list[str], str, dict[str, float]]:
        h = self._ensure_heavy("model2")
        tok_lid, m_lid = h["tok_lid"], h["lid"]
        lid_in = [clean_text(w) or w for w in raw_tokens]
        lid_preds = []
        for i in range(0, len(lid_in), WORDS_PER_CHUNK):
            chunk = lid_in[i:i + WORDS_PER_CHUNK]
            enc = tok_lid(chunk, is_split_into_words=True, truncation=True, max_length=MAX_LEN_LID, return_tensors="pt")
            logits = m_lid(input_ids=enc["input_ids"].to(DEVICE), attention_mask=enc["attention_mask"].to(DEVICE)).logits[0].float()
            best = logits.argmax(-1).cpu().tolist()
            pred_w = ["Arabic"] * len(chunk)
            prev = None
            for j, w_id in enumerate(enc.word_ids(0)):
                if w_id is not None and w_id != prev:
                    pred_w[w_id] = LID_LABELS[best[j]]
                prev = w_id
            lid_preds.extend(pred_w)

        tok_sent, m_sent = h["tok_sent"], h["sent"]
        sent_in = self.normalizer.normalize_text(raw_text) if apply_norm else clean_text(raw_text)
        enc = tok_sent(sent_in, truncation=True, max_length=MAX_LEN_SENT, return_tensors="pt")
        logits = m_sent(input_ids=enc["input_ids"].to(DEVICE), attention_mask=enc["attention_mask"].to(DEVICE)).logits[0].float()
        probs = F.softmax(logits, dim=-1).cpu().tolist()
        prob_map = dict(zip(SENT_LABELS, probs))
        return lid_preds, SENT_LABELS[int(max(range(3), key=lambda i: probs[i]))], prob_map

    @torch.no_grad()
    def _run_model3(self, raw_text: str, raw_tokens: list[str], apply_norm: bool) -> tuple[list[str], str, dict[str, float]]:
        h = self._ensure_heavy("model3")
        model, tok, cv, use_chars = h["model"], h["tok"], h["cv"], h["use_chars"]

        def char_extra(words: list[str], word_ids: list[int | None], seq_len: int) -> dict[str, torch.Tensor]:
            if not use_chars:
                return {}
            W = max(1, len(words))
            chars = torch.zeros((1, W, MAX_CHARS), dtype=torch.long)
            for wi, w in enumerate(words):
                ids = [cv.get(ch, 1) for ch in w.lower()[:MAX_CHARS]]
                chars[0, wi, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            fp = _first_pieces(word_ids)
            widx = torch.full((1, seq_len), -1, dtype=torch.long)
            widx[0, :len(fp)] = torch.tensor(fp, dtype=torch.long)
            wmask = torch.zeros((1, W), dtype=torch.bool)
            for wi in fp:
                if wi >= 0:
                    wmask[0, wi] = True
            return {"chars": chars.to(DEVICE), "widx": widx.to(DEVICE), "wmask": wmask.to(DEVICE)}

        lid_in = [self.normalizer.normalize_word(w) if apply_norm else (clean_text(w) or w) for w in raw_tokens]
        lid_in = [w if str(w).strip() else "." for w in lid_in]
        lid_preds = []
        for i in range(0, len(lid_in), WORDS_PER_CHUNK):
            chunk = lid_in[i:i + WORDS_PER_CHUNK]
            enc = tok(chunk, is_split_into_words=True, truncation=True, max_length=MAX_LEN_LID, return_tensors="pt")
            ids, mask = enc["input_ids"].to(DEVICE), enc["attention_mask"].to(DEVICE)
            extra = char_extra(chunk, enc.word_ids(0), ids.size(1))
            logits = model("lid", input_ids=ids, attention_mask=mask, **extra)[0].float()
            best = logits.argmax(-1).cpu().tolist()
            pred_w = ["Arabic"] * len(chunk)
            prev = None
            for j, w_id in enumerate(enc.word_ids(0)):
                if w_id is not None and w_id != prev:
                    pred_w[w_id] = LID_LABELS[best[j]]
                prev = w_id
            lid_preds.extend(pred_w)

        sent_in = self.normalizer.normalize_text(raw_text) if apply_norm else clean_text(raw_text)
        enc = tok(sent_in, truncation=True, max_length=MAX_LEN_SENT, return_tensors="pt")
        wids = enc.word_ids(0)
        spans = {}
        for w in wids:
            if w is not None and w not in spans:
                sp = enc.word_to_chars(0, w)
                spans[w] = sent_in[sp.start:sp.end]
        words = [spans[w] for w in sorted(spans)] or ["."]
        ids, mask = enc["input_ids"].to(DEVICE), enc["attention_mask"].to(DEVICE)
        extra = char_extra(words, wids, ids.size(1))
        logits = model("sent", input_ids=ids, attention_mask=mask, **extra)[0].float()
        probs = F.softmax(logits, dim=-1).cpu().tolist()
        prob_map = dict(zip(SENT_LABELS, probs))
        return lid_preds, SENT_LABELS[int(max(range(3), key=lambda i: probs[i]))], prob_map

    def analyze(self, text: str, model_key: str = "model3", apply_norm: bool = True, run_seq2seq: bool = True) -> AnalysisResult:
        t0 = time.perf_counter()
        raw_tokens = tokenize_display(text)

        if model_key == "model3":
            langs, sentiment, probs = self._run_model3(text, raw_tokens, apply_norm)
        elif model_key == "model2":
            langs, sentiment, probs = self._run_model2(text, raw_tokens, apply_norm)
        elif model_key == "model1":
            langs, sentiment, probs = self._run_model1(text, raw_tokens)
        else:
            raise ValueError(f"Unsupported model_key: {model_key}")

        switches = compute_switch_flags(langs)
        token_rows = []
        seq_words = []
        for tok, lang, is_sw in zip(raw_tokens, langs, switches):
            r_norm = self.normalizer.normalize_word(tok) if lang != "Other" else tok
            s_norm = self._seq2seq_normalize_word(tok, lang) if run_seq2seq else r_norm
            seq_words.append(s_norm)
            token_rows.append({
                "token": tok,
                "lang": lang,
                "is_switch": is_sw,
                "rule_norm": r_norm,
                "seq2seq_norm": s_norm,
            })

        norm_rule = self.normalizer.normalize_text(text)
        norm_seq = re.sub(r"(^| )ال (?=[\u0621-\u064A])", r"\1ال", " ".join(seq_words))
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return AnalysisResult(
            raw_text=text,
            model_key=model_key,
            model_label=MODEL_REGISTRY[model_key],
            tokens=token_rows,
            normalized_rule=norm_rule,
            normalized_seq2seq=norm_seq,
            sentiment=sentiment,
            probabilities=probs,
            num_switches=sum(switches),
            latency_ms=latency_ms,
        )

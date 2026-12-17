"""Evaluate Model 1 (Scratch Transformer + Seq2Seq), Model 2 (XLM-R Separate),
and Model 3 (Multitask XLM-R) on the team's adjudicated self-annotated sample.
"""

import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModel,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SELF_DIR = DATA / "self_annotated"
OUT = ROOT / "results" / "self_annotated_eval"
OUT.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LID_LABELS = ["Arabic", "English", "Other"]
SENT_LABELS = ["positive", "neutral", "negative"]

PAD, UNK, BOS, EOS = 0, 1, 2, 3
MAX_WORDS, MAX_CHARS = 128, 20
D_CHAR = 64
WORDS_PER_CHUNK, MAX_LEN_LID, MAX_LEN_SENT = 40, 256, 128


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)


# ---------- Exact Preprocessing & Rule/Lexicon Normalizer from Notebook 02 ----------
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


def build_rule_normalizer():
    articles = {"el", "al", "il", "l"}
    fixed = {**{a: "ال" for a in articles}, "w": "و", "we": "و"}

    def merge_articles(words):
        out, art = [], False
        for w in words:
            if w in articles:
                art = True
                continue
            out.append((w, art))
            art = False
        return out

    votes = defaultdict(Counter)
    for r in read_csv(DATA / "splits" / "norm_train.csv").itertuples():
        src, tgt = merge_articles(clean_text(r.arabizi).split()), clean_text(r.arabic).split()
        if len(src) == len(tgt):
            for (s, art), t in zip(src, tgt):
                if art:
                    if not t.startswith("ال"):
                        continue
                    t = t[2:]
                if t:
                    votes[s][t] += 1
    lexicon = {s: c.most_common(1)[0][0] for s, c in votes.items()}
    lexicon.update(fixed)

    seen = defaultdict(Counter)
    lid_tr = read_csv(DATA / "splits" / "lid_train.csv")
    for tok, lang in zip(lid_tr.token, lid_tr.lang):
        seen[clean_text(tok)][lang] += 1
    english = {w for w, c in seen.items() if c["English"] > c["Arabic"]}

    multi = [("3'", "غ"), ("7'", "خ"), ("sh", "ش"), ("ch", "ش"), ("kh", "خ"), ("gh", "غ"),
             ("th", "ث"), ("ee", "ي"), ("oo", "و"), ("ou", "و")]
    single = dict(zip("23456789", ["ء", "ع", "ش", "خ", "ط", "ح", "ق", "ص"]))
    single.update(dict(zip("btjghdrzsfqklmnhwy", "بتججهدرزسفقكلمنهوي")))
    single.update({"a": "ا", "e": "", "i": "ي", "o": "و", "u": "و", "c": "ك", "p": "ب", "v": "ف", "x": "كس"})

    ar_english = dict(pair.split(":") for pair in (
        "ميتنج:meeting ميتنغ:meeting ميتينج:meeting ميتينغ:meeting اوكي:ok اوكيه:ok ثانكس:thanks "
        "بليز:please لابتوب:laptop موبايل:mobile كمبيوتر:computer انترنت:internet اونلاين:online اوفلاين:offline "
        "ابديت:update ايميل:email باسورد:password اكونت:account لينك:link فيديو:video جروب:group بروجكت:project "
        "بروجيكت:project تاسك:task ديدلاين:deadline برزنتيشن:presentation بريزنتيشن:presentation "
        "انترفيو:interview كورس:course سيشن:session فيدباك:feedback شوبينج:shopping ويكند:weekend "
        "ويكيند:weekend لايك:like كومنت:comment ستوري:story"
    ).split())

    def by_rules(word):
        start = "ا" if word[0] in "aei" else ""
        if start:
            word = word[1:]
        for lat, ar in multi:
            word = word.replace(lat, ar)
        return start + "".join(single.get(ch, ch) for ch in word)

    def arabic_english(word):
        if word in ar_english:
            return ar_english[word]
        if word.startswith("ال") and word[2:] in ar_english:
            return "ال " + ar_english[word[2:]]
        return word

    def franco_word(raw_word):
        word = clean_text(raw_word)
        if not word:
            return raw_word
        if arabic_english(word) != word:
            return arabic_english(word)
        if word in fixed:
            return fixed[word]
        if not re.fullmatch(r"[a-z23456789']+", word) or not re.search(r"[a-z]", word):
            return word
        for form in (word, re.sub(r"(.)\1+$", r"\1", word)):
            if form in english:
                return word
            if form in lexicon:
                return lexicon[form]
        if re.search(r"[23579]", word) and not re.fullmatch(r"\d+(st|nd|rd|th|s|k|m)?|[a-z]{1,2}\d+", word):
            return by_rules(word)
        return word

    def franco_text(text):
        out = " ".join(franco_word(w) for w in clean_text(text).split())
        return re.sub(r"(^| )ال (?=[\u0621-\u064A])", r"\1ال", out)

    return franco_word, franco_text


# ---------- Model 1: Pure PyTorch Transformer & Seq2Seq (Exact Match to Notebook 03) ----------
def attention(q, k, v, mask=None, dropout=None):
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = F.softmax(scores, dim=-1)
    if dropout is not None:
        weights = dropout(weights)
    return weights @ v


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        self.h, self.d_k = n_heads, d_model // n_heads
        self.q, self.k, self.v, self.out = (nn.Linear(d_model, d_model) for _ in range(4))
        self.drop = nn.Dropout(dropout)

    def split(self, x):
        B, L, _ = x.shape
        return x.view(B, L, self.h, self.d_k).transpose(1, 2)

    def forward(self, query, key, value, mask):
        x = attention(self.split(self.q(query)), self.split(self.k(key)), self.split(self.v(value)), mask, self.drop)
        x = x.transpose(1, 2).reshape(query.size(0), query.size(1), -1)
        return self.out(x)


def padding_mask(ids):
    return (ids != PAD)[:, None, None, :]


def causal_mask(ids):
    L = ids.size(1)
    lower = torch.tril(torch.ones(L, L, dtype=torch.bool, device=ids.device))
    return padding_mask(ids) & lower


def positional_encoding(length, d_model):
    pos = torch.arange(length).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
    pe = torch.zeros(length, d_model)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe


class FeedForward(nn.Sequential):
    def __init__(self, d_model, d_ff, dropout):
        super().__init__(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))


class EncoderLayer(nn.Module):
    def __init__(self, d, h, d_ff, p):
        super().__init__()
        self.attn, self.ff = MultiHeadAttention(d, h, p), FeedForward(d, d_ff, p)
        self.n1, self.n2, self.drop = nn.LayerNorm(d), nn.LayerNorm(d), nn.Dropout(p)

    def forward(self, x, mask):
        y = self.n1(x)
        x = x + self.drop(self.attn(y, y, y, mask))
        return x + self.drop(self.ff(self.n2(x)))


class DecoderLayer(nn.Module):
    def __init__(self, d, h, d_ff, p):
        super().__init__()
        self.self_attn = MultiHeadAttention(d, h, p)
        self.cross_attn = MultiHeadAttention(d, h, p)
        self.ff = FeedForward(d, d_ff, p)
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(p)

    def forward(self, x, memory, self_mask, memory_mask):
        y = self.n1(x)
        x = x + self.drop(self.self_attn(y, y, y, self_mask))
        x = x + self.drop(self.cross_attn(self.n2(x), memory, memory, memory_mask))
        return x + self.drop(self.ff(self.n3(x)))


class CharFeaturesM1(nn.Module):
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


class TransformerModel(nn.Module):
    def __init__(self, n_words, n_chars, n_labels, token_task, use_chars, d=128, heads=4, layers=2, d_ff=256, p=0.2):
        super().__init__()
        self.token_task, self.use_chars = token_task, use_chars
        self.word_emb = nn.Embedding(n_words, d, padding_idx=PAD)
        if use_chars:
            self.char = CharFeaturesM1(n_chars, d)
        self.register_buffer("pe", positional_encoding(MAX_WORDS, d))
        self.layers = nn.ModuleList([EncoderLayer(d, heads, d_ff, p) for _ in range(layers)])
        self.norm, self.drop = nn.LayerNorm(d), nn.Dropout(p)
        self.head = nn.Linear(d, n_labels)

    def forward(self, words, chars):
        x = self.word_emb(words) * math.sqrt(self.word_emb.embedding_dim)
        if self.use_chars:
            x = x + self.char(chars)
        x = self.drop(x + self.pe[:words.size(1)])
        mask = padding_mask(words)
        for layer in self.layers:
            x = layer(x, mask)
        x = self.norm(x)
        if not self.token_task:
            keep = (words != PAD).unsqueeze(-1)
            x = (x * keep).sum(1) / keep.sum(1).clamp(min=1)
        return self.head(self.drop(x))


class Seq2Seq(nn.Module):
    def __init__(self, n_src, n_tgt, d=128, heads=4, layers=2, d_ff=256, p=0.1):
        super().__init__()
        self.src = nn.Embedding(n_src, d, padding_idx=PAD)
        self.tgt = nn.Embedding(n_tgt, d, padding_idx=PAD)
        self.register_buffer("pe", positional_encoding(256, d))
        self.enc = nn.ModuleList([EncoderLayer(d, heads, d_ff, p) for _ in range(layers)])
        self.dec = nn.ModuleList([DecoderLayer(d, heads, d_ff, p) for _ in range(layers)])
        self.n_enc, self.n_dec, self.out, self.scale = nn.LayerNorm(d), nn.LayerNorm(d), nn.Linear(d, n_tgt), math.sqrt(d)

    def encode(self, src):
        x = self.src(src) * self.scale + self.pe[:src.size(1)]
        for layer in self.enc:
            x = layer(x, padding_mask(src))
        return self.n_enc(x)

    def decode(self, tgt, memory, src):
        x = self.tgt(tgt) * self.scale + self.pe[:tgt.size(1)]
        for layer in self.dec:
            x = layer(x, memory, causal_mask(tgt), padding_mask(src))
        return self.out(self.n_dec(x))


# ---------- Model 3: Multitask XLM-R (Exact Match to Notebook 05) ----------
class CharFeaturesM3(nn.Module):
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


class MultiTaskXLMR(nn.Module):
    def __init__(self, model_name, n_lid=3, n_sent=3, use_chars=False, n_chars=0, dropout=0.1):
        super().__init__()
        self.use_chars = use_chars
        self.base = AutoModel.from_pretrained(model_name, add_pooling_layer=False)
        H = self.base.config.hidden_size
        in_dim = H + (D_CHAR if use_chars else 0)
        if use_chars:
            self.char = CharFeaturesM3(n_chars, D_CHAR)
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


def first_pieces(word_ids):
    out, prev = [], None
    for w in word_ids:
        out.append(w if (w is not None and w != prev) else -1)
        prev = w
    return out


def switch_flags(tokens_df: pd.DataFrame) -> pd.Series:
    parts = []
    for _, g in tokens_df.groupby("id", sort=False):
        prev, flags = None, []
        for lang in g["lang"]:
            flags.append(lang != "Other" and prev is not None and lang != prev)
            if lang != "Other":
                prev = lang
        parts.append(pd.Series(flags, index=g.index))
    return pd.concat(parts)


@torch.no_grad()
def eval_model1(sents_df, toks_df, franco_word):
    # 1) Model 1 LID
    ck_lid = torch.load(ROOT / "results/model1_transformer/best_lid.pt", map_location=DEVICE, weights_only=False)
    m_lid = TransformerModel(
        len(ck_lid["word_vocab"]), len(ck_lid["char_vocab"]), 3,
        token_task=True, use_chars=ck_lid["use_chars"], **ck_lid["config"]
    ).to(DEVICE)
    m_lid.load_state_dict(ck_lid["state"]); m_lid.eval()

    wv, cv = ck_lid["word_vocab"], ck_lid["char_vocab"]
    lid_preds = []
    for _, g in toks_df.groupby("id", sort=False):
        words = [franco_word(w) if ck_lid["franco_norm"] else clean_text(w) or w for w in g["token"].astype(str)]
        for i in range(0, len(words), MAX_WORDS):
            chunk = words[i:i + MAX_WORDS]
            w_ids = torch.tensor([[wv.get(x.lower(), UNK) for x in chunk]], device=DEVICE)
            c_ids = torch.tensor([[[cv.get(ch, UNK) for ch in x.lower()[:MAX_CHARS]] + [PAD] * (MAX_CHARS - len(x.lower()[:MAX_CHARS])) for x in chunk]], device=DEVICE)
            preds = m_lid(w_ids, c_ids)[0].argmax(-1).cpu().tolist()
            lid_preds.extend(LID_LABELS[p] for p in preds)

    # 2) Model 1 Sentiment
    ck_sent = torch.load(ROOT / "results/model1_transformer/best_sent.pt", map_location=DEVICE, weights_only=False)
    m_sent = TransformerModel(
        len(ck_sent["word_vocab"]), len(ck_sent["char_vocab"]), 3,
        token_task=False, use_chars=ck_sent["use_chars"], **ck_sent["config"]
    ).to(DEVICE)
    m_sent.load_state_dict(ck_sent["state"]); m_sent.eval()

    wv_s, cv_s = ck_sent["word_vocab"], ck_sent["char_vocab"]
    sent_preds = []
    for txt in sents_df["text"].astype(str):
        words = re.findall(r"[\w']+|[^\w\s]", clean_text(txt))[:MAX_WORDS] or ["."]
        w_ids = torch.tensor([[wv_s.get(x.lower(), UNK) for x in words]], device=DEVICE)
        c_ids = torch.tensor([[[cv_s.get(ch, UNK) for ch in x.lower()[:MAX_CHARS]] + [PAD] * (MAX_CHARS - len(x.lower()[:MAX_CHARS])) for x in words]], device=DEVICE)
        pred = m_sent(w_ids, c_ids)[0].argmax(-1).item()
        sent_preds.append(SENT_LABELS[pred])

    # 3) Model 1 Seq2Seq Franco Normalizer on Franco tokens (Latin+Arabic tag)
    ck_n = torch.load(ROOT / "results/model1_transformer/best_normalizer.pt", map_location=DEVICE, weights_only=False)
    sv, tv = ck_n["src_vocab"], ck_n["tgt_vocab"]
    itos = {i: c for c, i in tv.items()}
    m_norm = Seq2Seq(len(sv), len(tv)).to(DEVICE)
    m_norm.load_state_dict(ck_n["state"]); m_norm.eval()

    seq2seq_norms = []
    for tok, lang in zip(toks_df["token"].astype(str), toks_df["lang"]):
        low = clean_text(tok)
        if lang == "Arabic" and re.fullmatch(r"[a-z23456789'’]+", low) and re.search(r"[a-z]", low):
            src = torch.tensor([[sv.get(c, UNK) for c in low[:80]]], device=DEVICE)
            mem = m_norm.encode(src)
            out = torch.tensor([[BOS]], device=DEVICE)
            for _ in range(40):
                nxt = m_norm.decode(out, mem, src)[:, -1].argmax(-1)
                if nxt.item() == EOS:
                    break
                out = torch.cat([out, nxt[:, None]], dim=1)
            seq2seq_norms.append("".join(itos.get(i, "") for i in out[0, 1:].tolist()))
        else:
            seq2seq_norms.append(tok)

    del m_lid, m_sent, m_norm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return lid_preds, sent_preds, seq2seq_norms


@torch.no_grad()
def eval_model2(sents_df, toks_df, franco_text):
    # 1) Winning Model 2 LID (franco_norm=False, best_lid/)
    lid_dir = ROOT / "results/model2_xlmr/best_lid"
    tok_lid = AutoTokenizer.from_pretrained(lid_dir)
    m_lid = AutoModelForTokenClassification.from_pretrained(lid_dir).to(DEVICE).eval()

    lid_preds = []
    for _, g in toks_df.groupby("id", sort=False):
        words = [clean_text(w) or w for w in g["token"].astype(str)]
        for i in range(0, len(words), WORDS_PER_CHUNK):
            chunk = words[i:i + WORDS_PER_CHUNK]
            enc = tok_lid(chunk, is_split_into_words=True, truncation=True, max_length=MAX_LEN_LID, return_tensors="pt")
            logits = m_lid(input_ids=enc["input_ids"].to(DEVICE), attention_mask=enc["attention_mask"].to(DEVICE)).logits[0]
            best = logits.argmax(-1).cpu().tolist()
            pred_w = ["Arabic"] * len(chunk)
            prev = None
            for j, w_id in enumerate(enc.word_ids(0)):
                if w_id is not None and w_id != prev:
                    pred_w[w_id] = LID_LABELS[best[j]]
                prev = w_id
            lid_preds.extend(pred_w)

    del m_lid
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2) Winning Model 2 Sentiment (franco_norm=True, best_sent/)
    sent_dir = ROOT / "results/model2_xlmr/best_sent"
    tok_sent = AutoTokenizer.from_pretrained(sent_dir)
    m_sent = AutoModelForSequenceClassification.from_pretrained(sent_dir).to(DEVICE).eval()

    norm_texts = [franco_text(t) for t in sents_df["text"].astype(str)]
    enc = tok_sent(norm_texts, padding=True, truncation=True, max_length=MAX_LEN_SENT, return_tensors="pt")
    logits = m_sent(input_ids=enc["input_ids"].to(DEVICE), attention_mask=enc["attention_mask"].to(DEVICE)).logits
    sent_preds = [SENT_LABELS[i] for i in logits.argmax(-1).cpu().tolist()]

    del m_sent
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return lid_preds, sent_preds


@torch.no_grad()
def eval_model3(ckpt_name, sents_df, toks_df, franco_word, franco_text):
    tok = AutoTokenizer.from_pretrained(ROOT / "results/model3_multitask/tokenizer")
    ck = torch.load(ROOT / "results/model3_multitask" / ckpt_name, map_location=DEVICE, weights_only=False)
    cv = ck["char_vocab"]
    use_chars = ck["use_chars"]
    use_norm = ck["franco_norm"]

    model = MultiTaskXLMR(
        ck["model_name"], n_lid=3, n_sent=3,
        use_chars=use_chars, n_chars=(len(cv) + 2) if use_chars else 0
    ).to(DEVICE)
    model.load_state_dict(ck["state"]); model.eval()

    def make_char_extra(words, word_ids, seq_len):
        if not use_chars:
            return {}
        W = max(1, len(words))
        chars = torch.zeros((1, W, MAX_CHARS), dtype=torch.long)
        for wi, w in enumerate(words):
            ids = [cv.get(ch, 1) for ch in w.lower()[:MAX_CHARS]]
            chars[0, wi, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        fp = first_pieces(word_ids)
        widx = torch.full((1, seq_len), -1, dtype=torch.long)
        widx[0, :len(fp)] = torch.tensor(fp, dtype=torch.long)
        wmask = torch.zeros((1, W), dtype=torch.bool)
        for wi in fp:
            if wi >= 0:
                wmask[0, wi] = True
        return {"chars": chars.to(DEVICE), "widx": widx.to(DEVICE), "wmask": wmask.to(DEVICE)}

    # 1) LID
    lid_preds = []
    for _, g in toks_df.groupby("id", sort=False):
        words = [franco_word(w) if use_norm else (clean_text(w) or w) for w in g["token"].astype(str)]
        words = [w if str(w).strip() else "." for w in words]
        for i in range(0, len(words), WORDS_PER_CHUNK):
            chunk = words[i:i + WORDS_PER_CHUNK]
            enc = tok(chunk, is_split_into_words=True, truncation=True, max_length=MAX_LEN_LID, return_tensors="pt")
            ids, mask = enc["input_ids"].to(DEVICE), enc["attention_mask"].to(DEVICE)
            extra = make_char_extra(chunk, enc.word_ids(0), ids.size(1))
            logits = model("lid", input_ids=ids, attention_mask=mask, **extra)[0]
            best = logits.argmax(-1).cpu().tolist()
            pred_w = ["Arabic"] * len(chunk)
            prev = None
            for j, w_id in enumerate(enc.word_ids(0)):
                if w_id is not None and w_id != prev:
                    pred_w[w_id] = LID_LABELS[best[j]]
                prev = w_id
            lid_preds.extend(pred_w)

    # 2) Sentiment
    sent_preds = []
    for txt in sents_df["text"].astype(str):
        t_in = franco_text(txt) if use_norm else clean_text(txt)
        enc = tok(t_in, truncation=True, max_length=MAX_LEN_SENT, return_tensors="pt")
        wids = enc.word_ids(0)
        spans = {}
        for w in wids:
            if w is not None and w not in spans:
                sp = enc.word_to_chars(0, w)
                spans[w] = t_in[sp.start:sp.end]
        words = [spans[w] for w in sorted(spans)] or ["."]
        ids, mask = enc["input_ids"].to(DEVICE), enc["attention_mask"].to(DEVICE)
        extra = make_char_extra(words, wids, ids.size(1))
        logits = model("sent", input_ids=ids, attention_mask=mask, **extra)[0]
        sent_preds.append(SENT_LABELS[logits.argmax(-1).item()])

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return lid_preds, sent_preds


def main():
    print("Evaluating on device:", DEVICE)
    sents_df = read_csv(SELF_DIR / "sentences.csv")
    toks_df = read_csv(SELF_DIR / "tokens.csv")
    toks_df["switch"] = switch_flags(toks_df)

    franco_word, franco_text = build_rule_normalizer()

    m1_lid, m1_sent, seq2seq_norms = eval_model1(sents_df, toks_df, franco_word)
    m2_lid, m2_sent = eval_model2(sents_df, toks_df, franco_text)
    m3_best_lid, m3_best_sent = eval_model3("best_multitask_chars.pt", sents_df, toks_df, franco_word, franco_text)
    m3_base_lid, m3_base_sent = eval_model3("best_multitask.pt", sents_df, toks_df, franco_word, franco_text)

    # Evaluate Franco normalization accuracy on Latin-script Arabic (Franco) tokens
    is_franco = toks_df.apply(
        lambda r: r["lang"] == "Arabic" and bool(re.fullmatch(r"[a-z23456789'’]+", clean_text(r["token"]))) and bool(re.search(r"[a-z]", clean_text(r["token"]))),
        axis=1,
    )
    toks_df["rule_norm"] = [franco_word(w) for w in toks_df["token"].astype(str)]
    toks_df["seq2seq_norm"] = seq2seq_norms
    toks_df["m1_lid"] = m1_lid
    toks_df["m2_lid"] = m2_lid
    toks_df["m3_best_lid"] = m3_best_lid
    toks_df["m3_base_lid"] = m3_base_lid
    toks_df.to_csv(OUT / "predictions_tokens.csv", index=False, encoding="utf-8-sig")

    sents_df["m1_sent"] = m1_sent
    sents_df["m2_sent"] = m2_sent
    sents_df["m3_best_sent"] = m3_best_sent
    sents_df["m3_base_sent"] = m3_base_sent
    sents_df.to_csv(OUT / "predictions_sentences.csv", index=False, encoding="utf-8-sig")

    # Franco normalization exact-match (after Arabic Alef/Ya cleanup for fair comparison)
    gold_fr = toks_df.loc[is_franco, "normalized"].map(clean_text)
    rule_acc = (toks_df.loc[is_franco, "rule_norm"].map(clean_text) == gold_fr).mean()
    seq_acc = (toks_df.loc[is_franco, "seq2seq_norm"].map(clean_text) == gold_fr).mean()
    print(f"\nFranco Normalization on self-annotated Franco tokens (n={int(is_franco.sum())}):")
    print(f"  Rule/Lexicon normalizer exact accuracy: {rule_acc:.3f}")
    print(f"  Model 1 Seq2Seq normalizer exact acc:   {seq_acc:.3f}")

    # Model comparison summary table
    rows = []
    for name, lp, sp in [
        ("Model 1: Scratch Transformer", m1_lid, m1_sent),
        ("Model 2: XLM-R Separate", m2_lid, m2_sent),
        ("Model 3: Multitask XLM-R (baseline)", m3_base_lid, m3_base_sent),
        ("Model 3: Multitask XLM-R (best: norm+chars)", m3_best_lid, m3_best_sent),
    ]:
        lid_f1 = f1_score(toks_df["lang"], lp, labels=LID_LABELS, average="macro")
        lid_acc = accuracy_score(toks_df["lang"], lp)
        sw_mask = toks_df["switch"]
        sw_acc = accuracy_score(toks_df.loc[sw_mask, "lang"], pd.Series(lp)[sw_mask])
        non_sw_acc = accuracy_score(toks_df.loc[~sw_mask, "lang"], pd.Series(lp)[~sw_mask])

        sent_f1 = f1_score(sents_df["sentiment"], sp, labels=SENT_LABELS, average="macro")
        sent_acc = accuracy_score(sents_df["sentiment"], sp)
        red_mask = sents_df["source"] == "reddit"
        wa_mask = sents_df["source"] == "whatsapp"
        red_f1 = f1_score(sents_df.loc[red_mask, "sentiment"], pd.Series(sp)[red_mask], labels=SENT_LABELS, average="macro")
        wa_f1 = f1_score(sents_df.loc[wa_mask, "sentiment"], pd.Series(sp)[wa_mask], labels=SENT_LABELS, average="macro")

        rows.append({
            "model": name,
            "lid_macro_f1": lid_f1,
            "lid_acc": lid_acc,
            "lid_switch_acc": sw_acc,
            "lid_nonswitch_acc": non_sw_acc,
            "sent_macro_f1": sent_f1,
            "sent_acc": sent_acc,
            "sent_reddit_f1": red_f1,
            "sent_whatsapp_f1": wa_f1,
            "avg_macro_f1": 0.5 * (lid_f1 + sent_f1),
        })

    comp = pd.DataFrame(rows)
    comp.to_csv(OUT / "comparison.csv", index=False)
    print("\n=== SELF-ANNOTATED TEST SET COMPARISON (51 sentences, 850 tokens) ===")
    print(comp.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()

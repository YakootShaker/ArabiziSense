"""ArabiziSense — Clean, User-Friendly Streamlit App (Tab 1: Live Analyzer).

Run from repository root:
    streamlit run app/app.py
"""

from __future__ import annotations

import csv
import html
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.inference import (
    DEVICE,
    SENT_LABELS,
    AnalysisResult,
    ArabiziSenseEngine,
)

FEEDBACK_FILE = ROOT / "app" / "feedback_log.csv"

MODEL_SHORT = {
    "model3": "Model 3 — Multitask XLM-R (Recommended)",
    "model2": "Model 2 — Fine-Tuned XLM-R",
    "model1": "Model 1 — Scratch Transformer",
}

EXAMPLES = {
    "Select an example...": "",
    "Mixed Franco + Arabic + English": "el movie كانت gamda gedan",
    "English in Arabic Script": "آي أجري ويذ يو، elfranco re5em geddan elsara7a",
    "Everyday Work (Neutral)": "انا عندي meeting مهم بكرة الصبح",
    "Negative Review": "el service was terrible w 3omry ma haroo7 tany",
    "WhatsApp University": "درجات اهيه و bonus fel project ذاكروا بقي🤪",
}

TAG_COLORS = {
    "Arabic": ("#0f766e", "#e6f7f5"),
    "English": ("#1d4ed8", "#e8f0fe"),
    "Other": ("#475569", "#f1f5f9"),
}

SENT_META = {
    "positive": ("Positive", "#15803d", "#dcfce7"),
    "neutral": ("Neutral", "#475569", "#f1f5f9"),
    "negative": ("Negative", "#b91c1c", "#fee2e2"),
}


@st.cache_resource(show_spinner="Loading engine...")
def get_engine() -> ArabiziSenseEngine:
    return ArabiziSenseEngine()


def render_chips(tokens: list[dict]) -> str:
    parts = []
    for t in tokens:
        fg, bg = TAG_COLORS.get(t["lang"], TAG_COLORS["Other"])
        sw = (
            '<span title="Switch point" style="margin-left:3px;font-size:0.7rem;">⚡</span>'
            if t["is_switch"]
            else ""
        )
        tok = html.escape(str(t["token"]))
        parts.append(
            f'<span style="display:inline-flex;align-items:baseline;gap:5px;'
            f'margin:3px 4px;padding:4px 9px;border-radius:8px;background:{bg};color:{fg};">'
            f'<span style="font-weight:600;font-size:0.95rem;">{tok}</span>'
            f'<span style="font-size:0.7rem;opacity:0.75;">{t["lang"]}</span>{sw}</span>'
        )
    return '<div style="display:flex;flex-wrap:wrap;margin:6px 0 12px 0;">' + "".join(parts) + "</div>"


def save_feedback(res: AnalysisResult, rating: str, corrected: str = "", note: str = "") -> None:
    is_new = not FEEDBACK_FILE.exists()
    with FEEDBACK_FILE.open("a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["timestamp", "model_key", "text", "predicted_sentiment", "rating", "corrected_sentiment", "note"],
        )
        if is_new:
            w.writeheader()
        w.writerow({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "model_key": res.model_key,
            "text": res.raw_text,
            "predicted_sentiment": res.sentiment,
            "rating": rating,
            "corrected_sentiment": corrected or res.sentiment,
            "note": note.strip(),
        })


def render_result(res: AnalysisResult) -> None:
    label, fg, bg = SENT_META[res.sentiment]
    conf = res.probabilities[res.sentiment] * 100

    # Clean summary banner
    st.markdown(
        f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;'
        f'gap:8px;padding:12px 16px;border-radius:10px;background:{bg};margin:12px 0;">'
        f'<span style="color:{fg};font-size:1.15rem;font-weight:700;">{label} ({conf:.0f}%)</span>'
        f'<span style="color:{fg};font-size:0.85rem;opacity:0.85;">'
        f'{res.num_switches} switch point(s) · {len(res.tokens)} tokens · {res.latency_ms:.0f} ms</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # 1) Word-level Language Tags
    st.markdown("**Language Tags**  "
                "<span style='font-size:0.8rem;color:#64748b;'>"
                "(Teal = Arabic/Franco · Blue = English · Gray = Other · ⚡ = Switch)</span>",
                unsafe_allow_html=True)
    st.markdown(render_chips(res.tokens), unsafe_allow_html=True)

    # 2) Normalized Text
    st.markdown("**Normalized Text**")
    st.code(res.normalized_rule, language=None)

    # 3) Compact Sentiment Confidence Bars
    st.markdown("**Confidence**")
    for s in SENT_LABELS:
        p = res.probabilities[s]
        c_lbl, c_bar = st.columns([1, 4])
        c_lbl.caption(f"{s.capitalize()} ({p * 100:.0f}%)")
        c_bar.progress(min(max(float(p), 0.0), 1.0))

    # 4) Details & Seq2Seq tucked neatly in an expander
    with st.expander("More details (Seq2Seq normalizer & token table)"):
        st.caption(f"Model 1 Seq2Seq output: `{res.normalized_seq2seq}`")
        df_tok = pd.DataFrame(res.tokens).rename(columns={
            "token": "Token",
            "lang": "Lang",
            "is_switch": "Switch",
            "rule_norm": "Rule Norm",
            "seq2seq_norm": "Seq2Seq Norm",
        })
        st.dataframe(df_tok, use_container_width=True, hide_index=True)

    # 5) Lightweight Feedback
    with st.expander("Was this accurate? Give feedback"):
        fc1, fc2 = st.columns(2)
        if fc1.button("👍 Accurate", use_container_width=True):
            save_feedback(res, "accurate")
            st.toast("Thanks! Feedback saved.")
        if fc2.button("👎 Needs fix", use_container_width=True):
            st.session_state["show_fix_form"] = True

        if st.session_state.get("show_fix_form"):
            with st.form("fix_form", clear_on_submit=True):
                corr = st.selectbox("Correct sentiment", SENT_LABELS)
                note = st.text_input("Short note (optional)")
                if st.form_submit_button("Save correction"):
                    save_feedback(res, "needs_correction", corr, note)
                    st.session_state["show_fix_form"] = False
                    st.success("Correction saved.")


def main() -> None:
    st.set_page_config(page_title="ArabiziSense", page_icon="🌐", layout="centered")

    st.title("🌐 ArabiziSense")
    st.caption("Arabic · Franco (Arabizi) · English Code-Switching Analyzer")

    engine = get_engine()
    avail = engine.available_models()
    available_keys = [k for k in ("model3", "model2", "model1") if avail[k]]
    if not available_keys:
        st.error("No checkpoints found under `results/`.")
        return

    # Minimal Sidebar
    with st.sidebar:
        st.subheader("Settings")
        model_key = st.selectbox(
            "Model",
            options=available_keys,
            format_func=lambda k: MODEL_SHORT[k],
        )
        apply_norm = st.toggle(
            "Normalize Franco before inference",
            value=False,
            disabled=(model_key == "model1"),
            help="Toggle on/off to see how Franco normalization changes predictions.",
        )
        st.divider()
        st.caption(f"Device: `{DEVICE.upper()}`")
        with st.expander("Model Benchmarks"):
            st.caption("Model 3 (Multitask): LID `0.948` · Sent `0.872`")
            st.caption("Model 2 (XLM-R): LID `0.955` · Sent `0.789`")
            st.caption("Model 1 (Scratch): LID `0.910` · Sent `0.723`")

    # Clean 3-tab layout: Analyze Text | Compare Models | Upload File
    t_single, t_compare, t_batch = st.tabs(["Analyze Text", "Compare Models", "Upload File"])

    with t_single:
        if "text_box" not in st.session_state:
            st.session_state["text_box"] = "el movie كانت gamda gedan"

        def _load_example() -> None:
            val = EXAMPLES[st.session_state["example_pick"]]
            if val:
                st.session_state["text_box"] = val

        st.selectbox("Try an example", list(EXAMPLES.keys()), key="example_pick", on_change=_load_example, label_visibility="collapsed")
        user_text = st.text_area("Text", key="text_box", height=95, label_visibility="collapsed", placeholder="Type Arabic, Franco, or English text...")

        if st.button("Analyze", type="primary", use_container_width=True):
            if not user_text.strip():
                st.warning("Enter some text first.")
            else:
                st.session_state["show_fix_form"] = False
                with st.spinner("Analyzing..."):
                    st.session_state["last_res"] = engine.analyze(
                        user_text.strip(),
                        model_key=model_key,
                        apply_norm=apply_norm,
                        run_seq2seq=True,
                    )

        if "last_res" in st.session_state:
            render_result(st.session_state["last_res"])

    with t_compare:
        if len(available_keys) < 2:
            st.info("At least 2 trained model checkpoints are needed for side-by-side comparison.")
        else:
            if "cmp_box" not in st.session_state:
                st.session_state["cmp_box"] = "el movie كانت gamda gedan"

            def _load_cmp_example() -> None:
                val = EXAMPLES[st.session_state["cmp_example_pick"]]
                if val:
                    st.session_state["cmp_box"] = val

            st.selectbox("Try an example", list(EXAMPLES.keys()), key="cmp_example_pick", on_change=_load_cmp_example, label_visibility="collapsed")
            cmp_text = st.text_area("Compare text", key="cmp_box", height=90, label_visibility="collapsed", placeholder="Type a sentence to compare Model 1, Model 2, and Model 3...")

            cmp_order = [k for k in ("model1", "model2", "model3") if avail[k]]
            if st.button("Compare All Models", type="primary", use_container_width=True):
                if not cmp_text.strip():
                    st.warning("Enter some text first.")
                else:
                    cmp_results: list[AnalysisResult] = []
                    prog = st.progress(0.0)
                    for idx, mk in enumerate(cmp_order, 1):
                        with st.spinner(f"Running {MODEL_SHORT[mk]}..."):
                            r = engine.analyze(
                                cmp_text.strip(),
                                model_key=mk,
                                apply_norm=(apply_norm if mk != "model1" else False),
                                run_seq2seq=(mk == "model1"),
                            )
                            cmp_results.append(r)
                        prog.progress(idx / len(cmp_order))
                    st.session_state["cmp_results"] = cmp_results

            if "cmp_results" in st.session_state:
                cmp_results = st.session_state["cmp_results"]
                sents = [r.sentiment for r in cmp_results]
                n_toks = len(cmp_results[0].tokens)
                agree_toks = sum(
                    len({r.tokens[i]["lang"] for r in cmp_results}) == 1
                    for i in range(n_toks)
                )
                tok_agree_pct = (agree_toks / max(n_toks, 1)) * 100.0

                if len(set(sents)) == 1:
                    lbl, fg, bg = SENT_META[sents[0]]
                    st.markdown(
                        f'<div style="padding:10px 14px;border-radius:10px;background:{bg};color:{fg};margin:10px 0;">'
                        f'<strong>All {len(cmp_results)} models agree on Sentiment: {lbl}</strong> '
                        f'· Token LID agreement: {agree_toks}/{n_toks} ({tok_agree_pct:.0f}%)</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f'<div style="padding:10px 14px;border-radius:10px;background:#fef3c7;color:#92400e;margin:10px 0;">'
                        f'<strong>Models disagree on Sentiment</strong> '
                        f'· Token LID agreement: {agree_toks}/{n_toks} ({tok_agree_pct:.0f}%)</div>',
                        unsafe_allow_html=True,
                    )

                # Compact summary table
                summary_rows = [
                    {
                        "Model": MODEL_SHORT[r.model_key].replace(" (Recommended)", ""),
                        "Sentiment": r.sentiment.capitalize(),
                        "Confidence": f"{r.probabilities[r.sentiment] * 100:.0f}%",
                        "Switches": r.num_switches,
                        "Time": f"{r.latency_ms:.0f} ms",
                    }
                    for r in cmp_results
                ]
                st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

                # Normalized text (shown once cleanly)
                st.markdown("**Normalized Text**")
                st.code(cmp_results[0].normalized_rule, language=None)

                # Stacked token tag comparison
                st.markdown("**Language Tags by Model**")
                for r in cmp_results:
                    lbl, fg, bg = SENT_META[r.sentiment]
                    st.markdown(
                        f"<span style='font-size:0.88rem;font-weight:600;'>{MODEL_SHORT[r.model_key].replace(' (Recommended)', '')}</span> "
                        f"<span style='font-size:0.78rem;padding:2px 8px;border-radius:999px;background:{bg};color:{fg};margin-left:6px;'>"
                        f"{lbl} ({r.probabilities[r.sentiment]*100:.0f}%)</span>",
                        unsafe_allow_html=True,
                    )
                    st.markdown(render_chips(r.tokens), unsafe_allow_html=True)

                # Disagreement breakdown expander
                disagreements = []
                for i in range(n_toks):
                    langs_i = [r.tokens[i]["lang"] for r in cmp_results]
                    if len(set(langs_i)) > 1:
                        row = {"Token": cmp_results[0].tokens[i]["token"]}
                        for r in cmp_results:
                            row[r.model_key.upper()] = r.tokens[i]["lang"]
                        disagreements.append(row)

                with st.expander(f"Token disagreements ({len(disagreements)}) & Seq2Seq"):
                    if disagreements:
                        st.dataframe(pd.DataFrame(disagreements), use_container_width=True, hide_index=True)
                    else:
                        st.caption("All models agreed on every token's language tag.")
                    m1_res = next((r for r in cmp_results if r.model_key == "model1"), None)
                    if m1_res is not None:
                        st.caption(f"Model 1 Seq2Seq output: `{m1_res.normalized_seq2seq}`")

    with t_batch:
        uploaded = st.file_uploader("Upload `.txt` (one line per sentence) or `.csv`", type=["txt", "csv"])
        if uploaded is not None:
            if uploaded.name.lower().endswith(".txt"):
                texts = [ln.strip() for ln in uploaded.getvalue().decode("utf-8-sig", errors="replace").splitlines() if ln.strip()]
            else:
                df_in = pd.read_csv(uploaded, encoding="utf-8-sig")
                col = st.selectbox("Text column", list(df_in.columns))
                texts = [t for t in df_in[col].dropna().astype(str).str.strip().tolist() if t]

            st.caption(f"{len(texts)} sentences loaded.")
            limit = min(len(texts), 100)
            if st.button(f"Analyze {limit} sentence(s)", type="primary", use_container_width=True):
                rows = []
                bar = st.progress(0.0)
                for i, txt in enumerate(texts[:limit], 1):
                    r = engine.analyze(txt, model_key=model_key, apply_norm=apply_norm, run_seq2seq=False)
                    rows.append({
                        "text": txt,
                        "normalized": r.normalized_rule,
                        "sentiment": r.sentiment,
                        "confidence": round(r.probabilities[r.sentiment], 3),
                        "switches": r.num_switches,
                        "lid_tags": " ".join(f"{t['token']}/{t['lang']}" for t in r.tokens),
                    })
                    bar.progress(i / limit)
                out_df = pd.DataFrame(rows)
                st.dataframe(out_df, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download CSV",
                    data=out_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig"),
                    file_name="arabizisense_results.csv",
                    mime="text/csv",
                    use_container_width=True,
                )


if __name__ == "__main__":
    main()

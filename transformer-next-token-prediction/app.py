"""Streamlit web app for the Mini GPT next-token predictor.

Run with:  streamlit run app.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import torch

from generate import generate_text, load_model, predict_next_token, _prepare_context
from utils.config import (DATA_STATS_PATH, HISTORY_PATH, METRICS_PATH, MODEL_PATH,
                          OUTPUTS_DIR)
from utils.helpers import load_json, plot_history

st.set_page_config(page_title="Mini GPT - Next Token Prediction", page_icon="🧠", layout="wide")

# ------------------------------------------------------------------ style --
st.markdown("""
<style>
.hero {background: linear-gradient(120deg, #6C5CE7 0%, #0984E3 100%); padding: 2rem 2.2rem;
       border-radius: 18px; color: white; margin-bottom: 1.2rem;}
.hero h1 {color: white; margin: 0 0 .4rem 0; font-size: 2.1rem;}
.hero p {margin: 0; font-size: 1.05rem; opacity: .95;}
.gen-box {background: rgba(108,92,231,.08); border-left: 5px solid #6C5CE7; padding: 1.1rem 1.3rem;
          border-radius: 10px; font-size: 1.1rem; line-height: 1.7; white-space: pre-wrap;
          font-family: Georgia, 'Times New Roman', serif;}
.gen-box .new {color: #0984E3; font-weight: 600;}
.next-tok {display:inline-block; background:#00B894; color:white; padding:.35rem 1rem;
           border-radius: 999px; font-size: 1.3rem; font-weight: 700;}
.step {background: rgba(128,128,128,.10); border-radius: 12px; padding: .8rem 1rem; margin-bottom: .5rem;}
</style>
""", unsafe_allow_html=True)

EXAMPLES = [
    "to be or not to",
    "first citizen:\nbefore we proceed any",
    "my lord, i have",
    "what is the matter with",
    "the king hath",
    "i will not",
]

# ------------------------------------------------------------- loading ----
@st.cache_resource(show_spinner="Loading model ...")
def get_model():
    return load_model()


def html_escape(t: str) -> str:
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


model_ready = MODEL_PATH.exists()
model = tokenizer = None
if model_ready:
    try:
        model, tokenizer = get_model()
    except Exception as exc:  # noqa: BLE001
        model_ready = False
        st.error(f"Could not load the trained model: {exc}")

history = load_json(HISTORY_PATH)
metrics = load_json(METRICS_PATH)
data_stats = load_json(DATA_STATS_PATH)

# ----------------------------------------------------------------- header --
st.markdown("""
<div class="hero">
  <h1>🧠 Mini GPT — Next-Token Prediction</h1>
  <p>A tiny GPT-style language model built <b>from scratch</b> in PyTorch with basic causal
  self-attention. Type the beginning of a sentence and watch the Transformer predict what comes next.</p>
</div>
""", unsafe_allow_html=True)

if not model_ready:
    st.warning("No trained model found yet. Open a terminal in the project folder and run:")
    st.code("python train.py", language="bash")
    st.info("After training finishes, refresh this page.")

# ---------------------------------------------------------------- sidebar --
with st.sidebar:
    st.header("⚙️ Generation settings")
    n_tokens = st.slider("Number of tokens to generate", 1, 100, 30)
    temperature = st.slider("Temperature", 0.0, 2.0, 0.8, 0.05,
                            help="0 = always pick the most likely token (greedy). "
                                 "Low = safe & repetitive. High = creative & chaotic.")
    top_k = st.slider("Top-k sampling (0 = off)", 0, 100, 40,
                      help="Sample only from the k most probable tokens.")
    seed_on = st.checkbox("Fix random seed (reproducible output)", value=False)
    seed = st.number_input("Seed", 0, 10_000, 42) if seed_on else None
    st.divider()
    if model_ready:
        st.caption(f"Model parameters: **{sum(p.numel() for p in model.parameters()):,}**")
        st.caption(f"Vocabulary size: **{tokenizer.vocab_size:,}**")
        st.caption(f"Context window: **{model.cfg.block_size}** tokens")

tab_gen, tab_arch, tab_train, tab_vocab = st.tabs(
    ["✨ Generate", "🏗️ Architecture", "📈 Training performance", "📚 Vocabulary & data"])

# ----------------------------------------------------------- generate tab --
with tab_gen:
    if "prompt" not in st.session_state:
        st.session_state["prompt"] = EXAMPLES[0]

    st.subheader("Example prompts")
    cols = st.columns(3)
    for i, ex in enumerate(EXAMPLES):
        def _set(e=ex):
            st.session_state["prompt"] = e
        cols[i % 3].button(ex.replace("\n", " ⏎ "), key=f"ex{i}", on_click=_set)

    prompt = st.text_area("Your starting text", key="prompt", height=110,
                          placeholder="Type a few words, e.g. 'to be or not to'")
    go = st.button("🚀 Generate", type="primary", disabled=not model_ready)

    if go and model_ready:
        if not prompt.strip():
            st.error("Please type some text first.")
        else:
            try:
                with st.spinner("Thinking ..."):
                    top = predict_next_token(model, tokenizer, prompt, top_k=8)
                    result = generate_text(model, tokenizer, prompt, n_tokens, temperature,
                                           top_k, seed=int(seed) if seed is not None else None)
                st.session_state["last"] = {"prompt": prompt, "top": top, "result": result}
            except Exception as exc:  # noqa: BLE001
                st.error(f"Generation failed: {exc}")

    last = st.session_state.get("last")
    if last:
        top, result = last["top"], last["result"]
        left, right = st.columns([1, 1.6])
        with left:
            st.subheader("Predicted next token")
            st.markdown(f"<span class='next-tok'>{html_escape(top[0][0]) if top[0][0] != '<nl>' else '⏎ newline'}</span>"
                        f"&nbsp; <b>{top[0][1]:.1%}</b> confident", unsafe_allow_html=True)
            df = pd.DataFrame({"token": [t if t != "<nl>" else "⏎" for t, _ in top],
                               "probability": [p for _, p in top]}).set_index("token")
            st.caption("Top candidates (softmax probabilities)")
            st.bar_chart(df, color="#6C5CE7")
        with right:
            st.subheader("Generated text")
            p_html = html_escape(result["prompt"].rstrip(" "))
            n_html = html_escape(result["new_text"])
            glue = "" if (not n_html or n_html[0] in ".,!?;:)\n") else " "
            st.markdown(f"<div class='gen-box'>{p_html}{glue}<span class='new'>{n_html}</span></div>",
                        unsafe_allow_html=True)
            st.caption(f"{len(result['new_tokens'])} new tokens · temperature {temperature} · "
                       f"top-k {top_k or 'off'}  (blue = generated by the model)")

        with st.expander("🔍 Attention visualizer (last layer, head-averaged)"):
            try:
                ctx = _prepare_context(model, tokenizer, last["prompt"], "cpu")
                with torch.no_grad():
                    _, atts = model(ctx, return_attention=True)
                att = atts[-1][0].mean(0).numpy()
                labels = [tokenizer.id_to_token[i] for i in ctx[0].tolist()]
                labels = ["⏎" if l == "<nl>" else l for l in labels]
                fig, ax = plt.subplots(figsize=(min(10, 0.55 * len(labels) + 3), min(8, 0.5 * len(labels) + 2.5)))
                im = ax.imshow(att, cmap="viridis")
                ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=90)
                ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
                ax.set_xlabel("Attended-to token (key)"); ax.set_ylabel("Current token (query)")
                fig.colorbar(im, ax=ax, fraction=0.046)
                fig.tight_layout()
                st.pyplot(fig)
                st.caption("Each row shows where that token 'looks'. The empty upper-right triangle is "
                           "the causal mask: tokens cannot see the future.")
                plt.close(fig)
            except Exception as exc:  # noqa: BLE001
                st.info(f"Attention plot unavailable: {exc}")

# ------------------------------------------------------ architecture tab ---
with tab_arch:
    st.subheader("How the model works")
    st.markdown("""
<div class='step'><b>1. Tokenization</b> – text is lower-cased and split into words and punctuation, then mapped to integer IDs.</div>
<div class='step'><b>2. Token embedding</b> – each ID becomes a learned vector of size <code>d_model</code>.</div>
<div class='step'><b>3. Positional encoding</b> – sine/cosine waves are added so the model knows word order.</div>
<div class='step'><b>4. Causal self-attention</b> – every token builds a Query, Key and Value; scores = QKᵀ/√d<sub>k</sub>;
a triangular mask hides future tokens; softmax gives weights that mix the Values.</div>
<div class='step'><b>5. Residual + LayerNorm</b> – the block input is added back to its output and normalised for stable training.</div>
<div class='step'><b>6. Feed-forward network</b> – a two-layer MLP (Linear → GELU → Linear) refines each position.</div>
<div class='step'><b>7. Output layer + softmax</b> – a linear layer produces one score per vocabulary word; softmax turns them into next-token probabilities.</div>
""", unsafe_allow_html=True)
    st.latex(r"\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}+M\right)V")
    st.caption("M is the causal mask: 0 for allowed positions and −∞ for future positions.")

    if model_ready:
        c = model.cfg
        st.subheader("Model configuration")
        cfg_df = pd.DataFrame({
            "Setting": ["Vocabulary size", "Context length", "Embedding size (d_model)", "Attention heads",
                        "Head size", "Transformer layers", "Feed-forward size", "Dropout",
                        "Tied output weights", "Total parameters"],
            "Value": [str(v) for v in [f"{c.vocab_size:,}", c.block_size, c.d_model, c.n_heads,
                      c.d_model // c.n_heads, c.n_layers, c.d_ff, c.dropout, c.tie_weights,
                      f"{sum(p.numel() for p in model.parameters()):,}"]]})
        st.dataframe(cfg_df, hide_index=True)
        with st.expander("Full PyTorch module structure"):
            st.code(str(model))

# --------------------------------------------------------- training tab ----
with tab_train:
    if not history:
        st.info("Training history not found. Run `python train.py` to generate it.")
    else:
        if metrics:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Test accuracy (top-1)", f"{metrics['test_accuracy']:.1%}")
            m2.metric("Test accuracy (top-5)", f"{metrics['test_top5_accuracy']:.1%}")
            m3.metric("Test loss", f"{metrics['test_loss']:.3f}")
            m4.metric("Perplexity", f"{metrics['test_perplexity']:.1f}")
        fig = plot_history(history)
        st.pyplot(fig)
        plt.close(fig)
        st.subheader("Epoch-by-epoch results")
        hdf = pd.DataFrame({k: v for k, v in history.items() if k != "epoch_seconds"}).set_index("epoch")
        st.dataframe(hdf.style.format("{:.4f}"))
        st.caption("Accuracy = how often the model's single best guess is exactly the true next word. "
                   "A word-level model with thousands of choices makes this a hard task, so ~25-30% is "
                   "meaningful (random guessing would be ~0.02%).")

# ----------------------------------------------------------- vocab tab -----
with tab_vocab:
    if tokenizer is None:
        st.info("Train the model first to build the vocabulary.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Vocabulary size", f"{tokenizer.vocab_size:,}")
        if data_stats:
            c2.metric("Total tokens", f"{data_stats['total_tokens']:,}")
            c3.metric("Unique raw words", f"{data_stats['unique_tokens_raw']:,}")
            c4.metric("Unknown-word rate (train)", f"{data_stats['unk_rate_train']:.1%}")
            sp = pd.DataFrame({"split": ["train", "validation", "test"],
                               "tokens": [data_stats["train_tokens"], data_stats["val_tokens"],
                                          data_stats["test_tokens"]]}).set_index("split")
            st.subheader("Dataset split")
            st.bar_chart(sp, color="#00B894")
        if tokenizer.counts:
            st.subheader("Most frequent tokens")
            top = sorted(tokenizer.counts.items(), key=lambda kv: -kv[1])[:25]
            tdf = pd.DataFrame({"token": ["⏎" if t == "<nl>" else t for t, _ in top],
                                "count": [c for _, c in top]}).set_index("token")
            st.bar_chart(tdf, color="#0984E3")
        st.subheader("Try the tokenizer")
        probe = st.text_input("Text to tokenize", "To be, or not to be: that is the question.")
        if probe.strip():
            ids = tokenizer.encode(probe)
            st.dataframe(pd.DataFrame({"token": [tokenizer.id_to_token[i] for i in ids], "id": [str(i) for i in ids]}).T)
            st.caption("`<unk>` marks words that are not in the vocabulary.")

st.divider()
st.caption("Built with PyTorch + Streamlit · Transformer implemented from scratch · "
           "Trained on Tiny Shakespeare (public domain)")

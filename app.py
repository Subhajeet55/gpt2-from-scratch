import html
import json
import os
import time
import numpy as np
import streamlit as st
import tiktoken
import torch

from model import GPT, GPTConfig
from ui_styles import PRESETS, STARTER_PROMPTS, STUDIO_CSS, TOKEN_PALETTE

# ==============================================================================
# Page Configuration & Design System
# ==============================================================================
st.set_page_config(
    page_title="GPT-2 Studio",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(STUDIO_CSS, unsafe_allow_html=True)

CHECKPOINT_DIR = "checkpoints"
MAX_CTX = 1024
VOCAB_LIMIT = 50257
CHAR_LEVEL_CKPTS = {"small.pt", "tiny.pt"}

device = "cuda" if torch.cuda.is_available() else "cpu"
enc = tiktoken.get_encoding("gpt2")
EOT = enc.eot_token


# ==============================================================================
# Model Discovery & Loading
# ==============================================================================
def scan_checkpoints() -> dict[str, str]:
    """Return BPE-compatible GPT-2 checkpoints with clean, readable labels."""
    labels = {
        "sft_mine.pt": "sft_mine.pt — 124M Scratch SFT",
        "sft_openai_large.pt": "sft_openai_large.pt — 774M OpenAI SFT",
        "sft_openai.pt": "sft_openai.pt — 124M OpenAI SFT",
        "gpt2.pt": "gpt2.pt — 124M Pretrained Base",
    }
    found: dict[str, str] = {}
    if os.path.isdir(CHECKPOINT_DIR):
        for fname in sorted(os.listdir(CHECKPOINT_DIR)):
            if not fname.endswith(".pt") or fname in CHAR_LEVEL_CKPTS:
                continue
            path = os.path.join(CHECKPOINT_DIR, fname).replace("\\", "/")
            size_mb = os.path.getsize(path) / (1024 * 1024)
            title = labels.get(fname, fname)
            found[path] = f"{title} ({size_mb:.0f} MB)"
    if not found:
        found["checkpoints/sft_mine.pt"] = "sft_mine.pt"
    return found


@st.cache_resource(show_spinner=False)
def load_model(ckpt_path: str):
    """Load and cache a GPT-2 checkpoint on the active compute device."""
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found at '{ckpt_path}'")
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = GPTConfig(**ck["config"])
    if cfg.vocab_size < VOCAB_LIMIT:
        raise ValueError(
            f"Checkpoint vocab_size={cfg.vocab_size} is incompatible with GPT-2 BPE ({VOCAB_LIMIT})."
        )
    model = GPT(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, cfg, ck


# ==============================================================================
# Prompt Assembly & Token Streaming
# ==============================================================================
def format_turn(user_text: str, bot_text: str | None = None, raw_mode: bool = False) -> list[int]:
    """Encode a single conversation turn matching sft.py training format."""
    if raw_mode:
        text = user_text if bot_text is None else f"{user_text}{bot_text}"
        ids = enc.encode_ordinary(text)
        return ids + ([EOT] if bot_text is not None else [])
    ids = enc.encode_ordinary(f"### Instruction:\n{user_text}\n\n### Response:\n")
    if bot_text is not None:
        ids += enc.encode_ordinary(bot_text) + [EOT]
    return ids


def assemble_context(
    messages: list[dict],
    current_input: str,
    max_new: int,
    max_turns: int,
    raw_mode: bool = False,
) -> tuple[list[int], int, str]:
    """Fit the active prompt and recent history inside the 1024-token context window."""
    budget = max(1, MAX_CTX - max_new)
    current_ids = format_turn(current_input, raw_mode=raw_mode)[-budget:]
    token_ids = list(current_ids)
    used_turns = 0

    current_str = (
        current_input if raw_mode else f"### Instruction:\n{current_input}\n\n### Response:\n"
    )
    raw_parts = [current_str]

    if max_turns > 0 and not raw_mode and len(messages) >= 2:
        pairs = [
            (messages[i]["content"], messages[i + 1]["content"])
            for i in range(0, len(messages) - 1, 2)
            if messages[i]["role"] == "user" and messages[i + 1]["role"] == "assistant"
        ]
        for u_txt, a_txt in reversed(pairs):
            if used_turns >= max_turns:
                break
            turn_ids = format_turn(u_txt, a_txt)
            if len(turn_ids) + len(token_ids) > budget:
                break
            token_ids = turn_ids + token_ids
            raw_parts.insert(
                0, f"### Instruction:\n{u_txt}\n\n### Response:\n{a_txt}<|endoftext|>\n\n"
            )
            used_turns += 1

    return token_ids, used_turns, "".join(raw_parts)


@torch.no_grad()
def stream_response(model, token_ids, max_new, temperature, top_k, top_p, rep, raw_mode=False):
    """Stream decoded text deltas autoregressively with top-k, nucleus, and repetition penalty."""
    x = torch.tensor([token_ids], device=device)
    generated: list[int] = []
    shown = ""

    for _ in range(max_new):
        with torch.autocast(device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            logits, _ = model(x[:, -MAX_CTX:])
        logits = logits[:, -1, :].float()
        logits[:, VOCAB_LIMIT:] = -float("inf")

        for tok in set(generated):
            logits[0, tok] = logits[0, tok] / rep if logits[0, tok] > 0 else logits[0, tok] * rep

        logits = logits / max(temperature, 1e-3)

        if top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("inf")

        if top_p < 1.0:
            sl, si = torch.sort(logits, descending=True)
            cum = torch.cumsum(torch.softmax(sl, dim=-1), dim=-1)
            drop = cum > top_p
            drop[:, 1:] = drop[:, :-1].clone()
            drop[:, 0] = False
            logits[0, si[0][drop[0]]] = -float("inf")

        next_tok = torch.multinomial(torch.softmax(logits, dim=-1), 1)
        tok_id = next_tok.item()
        if tok_id == EOT:
            break

        generated.append(tok_id)
        x = torch.cat([x, next_tok], dim=1)

        decoded = enc.decode(generated)
        stop = (not raw_mode) and ("### Instruction" in decoded)
        if stop:
            decoded = decoded.split("### Instruction")[0]

        # Wait for multi-byte UTF-8 sequences to complete before yielding
        if decoded.endswith("\ufffd") and not stop:
            continue

        delta = decoded[len(shown):]
        shown = decoded
        if delta:
            yield delta
        if stop:
            return

    tail = enc.decode(generated)
    if not raw_mode:
        tail = tail.split("### Instruction")[0]
    if tail[len(shown):]:
        yield tail[len(shown):]


@torch.no_grad()
def generate_full(model, token_ids, max_new, temperature, top_k, top_p, rep, raw_mode=False):
    """Run synchronous generation and return output text plus throughput stats."""
    t0 = time.time()
    chunks = list(
        stream_response(model, token_ids, max_new, temperature, top_k, top_p, rep, raw_mode=raw_mode)
    )
    duration = max(0.01, time.time() - t0)
    text = "".join(chunks)
    n_tok = len(enc.encode_ordinary(text)) if text else 0
    return text, duration, n_tok, n_tok / duration


# ==============================================================================
# Session State & Preset Synchronization
# ==============================================================================
def init_state():
    defaults = {
        "messages": [],
        "pending_prompt": None,
        "regenerate_last": False,
        "preset_ctrl": "Balanced",
        "temp_slider": PRESETS["Balanced"]["temp"],
        "top_k_slider": PRESETS["Balanced"]["top_k"],
        "top_p_slider": PRESETS["Balanced"]["top_p"],
        "rep_slider": PRESETS["Balanced"]["rep"],
        "max_new_slider": 200,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def on_preset_change():
    preset_name = st.session_state.get("preset_ctrl")
    if preset_name in PRESETS:
        cfg = PRESETS[preset_name]
        st.session_state.temp_slider = cfg["temp"]
        st.session_state.top_k_slider = cfg["top_k"]
        st.session_state.top_p_slider = cfg["top_p"]
        st.session_state.rep_slider = cfg["rep"]


init_state()
checkpoints_map = scan_checkpoints()
ckpt_keys = list(checkpoints_map.keys())
default_ckpt = "checkpoints/sft_mine.pt" if "checkpoints/sft_mine.pt" in checkpoints_map else ckpt_keys[0]


# ==============================================================================
# Sidebar: Model, Decoding Controls & Context Budget
# ==============================================================================
with st.sidebar:
    st.markdown('<p class="sidebar-label">Model</p>', unsafe_allow_html=True)
    selected_ckpt_path = st.selectbox(
        "Checkpoint",
        options=ckpt_keys,
        format_func=lambda p: checkpoints_map.get(p, p),
        index=ckpt_keys.index(default_ckpt),
        label_visibility="collapsed",
    )
    is_base_ckpt = os.path.basename(selected_ckpt_path) == "gpt2.pt"
    raw_mode = st.toggle(
        "Raw completion mode",
        value=is_base_ckpt,
        help="Disable instruction wrapping (useful for base pretrained weights like gpt2.pt).",
    )

    st.markdown('<p class="sidebar-label">Sampling Preset</p>', unsafe_allow_html=True)
    st.selectbox(
        "Preset",
        options=list(PRESETS.keys()),
        key="preset_ctrl",
        on_change=on_preset_change,
        label_visibility="collapsed",
    )

    temperature = st.slider("Temperature", 0.05, 1.50, step=0.05, key="temp_slider")
    max_new = st.slider("Max new tokens", 32, 400, step=8, key="max_new_slider")

    with st.expander("Advanced sampling", expanded=False):
        top_k = st.slider("Top-k", 1, 200, step=5, key="top_k_slider")
        top_p = st.slider("Top-p (nucleus)", 0.10, 1.00, step=0.05, key="top_p_slider")
        rep = st.slider("Repetition penalty", 1.00, 1.50, step=0.05, key="rep_slider")

    st.markdown('<p class="sidebar-label">Memory</p>', unsafe_allow_html=True)
    use_history = st.toggle("Multi-turn context", value=True, disabled=raw_mode)
    max_turns = st.slider("History turns", 1, 8, 3) if (use_history and not raw_mode) else 0

    history_text = " ".join(m["content"] for m in st.session_state.messages)
    history_tokens = len(enc.encode_ordinary(history_text)) if history_text else 0
    committed_tokens = min(MAX_CTX, history_tokens + max_new)
    pct_hist = min(100.0, (history_tokens / MAX_CTX) * 100)
    pct_res = min(max(0.0, 100.0 - pct_hist), (max_new / MAX_CTX) * 100)

    st.markdown(
        f"""
        <div class="ctx-meter" aria-label="Context window usage">
          <div class="ctx-meter__row">
            <span>Context budget</span>
            <strong>{committed_tokens} / {MAX_CTX}</strong>
          </div>
          <div class="ctx-track">
            <div class="ctx-fill-history" style="width: {pct_hist:.1f}%"></div>
            <div class="ctx-fill-reserve" style="width: {pct_res:.1f}%"></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height: 0.5rem'></div>", unsafe_allow_html=True)
    col_clr, col_exp = st.columns(2)
    with col_clr:
        if st.button("New chat", width="stretch"):
            st.session_state.messages = []
            st.session_state.pending_prompt = None
            st.session_state.regenerate_last = False
            st.rerun()
    with col_exp:
        if st.session_state.messages:
            st.download_button(
                "Export",
                data=json.dumps(st.session_state.messages, indent=2),
                file_name="gpt2_chat_transcript.json",
                mime="application/json",
                width="stretch",
            )
        else:
            st.button("Export", disabled=True, width="stretch")

    st.caption(f"Runtime: {device.upper()} · PyTorch {torch.__version__}")


# ==============================================================================
# Load Active Checkpoint
# ==============================================================================
try:
    with st.spinner(f"Loading {os.path.basename(selected_ckpt_path)}..."):
        model, model_cfg, _ = load_model(selected_ckpt_path)
    model_params_m = model.num_params() / 1e6
except Exception as exc:
    st.error(f"Could not load checkpoint '{selected_ckpt_path}': {exc}")
    st.stop()


# ==============================================================================
# Top Bar & View Navigation
# ==============================================================================
ckpt_name = os.path.basename(selected_ckpt_path)
origin_tag = "Scratch SFT" if "mine" in ckpt_name else ("Base Pretrained" if is_base_ckpt else "SFT")

st.markdown(
    f"""
    <header class="studio-topbar">
      <div class="studio-brand">
        <div class="studio-mark" aria-hidden="true">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M12 2L2 7l10 5 10-5-10-5z"/>
            <path d="M2 17l10 5 10-5"/>
            <path d="M2 12l10 5 10-5"/>
          </svg>
        </div>
        <div>
          <h1 class="studio-name">GPT-2 Studio</h1>
          <p class="studio-tagline">Autoregressive transformer built and trained from scratch</p>
        </div>
      </div>
      <div class="studio-meta">
        <span class="pill pill--live"><span class="pill-dot"></span>{model_params_m:.0f}M Params</span>
        <span class="pill pill--accent">{html.escape(ckpt_name)} · {origin_tag}</span>
        <span class="pill">{model_cfg.n_layer}L · {model_cfg.n_head}H · {model_cfg.n_embd}D</span>
      </div>
    </header>
    """,
    unsafe_allow_html=True,
)

active_view = st.segmented_control(
    "Workspace",
    options=["Chat", "Tokenizer", "Architecture", "Training"],
    default="Chat",
    label_visibility="collapsed",
)


# ==============================================================================
# VIEW 1: Chat
# ==============================================================================
if active_view == "Chat":
    # Handle regenerate request by removing last assistant message and re-queuing last prompt
    if st.session_state.regenerate_last and len(st.session_state.messages) >= 2:
        st.session_state.regenerate_last = False
        if st.session_state.messages[-1]["role"] == "assistant":
            st.session_state.messages.pop()
        if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
            st.session_state.pending_prompt = st.session_state.messages.pop()["content"]

    # Empty State
    if not st.session_state.messages and not st.session_state.pending_prompt:
        st.markdown(
            f"""
            <section class="empty-stage">
              <h2 class="empty-stage__title">What would you like to explore?</h2>
              <p class="empty-stage__subtitle">
                Running <strong>{html.escape(ckpt_name)}</strong> ({model_params_m:.0f}M parameters, {model_cfg.block_size}-token window).
                Outputs are generated probabilistically and may contain factual errors.
              </p>
            </section>
            """,
            unsafe_allow_html=True,
        )

        # Centered 2x2 interactive starter prompt grid with aligned header
        _, grid_col, _ = st.columns([0.5, 5, 0.5])
        with grid_col:
            st.markdown('<p class="starter-section-label">Suggested prompts</p>', unsafe_allow_html=True)
            row1 = st.columns(2, gap="small")
            row2 = st.columns(2, gap="small")
            slots = [row1[0], row1[1], row2[0], row2[1]]
            for idx, item in enumerate(STARTER_PROMPTS):
                with slots[idx]:
                    if st.button(item["label"], key=f"starter_{idx}", width="stretch"):
                        st.session_state.pending_prompt = item["prompt"]
                        st.rerun()

    # Conversation Thread
    for idx, msg in enumerate(st.session_state.messages):
        avatar_icon = ":material/person:" if msg["role"] == "user" else ":material/memory:"
        with st.chat_message(msg["role"], avatar=avatar_icon):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                stats = msg.get("stats", {})
                is_last = idx == len(st.session_state.messages) - 1
                st.markdown(
                    f"""
                    <div class="msg-meta">
                      <span><strong>{stats.get('tok_per_sec', 0):.1f}</strong> tok/s</span>
                      <span><strong>{stats.get('duration_sec', 0):.2f}s</strong></span>
                      <span><strong>{stats.get('token_count', 0)}</strong> tokens</span>
                      <span><strong>{stats.get('context_tokens', 0)}</strong> / {MAX_CTX} ctx</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if is_last:
                    with st.container(horizontal=True, gap="small"):
                        if st.button("Regenerate", key="regen_btn", icon=":material/refresh:", width="content"):
                            st.session_state.regenerate_last = True
                            st.rerun()
                        with st.popover("Prompt", icon=":material/code:", width="content"):
                            st.caption("Exact prompt sent to the model")
                            st.code(msg.get("raw_prompt", ""), language="markdown")

    # Input Bar (strictly scoped to Chat view)
    typed_input = st.chat_input("Message GPT-2...")
    queued_input = st.session_state.pending_prompt
    st.session_state.pending_prompt = None
    active_prompt = typed_input or queued_input

    if active_prompt:
        history_before = list(st.session_state.messages)
        st.session_state.messages.append({"role": "user", "content": active_prompt})
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(active_prompt)

        prompt_ids, used_turns, raw_prompt = assemble_context(
            history_before, active_prompt, max_new, max_turns, raw_mode=raw_mode
        )

        with st.chat_message("assistant", avatar=":material/memory:"):
            t_start = time.time()
            reply_text = st.write_stream(
                stream_response(
                    model, prompt_ids, max_new, temperature, top_k, top_p, rep, raw_mode=raw_mode
                )
            )
            elapsed = max(0.01, time.time() - t_start)
            n_out = len(enc.encode_ordinary(reply_text)) if reply_text else 0
            tok_sec = n_out / elapsed

            stats = {
                "duration_sec": elapsed,
                "token_count": n_out,
                "tok_per_sec": tok_sec,
                "context_tokens": len(prompt_ids) + n_out,
                "earlier_turns": used_turns,
            }
            st.markdown(
                f"""
                <div class="msg-meta">
                  <span><strong>{tok_sec:.1f}</strong> tok/s</span>
                  <span><strong>{elapsed:.2f}s</strong></span>
                  <span><strong>{n_out}</strong> tokens</span>
                  <span><strong>{len(prompt_ids) + n_out}</strong> / {MAX_CTX} ctx</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": reply_text,
                "stats": stats,
                "raw_prompt": raw_prompt,
            }
        )
        st.rerun()


# ==============================================================================
# VIEW 2: BPE Tokenizer Lab
# ==============================================================================
elif active_view == "Tokenizer":
    st.subheader("Byte-Pair Encoding Lab")
    st.caption(
        "Inspect how GPT-2 splits text into 50,257 subword tokens. Leading spaces are shown as ␣ and newlines as ↵."
    )

    sample_text = st.text_area(
        "Input text",
        value="GPT-2 uses causal self-attention with 12 layers and 12 heads to predict the next token.",
        height=100,
    )

    if sample_text:
        tids = enc.encode_ordinary(sample_text)
        n_tok = len(tids)
        n_chr = len(sample_text)
        ratio = n_chr / max(1, n_tok)

        st.markdown(
            f"""
            <div class="metric-grid--4">
              <div class="metric-tile"><div class="metric-tile__val">{n_chr}</div><div class="metric-tile__lbl">Characters</div></div>
              <div class="metric-tile"><div class="metric-tile__val">{n_tok}</div><div class="metric-tile__lbl">Tokens</div></div>
              <div class="metric-tile"><div class="metric-tile__val">{ratio:.2f}</div><div class="metric-tile__lbl">Chars / Token</div></div>
              <div class="metric-tile"><div class="metric-tile__val">{(n_tok / MAX_CTX) * 100:.1f}%</div><div class="metric-tile__lbl">Context Used</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        chips = []
        for idx, tid in enumerate(tids):
            pal = TOKEN_PALETTE[idx % len(TOKEN_PALETTE)]
            raw_b = enc.decode_single_token_bytes(tid)
            try:
                tok_str = raw_b.decode("utf-8")
                vis_str = tok_str.replace(" ", "␣").replace("\n", "↵")
            except UnicodeDecodeError:
                vis_str = repr(raw_b)
            safe_vis = html.escape(vis_str)
            chips.append(
                f'<span class="tok-chip" style="background:{pal["bg"]}; border-color:{pal["border"]}; color:{pal["fg"]};" title="Token ID {tid}">'
                f'{safe_vis}<span class="tok-chip__id">{tid}</span></span>'
            )

        st.markdown(f'<div class="token-stream">{"".join(chips)}</div>', unsafe_allow_html=True)

        with st.expander("Token byte table", expanded=False):
            rows = []
            for idx, tid in enumerate(tids):
                raw_b = enc.decode_single_token_bytes(tid)
                decoded = raw_b.decode("utf-8", errors="replace")
                rows.append(
                    {
                        "Index": idx,
                        "Token": repr(decoded),
                        "ID": tid,
                        "Bytes": len(raw_b),
                        "Hex": " ".join(f"{b:02x}" for b in raw_b),
                    }
                )
            st.dataframe(rows, width="stretch", height=280)


# ==============================================================================
# VIEW 3: Architecture & Side-by-Side Comparison
# ==============================================================================
elif active_view == "Architecture":
    st.subheader("Transformer Architecture")
    st.caption(f"Live tensor geometry for {ckpt_name} implemented in model.py.")

    head_dim = model_cfg.n_embd // model_cfg.n_head
    st.markdown(
        f"""
        <div class="metric-grid--3">
          <div class="metric-tile"><div class="metric-tile__val">{model_params_m:.1f}M</div><div class="metric-tile__lbl">Parameters</div></div>
          <div class="metric-tile"><div class="metric-tile__val">{model_cfg.n_layer}</div><div class="metric-tile__lbl">Blocks</div></div>
          <div class="metric-tile"><div class="metric-tile__val">{model_cfg.n_head}</div><div class="metric-tile__lbl">Attn Heads</div></div>
          <div class="metric-tile"><div class="metric-tile__val">{head_dim}</div><div class="metric-tile__lbl">Head Dim</div></div>
          <div class="metric-tile"><div class="metric-tile__val">{model_cfg.n_embd}</div><div class="metric-tile__lbl">Hidden Dim</div></div>
          <div class="metric-tile"><div class="metric-tile__val">{model_cfg.block_size}</div><div class="metric-tile__lbl">Context</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"""
            <div class="stage-card">
              <div class="stage-card__head">
                <span class="stage-card__title">1. Token & Position Embeddings</span>
                <span class="pill pill--accent">Input</span>
              </div>
              <div class="stage-card__body">
                Token table <code>wte ({model_cfg.vocab_size} × {model_cfg.n_embd})</code> summed with learned
                positional table <code>wpe ({model_cfg.block_size} × {model_cfg.n_embd})</code>.
              </div>
            </div>
            <div class="stage-card">
              <div class="stage-card__head">
                <span class="stage-card__title">2. Causal Self-Attention</span>
                <span class="pill">{model_cfg.n_head} Heads</span>
              </div>
              <div class="stage-card__body">
                Fused QKV projection <code>(3 × {model_cfg.n_embd})</code>, FlashAttention with causal lower-triangular
                mask, and residual projection scaled by <code>(2 × {model_cfg.n_layer})^(-0.5)</code>.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="stage-card">
              <div class="stage-card__head">
                <span class="stage-card__title">3. Pre-LN Feed-Forward MLP</span>
                <span class="pill">4× Expansion</span>
              </div>
              <div class="stage-card__body">
                Projects <code>{model_cfg.n_embd} → {4 * model_cfg.n_embd}</code> through
                <code>GELU(approximate='tanh')</code> and contracts back to <code>{model_cfg.n_embd}</code>.
              </div>
            </div>
            <div class="stage-card">
              <div class="stage-card__head">
                <span class="stage-card__title">4. Final Norm & Tied LM Head</span>
                <span class="pill pill--live">Output</span>
              </div>
              <div class="stage-card__body">
                <code>ln_f</code> normalizes final hidden states before projecting to <code>{model_cfg.vocab_size}</code>
                logits via weights tied directly to <code>wte</code>.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Side-by-Side Checkpoint Comparison")
    st.caption("Evaluate two checkpoints on the same instruction using current sidebar sampling settings.")

    cmp_a, cmp_b = st.columns(2)
    with cmp_a:
        idx_a = ckpt_keys.index("checkpoints/sft_mine.pt") if "checkpoints/sft_mine.pt" in ckpt_keys else 0
        path_a = st.selectbox("Model A", ckpt_keys, format_func=lambda p: checkpoints_map[p], index=idx_a, key="cmp_a")
    with cmp_b:
        idx_b = (
            ckpt_keys.index("checkpoints/sft_openai_large.pt")
            if "checkpoints/sft_openai_large.pt" in ckpt_keys
            else min(1, len(ckpt_keys) - 1)
        )
        path_b = st.selectbox("Model B", ckpt_keys, format_func=lambda p: checkpoints_map[p], index=idx_b, key="cmp_b")

    cmp_prompt = st.text_input(
        "Benchmark prompt",
        value="Explain why the sky appears blue during the day and red at sunset.",
    )
    if st.button("Compare outputs", type="primary"):
        out_a, out_b = st.columns(2)
        for col, cpath, label in [(out_a, path_a, "Model A"), (out_b, path_b, "Model B")]:
            with col:
                st.caption(f"{label} · `{os.path.basename(cpath)}`")
                try:
                    m_cmp, _, _ = load_model(cpath)
                    c_raw = os.path.basename(cpath) == "gpt2.pt"
                    p_ids = format_turn(cmp_prompt, raw_mode=c_raw)
                    with st.spinner("Generating..."):
                        txt, dur, cnt, spd = generate_full(
                            m_cmp, p_ids, max_new, temperature, top_k, top_p, rep, raw_mode=c_raw
                        )
                    st.markdown(txt)
                    st.caption(f"{spd:.1f} tok/s · {cnt} tokens · {dur:.2f}s")
                except Exception as exc:
                    st.error(f"Failed: {exc}")

    with st.expander("Parameter tensor breakdown", expanded=False):
        param_rows = [
            {
                "Name": name,
                "Shape": str(list(p.shape)),
                "Params": f"{p.numel():,}",
                "MB": f"{(p.numel() * p.element_size()) / (1024 * 1024):.2f}",
            }
            for name, p in model.named_parameters()
        ]
        st.dataframe(param_rows, width="stretch", height=300)


# ==============================================================================
# VIEW 4: Training & Loss
# ==============================================================================
elif active_view == "Training":
    st.subheader("Pretraining & Fine-Tuning")
    st.caption("Pretrained on FineWeb-Edu from scratch, then instruction-tuned on Alpaca, Dolly, and UltraChat.")

    log_file = "gpt2_log.txt"
    if os.path.exists(log_file):
        try:
            log_data = np.loadtxt(log_file)
            steps = log_data[:, 0].astype(int)
            train_loss = log_data[:, 1]
            val_loss = log_data[:, 2]

            st.markdown(
                f"""
                <div class="metric-grid--4">
                  <div class="metric-tile"><div class="metric-tile__val">{steps[-1]:,}</div><div class="metric-tile__lbl">Steps</div></div>
                  <div class="metric-tile"><div class="metric-tile__val">{train_loss[0]:.2f}</div><div class="metric-tile__lbl">Initial Loss</div></div>
                  <div class="metric-tile"><div class="metric-tile__val">{val_loss[-1]:.4f}</div><div class="metric-tile__lbl">Final Val Loss</div></div>
                  <div class="metric-tile"><div class="metric-tile__val">{np.exp(val_loss[-1]):.2f}</div><div class="metric-tile__lbl">Val Perplexity</div></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.line_chart(
                data={
                    "Step": steps,
                    "Train Loss": train_loss,
                    "Validation Loss": val_loss,
                },
                x="Step",
                y=["Train Loss", "Validation Loss"],
                color=["#6366f1", "#34d399"],
            )
        except Exception as exc:
            st.warning(f"Could not parse {log_file}: {exc}")
    else:
        st.info("No `gpt2_log.txt` found in the workspace.")

    st.markdown(
        """
        <div class="stage-card">
          <div class="stage-card__head">
            <span class="stage-card__title">Training Configuration Summary</span>
            <span class="pill">FineWeb-Edu → SFT</span>
          </div>
          <div class="stage-card__body">
            <strong>Pretraining:</strong> AdamW (<code>lr=6e-4</code>, <code>weight_decay=0.1</code>, <code>betas=(0.9, 0.95)</code>),
            715-step linear warmup with cosine decay to 10% min LR.<br>
            <strong>Fine-tuning:</strong> Supervised Fine-Tuning on conversational instruction turns with cross-entropy
            loss masked exclusively to <code>### Response:</code> target tokens.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if os.path.exists("pretrain_loss.png"):
        with st.expander("Original matplotlib export (pretrain_loss.png)", expanded=False):
            st.image("pretrain_loss.png", width="stretch")

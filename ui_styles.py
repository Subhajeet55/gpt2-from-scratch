"""
Design System Tokens & Minimalist Styles for GPT-2 Studio.
Aligned with KnowledgeBase/Design (W3C Design Tokens, WCAG 2.2 AA, Visual Polish).
"""

STUDIO_CSS = """
<style>
/* =====================================================================
   W3C DESIGN TOKENS (from assets/tokens.css)
   ===================================================================== */
:root {
  --ds-surface-default: #0f172a;
  --ds-surface-raised: #1e293b;
  --ds-surface-subtle: rgba(30, 41, 59, 0.55);
  --ds-surface-hover: rgba(51, 65, 85, 0.5);

  --ds-text-primary: #f1f5f9;
  --ds-text-secondary: #94a3b8;
  --ds-text-muted: #64748b;

  --ds-accent: #6366f1;
  --ds-accent-soft: rgba(99, 102, 241, 0.14);
  --ds-accent-text: #a5b4fc;
  --ds-accent-border: rgba(129, 140, 248, 0.35);

  --ds-success-soft: rgba(34, 197, 94, 0.12);
  --ds-success-text: #86efac;
  --ds-border-default: rgba(148, 163, 184, 0.15);
  --ds-border-strong: rgba(148, 163, 184, 0.30);

  --ds-radius-sm: 8px;
  --ds-radius-md: 12px;
  --ds-radius-lg: 16px;
  --ds-radius-full: 9999px;

  --ds-font-sans: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  --ds-font-mono: ui-monospace, "SF Mono", "Cascadia Code", "Roboto Mono", monospace;
}

/* =====================================================================
   LAYOUT & CHROME (Clear Streamlit top bar + generous bottom clearance)
   ===================================================================== */
.stApp {
  background-color: var(--ds-surface-default);
  color: var(--ds-text-primary);
  font-family: var(--ds-font-sans);
}

header[data-testid="stHeader"] {
  background: transparent !important;
  border-bottom: none !important;
}

.stAppViewContainer .main .block-container,
section.main .block-container {
  max-width: 960px !important;
  padding-top: 3.5rem !important;
  padding-bottom: 5.5rem !important;
}

section[data-testid="stSidebar"] {
  background-color: #0b1120;
  border-right: 1px solid var(--ds-border-default);
}

section[data-testid="stSidebar"] .block-container,
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
  padding-top: 0.65rem !important;
  padding-bottom: 1rem !important;
}

section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] {
  gap: 0.55rem !important;
}

/* Remove blinking text cursor & tiny focus rectangle on selectbox's inner hidden input */
div[data-testid="stSelectbox"] input,
div[data-testid="stSelectbox"] input:focus,
div[data-testid="stSelectbox"] input:focus-visible {
  caret-color: transparent !important;
  outline: none !important;
  box-shadow: none !important;
  border: none !important;
  cursor: pointer !important;
}

div[data-testid="stSelectbox"] [data-baseweb="select"] > div {
  cursor: pointer !important;
}

hr {
  border-color: var(--ds-border-default) !important;
  margin-block: 0.65rem !important;
}

/* =====================================================================
   TOP HEADER BAR
   ===================================================================== */
.studio-topbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem 1rem;
  padding: 0 0 0.85rem 0;
  margin-bottom: 0.65rem;
  border-bottom: 1px solid var(--ds-border-default);
  flex-wrap: wrap;
}

.studio-brand {
  display: flex;
  align-items: center;
  gap: 0.7rem;
}

.studio-mark {
  display: grid;
  place-items: center;
  width: 32px;
  height: 32px;
  border-radius: var(--ds-radius-sm);
  background: var(--ds-accent-soft);
  border: 1px solid var(--ds-accent-border);
  color: var(--ds-accent-text);
  flex-shrink: 0;
}

.studio-name {
  margin: 0 !important;
  padding: 0 !important;
  font-size: 1.125rem !important;
  font-weight: 650 !important;
  letter-spacing: -0.015em;
  color: var(--ds-text-primary);
  line-height: 1.25 !important;
}

.studio-tagline {
  margin: 0.1rem 0 0 0;
  font-size: 0.78rem;
  color: var(--ds-text-secondary);
}

.studio-meta {
  display: flex;
  align-items: center;
  gap: 0.45rem;
  flex-wrap: wrap;
}

.pill {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.22rem 0.6rem;
  border-radius: var(--ds-radius-full);
  font-size: 0.73rem;
  font-weight: 500;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
  flex-shrink: 0;
  border: 1px solid var(--ds-border-default);
  background: var(--ds-surface-subtle);
  color: var(--ds-text-secondary);
}

.pill--accent {
  background: var(--ds-accent-soft);
  border-color: var(--ds-accent-border);
  color: var(--ds-accent-text);
}

.pill--live {
  background: var(--ds-success-soft);
  border-color: rgba(34, 197, 94, 0.28);
  color: var(--ds-success-text);
}

.pill-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: currentColor;
}

/* =====================================================================
   SIDEBAR CONTROLS & CONTEXT METER
   ===================================================================== */
.sidebar-label {
  font-size: 0.7rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--ds-text-muted);
  margin: 0.35rem 0 0.15rem 0;
}

.ctx-meter {
  padding: 0.55rem 0.7rem;
  border-radius: var(--ds-radius-sm);
  background: var(--ds-surface-subtle);
  border: 1px solid var(--ds-border-default);
  margin-top: 0.35rem;
}

.ctx-meter__row {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  font-size: 0.73rem;
  color: var(--ds-text-secondary);
  margin-bottom: 0.35rem;
  font-variant-numeric: tabular-nums;
}

.ctx-meter__row strong {
  color: var(--ds-text-primary);
  font-family: var(--ds-font-mono);
  font-size: 0.73rem;
}

.ctx-track {
  height: 5px;
  width: 100%;
  border-radius: var(--ds-radius-full);
  background: rgba(15, 23, 42, 0.9);
  overflow: hidden;
  display: flex;
}

.ctx-fill-history {
  height: 100%;
  background: var(--ds-accent);
  transition: width 200ms ease;
}

.ctx-fill-reserve {
  height: 100%;
  background: rgba(148, 163, 184, 0.3);
  transition: width 200ms ease;
}

/* =====================================================================
   CHAT EMPTY STATE & STARTER PROMPTS
   ===================================================================== */
.empty-stage {
  max-width: 620px;
  margin: 0.6rem auto 0.65rem auto;
  text-align: center;
}

.empty-stage__title {
  font-size: 1.55rem !important;
  font-weight: 650 !important;
  letter-spacing: -0.025em;
  color: var(--ds-text-primary);
  margin: 0 0 0.4rem 0 !important;
}

.empty-stage__subtitle {
  font-size: 0.88rem;
  line-height: 1.5;
  color: var(--ds-text-secondary);
  margin: 0 auto;
  max-width: 52ch;
}

.starter-section-label {
  font-size: 0.72rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--ds-text-muted);
  margin: 0.5rem 0 0.45rem 0;
}

/* Uniform, aligned clickable starter prompt cards */
[class*="st-key-starter_"] {
  height: 100%;
}

[class*="st-key-starter_"] button {
  height: 100% !important;
  min-height: 4.4rem !important;
  padding: 0.75rem 0.95rem !important;
  border-radius: var(--ds-radius-md) !important;
  border: 1px solid var(--ds-border-default) !important;
  background: var(--ds-surface-subtle) !important;
  color: var(--ds-text-primary) !important;
  text-align: left !important;
  justify-content: flex-start !important;
  align-items: flex-start !important;
  transition: background-color 150ms ease, border-color 150ms ease !important;
}

[class*="st-key-starter_"] button:hover {
  background: var(--ds-surface-hover) !important;
  border-color: var(--ds-accent-border) !important;
}

[class*="st-key-starter_"] button p {
  font-size: 0.84rem !important;
  line-height: 1.45 !important;
  text-align: left !important;
  white-space: normal !important;
  color: var(--ds-text-secondary) !important;
  margin: 0 !important;
}

[class*="st-key-starter_"] button p strong {
  color: var(--ds-text-primary) !important;
  font-weight: 600 !important;
}

/* =====================================================================
   CHAT STREAM, AVATARS & TELEMETRY
   ===================================================================== */
div[data-testid="stChatMessage"] {
  background: transparent;
  padding: 0.85rem 0;
  border-bottom: 1px solid rgba(148, 163, 184, 0.08);
}

div[data-testid="stChatMessage"]:has([data-testid*="user" i]) {
  background: var(--ds-surface-subtle);
  border: 1px solid var(--ds-border-default);
  border-radius: var(--ds-radius-md);
  padding: 0.85rem 1.05rem;
  margin-block: 0.45rem;
}

/* Calm slate/indigo chat avatars instead of bright red/orange defaults */
div[data-testid="stChatMessageAvatarUser"] {
  background-color: #334155 !important;
  color: #f1f5f9 !important;
}

div[data-testid="stChatMessageAvatarAssistant"] {
  background-color: var(--ds-accent-soft) !important;
  border: 1px solid var(--ds-accent-border) !important;
  color: var(--ds-accent-text) !important;
}

.msg-meta {
  display: flex;
  align-items: center;
  gap: 0.85rem;
  flex-wrap: wrap;
  margin-top: 0.45rem;
  margin-bottom: 0.25rem;
  font-family: var(--ds-font-mono);
  font-size: 0.72rem;
  color: var(--ds-text-muted);
  font-variant-numeric: tabular-nums;
}

.msg-meta strong {
  color: var(--ds-text-secondary);
  font-weight: 500;
}

/* Keep action buttons compact and single-line */
[class*="st-key-regen_"] button,
div[data-testid="stPopover"] button {
  white-space: nowrap !important;
  min-height: 2rem !important;
  padding: 0.25rem 0.7rem !important;
  font-size: 0.8rem !important;
}

/* =====================================================================
   BPE TOKENIZER CHIPS
   ===================================================================== */
.token-stream {
  display: flex;
  flex-wrap: wrap;
  gap: 0.35rem;
  padding: 1rem;
  border-radius: var(--ds-radius-md);
  background: #0b1120;
  border: 1px solid var(--ds-border-default);
  line-height: 1.8;
}

.tok-chip {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.18rem 0.48rem;
  border-radius: 6px;
  font-family: var(--ds-font-mono);
  font-size: 0.825rem;
  border: 1px solid;
}

.tok-chip__id {
  font-size: 0.68rem;
  opacity: 0.72;
  padding-left: 0.3rem;
  border-left: 1px solid currentColor;
}

/* =====================================================================
   SPEC GRIDS & ARCHITECTURE BLOCKS (Never wrap 3+1 orphan!)
   ===================================================================== */
.metric-grid--4 {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0.75rem;
  margin-block: 0.75rem 1.25rem;
}

.metric-grid--3 {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.75rem;
  margin-block: 0.75rem 1.25rem;
}

@media (max-width: 680px) {
  .metric-grid--4,
  .metric-grid--3 {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}

.metric-tile {
  padding: 0.85rem 1rem;
  border-radius: var(--ds-radius-md);
  background: var(--ds-surface-subtle);
  border: 1px solid var(--ds-border-default);
}

.metric-tile__val {
  font-size: 1.3rem;
  font-weight: 650;
  color: var(--ds-text-primary);
  font-variant-numeric: tabular-nums;
  line-height: 1.2;
}

.metric-tile__lbl {
  margin-top: 0.2rem;
  font-size: 0.7rem;
  font-weight: 500;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--ds-text-secondary);
}

.stage-card {
  padding: 0.95rem 1.1rem;
  border-radius: var(--ds-radius-md);
  background: var(--ds-surface-subtle);
  border: 1px solid var(--ds-border-default);
  margin-bottom: 0.75rem;
}

.stage-card__head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  margin-bottom: 0.45rem;
}

.stage-card__title {
  font-size: 0.92rem;
  font-weight: 600;
  color: var(--ds-text-primary);
}

.stage-card__body {
  font-size: 0.83rem;
  line-height: 1.55;
  color: var(--ds-text-secondary);
}

.stage-card__body code {
  color: var(--ds-accent-text);
  background: rgba(99, 102, 241, 0.1);
  padding: 0.1rem 0.3rem;
  border-radius: 4px;
  font-size: 0.8em;
}

/* =====================================================================
   CHAT INPUT & ACCESSIBILITY FOCUS RINGS
   ===================================================================== */
div[data-testid="stChatInput"] {
  border-radius: var(--ds-radius-md) !important;
  border: 1px solid var(--ds-border-strong) !important;
  background-color: var(--ds-surface-raised) !important;
}

div[data-testid="stChatInput"] textarea::placeholder {
  color: var(--ds-text-secondary) !important;
  opacity: 0.85 !important;
}

div[data-testid="stChatInput"]:focus-within {
  border-color: var(--ds-accent) !important;
  box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.25) !important;
}

button:focus-visible,
[tabindex]:not(input):focus-visible {
  outline: 2px solid var(--ds-accent) !important;
  outline-offset: 2px !important;
}

@media (prefers-reduced-motion: reduce) {
  * {
    transition-duration: 0.01ms !important;
    animation-duration: 0.01ms !important;
  }
}
</style>
"""

TOKEN_PALETTE = [
    {"bg": "rgba(99, 102, 241, 0.16)", "border": "rgba(129, 140, 248, 0.4)", "fg": "#c7d2fe"},
    {"bg": "rgba(16, 185, 129, 0.15)", "border": "rgba(52, 211, 153, 0.38)", "fg": "#a7f3d0"},
    {"bg": "rgba(245, 158, 11, 0.15)", "border": "rgba(251, 191, 36, 0.38)", "fg": "#fde68a"},
    {"bg": "rgba(56, 189, 248, 0.15)", "border": "rgba(125, 211, 252, 0.38)", "fg": "#bae6fd"},
    {"bg": "rgba(168, 85, 247, 0.15)", "border": "rgba(192, 132, 252, 0.38)", "fg": "#e9d5ff"},
]

STARTER_PROMPTS = [
    {
        "label": "**Explain Causal Self-Attention**  \nHow masked multi-head attention works with a clear analogy",
        "prompt": "Explain how multi-head causal self-attention works in a GPT transformer, using a clear analogy.",
    },
    {
        "label": "**Write GPT-2 MLP in PyTorch**  \nImplement the 4x expansion feed-forward block with GELU",
        "prompt": "Write a clean PyTorch implementation of the GPT-2 MLP module with GELU activation and explain why 4x expansion is used.",
    },
    {
        "label": "**Pretraining vs. SFT**  \nCompare FineWeb-Edu pretraining with instruction fine-tuning",
        "prompt": "What is the difference between pre-training a base language model on FineWeb and Supervised Fine-Tuning (SFT) for chat?",
    },
    {
        "label": "**Creative Writing Sample**  \nShort sci-fi vignette from a deep-space probe near Saturn",
        "prompt": "Write a short, vivid sci-fi story about an autonomous AI space probe waking up near the rings of Saturn.",
    },
]

PRESETS = {
    "Balanced": {"temp": 0.70, "top_k": 50, "top_p": 0.90, "rep": 1.15},
    "Precise":  {"temp": 0.35, "top_k": 30, "top_p": 0.85, "rep": 1.20},
    "Creative": {"temp": 0.95, "top_k": 80, "top_p": 0.95, "rep": 1.10},
    "Greedy":   {"temp": 0.10, "top_k": 10, "top_p": 0.70, "rep": 1.25},
}

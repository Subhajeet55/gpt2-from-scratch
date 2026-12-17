# GPT-2 From Scratch — Studio

A PyTorch implementation of GPT-2 built and trained from scratch, paired with a minimalist Streamlit studio UI aligned with the W3C design tokens and accessibility guidance in `assets/`.

## Results

| Model | Parameters | Data | Best validation loss |
|---|---|---|---|
| Tiny | 0.8M | Tiny Shakespeare (characters) | 2.03 at step 999 |
| Small | 10.7M | Tiny Shakespeare (characters) | 1.47 at step 1,750 |
| GPT-2 124M | 124M | FineWeb-Edu (BPE), about 2.5B training tokens | 3.30 at step 4,767 |

The character and BPE losses use different vocabularies, so they can't be compared with each other. Small overfits after step 1,750: its final validation loss is 1.72.

![GPT-2 124M pretraining loss](pretrain_loss.png)

## Files

| File | Purpose |
|---|---|
| `model.py` | The GPT-2 model, including loading of OpenAI's weights |
| `prepare_char.py`, `prepare_fineweb.py` | Download and tokenize the data |
| `train.py` | Pretraining for every size, with resume and multi-GPU support |
| `sft.py` | Instruction fine-tuning on Alpaca, Dolly and UltraChat |
| `modal_app.py` | Runs data preparation, training and fine-tuning on Modal |
| `sample.py`, `chat.py` | Text generation and terminal chat |
| `app.py`, `ui_styles.py` | Streamlit studio |

## Setup

```bash
pip install -r requirements.txt
```

## Train and Generate

Tiny runs on a CPU:

```bash
python prepare_char.py
python train.py --size tiny --max_steps 1000
python sample.py --size tiny
```

GPT-2 124M needs a large GPU and about 5 GB of disk space for the tokenized data:

```bash
python prepare_fineweb.py
python train.py --size gpt2 --compile
```

Fine-tune on instructions (needs an NVIDIA GPU), then chat:

```bash
python sft.py --base mine
python chat.py checkpoints/sft_mine.pt
```

Trained checkpoints are not included because of their size. The chat commands and the studio's chat view need one in `checkpoints/`.

## Workspace Views

- **Chat:** Real-time autoregressive token streaming with `Balanced`, `Precise`, `Creative`, and `Greedy` presets, raw completion toggle for base weights (`gpt2.pt`), clickable starter prompts, per-turn throughput telemetry (`tok/s`, latency, token count, context usage), **Regenerate**, raw **Prompt** inspector, and JSON transcript export.
- **Tokenizer:** Interactive GPT-2 BPE segmentation lab with color-coded token chips, visible whitespace (`␣`) and newline (`↵`) markers, compression ratio (`chars/tok`), and byte-level inspection table.
- **Architecture:** Live tensor geometry metrics, 4-stage transformer pipeline summary, parameter breakdown table, and a side-by-side checkpoint comparison arena.
- **Training:** Pretraining loss curve across steps from `gpt2_log.txt`, validation perplexity estimate, and training hyperparameter summary.

## Design Tokens & Layout

- **Tokens & Accessibility:** Slate surface hierarchy (`#0f172a` canvas, `#1e293b` raised controls, `#6366f1` indigo accent) derived from [assets/tokens.css](assets/tokens.css), tabular numbers (`tabular-nums`) for live metrics, WCAG AA contrast, and `prefers-reduced-motion` support.
- **Checkpoint Compatibility:** Automatically filters out 65-token character-level checkpoints (`tiny.pt`, `small.pt`) from the BPE chat selector while supporting all 50,257+ vocab GPT-2 checkpoints (`sft_mine.pt`, `sft_openai.pt`, `sft_openai_large.pt`, `gpt2.pt`).

## Running Locally

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

## Credits

The model and training loop follow Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT) and [build-nanogpt](https://github.com/karpathy/build-nanogpt). The architecture is from OpenAI's GPT-2 paper, "Language Models are Unsupervised Multitask Learners".

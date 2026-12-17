import argparse, math, os, random, time
import torch, tiktoken
from datasets import load_dataset
from model import GPT, GPTConfig

p = argparse.ArgumentParser()
p.add_argument('--base', default='openai', choices=['openai', 'mine'])
p.add_argument('--size', default='gpt2', choices=['gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'],
               help="OpenAI model size (used only with --base openai)")
p.add_argument('--data', default='mix', choices=['alpaca', 'mix'])
p.add_argument('--ultrachat', type=int, default=40000, help='how many UltraChat conversations to use in the mix')
p.add_argument('--epochs', type=int, default=2)
p.add_argument('--lr', type=float, default=1.5e-5)
p.add_argument('--micro_batch', type=int, default=8)
p.add_argument('--grad_accum', type=int, default=4)
p.add_argument('--max_len', type=int, default=1024)
p.add_argument('--max_steps', type=int, default=0)
p.add_argument('--out', default='', help='checkpoint path (default is derived from --base and --size)')
p.add_argument('--fp32_ckpt', action='store_true', help='save fp32 weights (twice the size) instead of bf16')
args = p.parse_args()

device = 'cuda'
torch.manual_seed(1337); random.seed(1337)
torch.backends.cuda.matmul.allow_tf32 = True
enc = tiktoken.get_encoding('gpt2')
EOT = enc.eot_token


# ---------------------------------------------------------------- data
def make_prompt(ins, inp=''):
    ins, inp = (ins or '').strip(), (inp or '').strip()
    if inp:
        return f"### Instruction:\n{ins}\n\n### Input:\n{inp}\n\n### Response:\n"
    return f"### Instruction:\n{ins}\n\n### Response:\n"


# every source is turned into a list of (prompt_text, response_text) turns
def conv_alpaca(r):
    return [(make_prompt(r['instruction'], r['input']), r['output'])]

def conv_dolly(r):
    return [(make_prompt(r['instruction'], r['context']), r['response'])]

def conv_ultrachat(r):
    m, turns = r['messages'], []
    for i in range(0, len(m) - 1, 2):
        if m[i]['role'] != 'user' or m[i + 1]['role'] != 'assistant':
            break
        turns.append((make_prompt(m[i]['content']), m[i + 1]['content']))
    return turns


def build(turns):
    """Concatenate turns exactly like app.py builds its prompt. Loss only on the assistant replies."""
    ids, labels = [], []
    for pr_text, rs_text in turns:
        rs_text = (rs_text or '').strip()
        if len(rs_text) < 2:
            break
        pr = enc.encode_ordinary(pr_text)
        rs = enc.encode_ordinary(rs_text) + [EOT]
        if len(ids) + len(pr) + len(rs) > args.max_len:
            break                              # keep whole turns only
        ids += pr + rs
        labels += [-100] * len(pr) + rs
    if not ids:
        return None
    return ids[:-1], labels[1:]                # next-token shift


def gather():
    sources = []
    ds = load_dataset('yahma/alpaca-cleaned', split='train')
    sources.append(('alpaca', [conv_alpaca(r) for r in ds]))
    if args.data == 'mix':
        ds = load_dataset('databricks/databricks-dolly-15k', split='train')
        sources.append(('dolly', [conv_dolly(r) for r in ds]))
        if args.ultrachat > 0:
            ds = load_dataset('HuggingFaceH4/ultrachat_200k', split='train_sft')
            ds = ds.shuffle(seed=1337).select(range(min(args.ultrachat, len(ds))))
            sources.append(('ultrachat', [conv_ultrachat(r) for r in ds]))
    out = []
    for name, convs in sources:
        built = [b for b in map(build, convs) if b is not None]
        print(f'{name}: {len(convs)} raw -> {len(built)} kept')
        out += built
    return out


def make_batches(data, bs, shuffle):
    """Group similar-length examples so batches waste little padding."""
    idx = list(range(len(data)))
    if shuffle:
        random.shuffle(idx)
    chunk, batches = bs * 64, []
    for s in range(0, len(idx), chunk):
        part = sorted(idx[s:s + chunk], key=lambda i: len(data[i][0]))
        batches += [part[j:j + bs] for j in range(0, len(part), bs)]
    if shuffle:
        random.shuffle(batches)
        batches = [b for b in batches if len(b) == bs]
    return batches


def collate(data, batch):
    L = max(len(data[i][0]) for i in batch)
    X = torch.full((len(batch), L), EOT, dtype=torch.long)
    Y = torch.full((len(batch), L), -100, dtype=torch.long)
    for r, i in enumerate(batch):
        x, y = data[i]
        X[r, :len(x)] = torch.tensor(x)
        Y[r, :len(y)] = torch.tensor(y)
    return X.to(device), Y.to(device)


examples = gather()
random.shuffle(examples)
n_val = min(1000, max(8, len(examples) // 20))
val_ex, train_ex = examples[:n_val], examples[n_val:]
print(f'train {len(train_ex)}  val {len(val_ex)}')
val_batches = make_batches(val_ex, args.micro_batch, False)

# ---------------------------------------------------------------- model
if args.base == 'openai':
    model = GPT.from_pretrained(args.size).to(device)
else:
    ck = torch.load('checkpoints/gpt2.pt', map_location=device, weights_only=False)
    model = GPT(GPTConfig(**ck['config'])).to(device)
    model.load_state_dict(ck['model'])
    del ck
print(f'base={args.base} size={args.size}  params={model.num_params() / 1e6:.2f}M  vocab={model.config.vocab_size}', flush=True)
optimizer = model.configure_optimizers(weight_decay=0.1, learning_rate=args.lr, device_type='cuda')

steps_per_epoch = (len(train_ex) // args.micro_batch) // args.grad_accum
max_steps = args.max_steps or args.epochs * steps_per_epoch
warmup, min_lr = max(50, int(0.03 * max_steps)), args.lr * 0.1
print(f'steps/epoch {steps_per_epoch}  total steps {max_steps}  warmup {warmup}', flush=True)

def get_lr(step):
    if step < warmup:
        return args.lr * (step + 1) / warmup
    prog = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    return min_lr + 0.5 * (1 + math.cos(math.pi * prog)) * (args.lr - min_lr)

@torch.no_grad()
def evaluate():
    model.eval()
    tot, n = 0.0, 0
    for b in val_batches:
        x, y = collate(val_ex, b)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            _, loss = model(x, y)
        tot += loss.item(); n += 1
    model.train()
    return tot / n

os.makedirs('checkpoints', exist_ok=True)
if args.out:
    out_path = args.out
else:
    suffix = '' if (args.base == 'mine' or args.size == 'gpt2') else '_' + args.size.split('-')[1]
    out_path = f'checkpoints/sft_{args.base}{suffix}.pt'
best = float('inf')

def save():
    sd = model.state_dict()
    if not args.fp32_ckpt:
        sd = {k: v.to(torch.bfloat16) for k, v in sd.items()}     # half the file size, same quality in bf16 inference
    tmp = out_path + '.tmp'
    torch.save({'model': sd, 'config': model.config.__dict__}, tmp)
    os.replace(tmp, out_path)

print(f'val loss before tuning: {evaluate():.4f}', flush=True)
model.train()
step, t0, done = 0, time.time(), False

for epoch in range(args.epochs):
    batches = make_batches(train_ex, args.micro_batch, True)
    optimizer.zero_grad(set_to_none=True)
    for i, b in enumerate(batches):
        x, y = collate(train_ex, b)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            _, loss = model(x, y)
        (loss / args.grad_accum).backward()
        if (i + 1) % args.grad_accum == 0:
            lr = get_lr(step)
            for g in optimizer.param_groups:
                g['lr'] = lr
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0:
                mem = torch.cuda.max_memory_allocated() / 1e9
                print(f'ep {epoch} step {step}/{max_steps} loss {loss.item():.3f} lr {lr:.2e} norm {norm:.2f} '
                      f'{time.time() - t0:.0f}s  mem {mem:.1f}GB', flush=True)
            if step % 500 == 0 or step == max_steps:
                v = evaluate()
                print(f'>>> step {step} val loss {v:.4f}', flush=True)
                if v < best:
                    best = v; save(); print('    saved best', flush=True)
            if step >= max_steps:
                done = True; break
    if done:
        break
    v = evaluate()
    print(f'=== epoch {epoch} done, val loss {v:.4f}', flush=True)
    if v < best:
        best = v; save(); print('    saved best', flush=True)

if not os.path.exists(out_path):
    save()
print('finished, best val loss', best, '->', out_path)
import os
import glob
import math
import time
import pickle
import argparse
from contextlib import nullcontext
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from model import GPT, GPTConfig

MODEL_SIZES = {
    'tiny':        dict(n_layer=4,  n_head=4,  n_embd=128,  block_size=128,  dropout=0.2),
    'small':       dict(n_layer=6,  n_head=6,  n_embd=384,  block_size=256,  dropout=0.2),
    'gpt2':        dict(n_layer=12, n_head=12, n_embd=768,  block_size=1024, dropout=0.0),
    'gpt2-medium': dict(n_layer=24, n_head=16, n_embd=1024, block_size=1024, dropout=0.0),
    'gpt2-large':  dict(n_layer=36, n_head=20, n_embd=1280, block_size=1024, dropout=0.0),
    'gpt2-xl':     dict(n_layer=48, n_head=25, n_embd=1600, block_size=1024, dropout=0.0),
}

RECIPES = {
    'tiny':        dict(data='shakespeare_char', total_batch=64 * 128, micro_batch=64, lr=1e-3,   max_steps=5000,  warmup=100),
    'small':       dict(data='shakespeare_char', total_batch=64 * 256, micro_batch=64, lr=1e-3,   max_steps=5000,  warmup=100),
    'gpt2':        dict(data='fineweb_edu', total_batch=524288,  micro_batch=16, lr=6e-4,   max_steps=4768,  warmup=715),
    'gpt2-medium': dict(data='fineweb_edu', total_batch=524288,  micro_batch=8,  lr=3e-4,   max_steps=13542, warmup=715),
    'gpt2-large':  dict(data='fineweb_edu', total_batch=524288,  micro_batch=8,  lr=2.5e-4, max_steps=29564, warmup=715),
    'gpt2-xl':     dict(data='fineweb_edu', total_batch=1048576, micro_batch=4,  lr=2e-4,   max_steps=29660, warmup=358),
}

class DataLoader:
    def __init__(self, pattern, block_size, batch_size, device):
        self.files = sorted(glob.glob(pattern))
        assert self.files, f'no files match {pattern}'
        self.data = [np.memmap(f, dtype=np.uint16, mode='r') for f in self.files]
        self.block_size = block_size
        self.batch_size = batch_size
        self.device = device
    def get_batch(self):
        B, T = self.batch_size, self.block_size
        shard = self.data[np.random.randint(len(self.data))]
        ix = torch.randint(len(shard) - T - 1, (B,))
        x = torch.stack([torch.from_numpy(shard[i:i + T].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(shard[i + 1:i + 1 + T].astype(np.int64)) for i in ix])
        if self.device.startswith('cuda'):
            x = x.pin_memory().to(self.device, non_blocking=True)
            y = y.pin_memory().to(self.device, non_blocking=True)
        else:
            x, y = x.to(self.device), y.to(self.device)
        return x, y

parser = argparse.ArgumentParser()
parser.add_argument('--size', default='tiny', choices=list(MODEL_SIZES))
parser.add_argument('--micro_batch', type=int, default=None, help='override micro-batch size')
parser.add_argument('--max_steps', type=int, default=None, help='override number of steps')
parser.add_argument('--compile', action='store_true', help='use torch.compile')
parser.add_argument('--resume', action='store_true', help='continue from the last checkpoint')
args = parser.parse_args()

ddp = int(os.environ.get('RANK', -1)) != -1     
if ddp:
    dist.init_process_group(backend='nccl')
    rank = int(os.environ['RANK'])
    local_rank = int(os.environ['LOCAL_RANK'])
    world_size = int(os.environ['WORLD_SIZE'])
    device = f'cuda:{local_rank}'
    torch.cuda.set_device(device)
else:
    rank, local_rank, world_size = 0, 0, 1
    if torch.cuda.is_available():
        device = 'cuda'
    elif torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'
master = rank == 0                                
device_type = 'cuda' if device.startswith('cuda') else device
torch.manual_seed(1337 + rank)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

if device_type == 'cuda' and torch.cuda.is_bf16_supported():
    dtype = torch.bfloat16
elif device_type == 'cuda':
    dtype = torch.float16                         
else:
    dtype = torch.float32
ctx = torch.autocast(device_type='cuda', dtype=dtype) if device_type == 'cuda' else nullcontext()
scaler = torch.amp.GradScaler('cuda', enabled=(dtype == torch.float16))

size_cfg = MODEL_SIZES[args.size]
recipe = RECIPES[args.size]
micro_batch = args.micro_batch or recipe['micro_batch']
max_steps = args.max_steps or recipe['max_steps']
block_size = size_cfg['block_size']
data_dir = os.path.join('data', recipe['data'])
if recipe['data'] == 'shakespeare_char':
    with open(os.path.join(data_dir, 'meta.pkl'), 'rb') as f:
        vocab_size = pickle.load(f)['vocab_size']
    train_pattern = os.path.join(data_dir, 'train.bin')
    val_pattern = os.path.join(data_dir, 'val.bin')
else:
    vocab_size = 50304                            
    train_pattern = os.path.join(data_dir, 'train_*.bin')
    val_pattern = os.path.join(data_dir, 'val_*.bin')
tokens_per_micro = micro_batch * block_size * world_size
assert recipe['total_batch'] % tokens_per_micro == 0, 'use a power-of-two micro-batch'
grad_accum = recipe['total_batch'] // tokens_per_micro
if master:
    print(f'size={args.size} device={device} dtype={dtype} micro_batch={micro_batch} grad_accum={grad_accum}')
train_loader = DataLoader(train_pattern, block_size, micro_batch, device)
val_loader = DataLoader(val_pattern, block_size, micro_batch, device)

config = GPTConfig(vocab_size=vocab_size, bias=True, **size_cfg)
base_model = GPT(config).to(device)
if master:
    print(f'parameters: {base_model.num_params() / 1e6:.2f}M')
optimizer = base_model.configure_optimizers(weight_decay=0.1, learning_rate=recipe['lr'], device_type=device_type)
os.makedirs('checkpoints', exist_ok=True)
ckpt_path = os.path.join('checkpoints', f'{args.size}.pt')
log_path = os.path.join('checkpoints', f'{args.size}_log.txt')
start_step = 0
if args.resume and os.path.exists(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location=device)
    base_model.load_state_dict(ckpt['model'])
    optimizer.load_state_dict(ckpt['optimizer'])
    start_step = ckpt['step'] + 1
    if master:
        print(f'resuming from step {start_step}')
model = torch.compile(base_model) if args.compile else base_model
if ddp:
    model = DDP(model, device_ids=[local_rank])

def get_lr(step):
    max_lr, warmup = recipe['lr'], recipe['warmup']
    min_lr = max_lr * 0.1
    if step < warmup:
        return max_lr * (step + 1) / warmup
    if step >= max_steps:
        return min_lr
    progress = (step - warmup) / (max_steps - warmup)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * progress)) * (max_lr - min_lr)

@torch.no_grad()
def estimate_loss(eval_iters=20):
    model.eval()
    out = {}
    for name, loader in (('train', train_loader), ('val', val_loader)):
        losses = torch.zeros(eval_iters)
        for i in range(eval_iters):
            x, y = loader.get_batch()
            with ctx:
                _, loss = model(x, y)
                losses[i] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out

eval_interval = 250
log_interval = 10
for step in range(start_step, max_steps):
    last_step = step == max_steps - 1
    
    if step % eval_interval == 0 or last_step:
        losses = estimate_loss()
        tr, va = losses['train'], losses['val']
        if master:
            print(f'step {step}: train loss {tr:.4f}, val loss {va:.4f}')
            with open(log_path, 'a') as f:
                f.write(f'{step} {tr:.4f} {va:.4f}' + chr(10))
            if step > start_step or last_step:
                tmp = ckpt_path + '.tmp'
                torch.save({'model': base_model.state_dict(),
                            'optimizer': optimizer.state_dict(),
                            'config': config.__dict__,
                            'step': step}, tmp)
                os.replace(tmp, ckpt_path)

    t0 = time.time()
    lr = get_lr(step)
    for group in optimizer.param_groups:
        group['lr'] = lr
    
    optimizer.zero_grad(set_to_none=True)
    loss_accum = 0.0
    for micro_step in range(grad_accum):
        x, y = train_loader.get_batch()
        if ddp:
            model.require_backward_grad_sync = (micro_step == grad_accum - 1)
        with ctx:
            _, loss = model(x, y)
            loss = loss / grad_accum
        loss_accum += loss.item()
        scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()
    
    if master and step % log_interval == 0:
        if device_type == 'cuda':
            torch.cuda.synchronize()
        dt = time.time() - t0
        tok_per_sec = recipe['total_batch'] / dt
        print(f'step {step:5d} | loss {loss_accum:.4f} | lr {lr:.2e} | norm {norm:.2f} | {dt * 1000:.0f} ms | {tok_per_sec:,.0f} tok/s')
if ddp:
    dist.destroy_process_group()
import pickle
import argparse
import torch
import tiktoken
from model import GPT, GPTConfig
parser = argparse.ArgumentParser()
parser.add_argument('--size', default='tiny', help='which checkpoint in checkpoints/')
parser.add_argument('--pretrained', default=None, help='gpt2, gpt2-medium, gpt2-large or gpt2-xl')
parser.add_argument('--prompt', default='ROMEO:')
parser.add_argument('--tokens', type=int, default=300)
parser.add_argument('--temperature', type=float, default=0.8)
parser.add_argument('--top_k', type=int, default=200)
parser.add_argument('--samples', type=int, default=3)
args = parser.parse_args()
device = 'cuda' if torch.cuda.is_available() else 'cpu'
if args.pretrained:
    model = GPT.from_pretrained(args.pretrained)
    char_level = False
else:
    ckpt = torch.load(f'checkpoints/{args.size}.pt', map_location=device)
    model = GPT(GPTConfig(**ckpt['config']))
    model.load_state_dict(ckpt['model'])
    char_level = ckpt['config']['vocab_size'] < 1000
model.to(device).eval()
if char_level:
    with open('data/shakespeare_char/meta.pkl', 'rb') as f:
        meta = pickle.load(f)
    encode = lambda s: [meta['stoi'][c] for c in s]
    decode = lambda ids: ''.join(meta['itos'][i] for i in ids)
else:
    enc = tiktoken.get_encoding('gpt2')
    encode = enc.encode_ordinary
    decode = enc.decode
x = torch.tensor(encode(args.prompt), dtype=torch.long, device=device)[None, ...]   # (1, T)
for _ in range(args.samples):
    y = model.generate(x, args.tokens, temperature=args.temperature, top_k=args.top_k)
    ids = [t for t in y[0].tolist() if t < 50257]   # drop the never-used padding ids
    print(decode(ids))
    print('-' * 60)
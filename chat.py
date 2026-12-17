import sys, torch, tiktoken
from model import GPT, GPTConfig

path = sys.argv[1] if len(sys.argv) > 1 else 'checkpoints/sft_openai_large.pt'
device = 'cuda' if torch.cuda.is_available() else 'cpu'
ck = torch.load(path, map_location=device, weights_only=False)
model = GPT(GPTConfig(**ck['config'])).to(device)
model.load_state_dict(ck['model']); model.eval()
enc = tiktoken.get_encoding('gpt2'); EOT = enc.eot_token

@torch.no_grad()
def reply(ins, max_new=200, temperature=0.7, top_k=50, rep=1.15):
    ids = torch.tensor([enc.encode_ordinary(f"### Instruction:\n{ins}\n\n### Response:\n")], device=device)
    start = ids.shape[1]
    for _ in range(max_new):
        with torch.autocast(device, dtype=torch.bfloat16, enabled=(device == 'cuda')):
            logits, _ = model(ids[:, -1024:])
        logits = logits[:, -1, :].float()
        logits[:, 50257:] = -float('inf')
        for t in set(ids[0, start:].tolist()):
            logits[0, t] = logits[0, t] / rep if logits[0, t] > 0 else logits[0, t] * rep
        logits = logits / temperature
        v, _ = torch.topk(logits, top_k)
        logits[logits < v[:, [-1]]] = -float('inf')
        nxt = torch.multinomial(torch.softmax(logits, dim=-1), 1)
        if nxt.item() == EOT:
            break
        ids = torch.cat([ids, nxt], dim=1)
    return enc.decode(ids[0, start:].tolist())

print(f'Loaded {path} on {device}. Type a message (empty line to quit).')
while True:
    q = input('\nYou: ').strip()
    if not q:
        break
    print('Bot:', reply(q))
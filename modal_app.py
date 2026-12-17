import os, subprocess, time
import modal

app = modal.App("gpt2-124m")
vol = modal.Volume.from_name("gpt2-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("build-essential")
    .pip_install("torch", "numpy", "tiktoken", "datasets", "transformers", "tqdm", "requests")
    .add_local_file("model.py", "/root/model.py")
    .add_local_file("train.py", "/root/train.py")
    .add_local_file("prepare_fineweb.py", "/root/prepare_fineweb.py")
    .add_local_file("sft.py", "/root/sft.py")
)

def run_with_commits(cmd):
    """Run a command in /vol and commit the volume every 5 minutes so checkpoints survive."""
    p = subprocess.Popen(cmd, cwd="/vol")
    last = time.time()
    while p.poll() is None:
        time.sleep(10)
        if time.time() - last > 300:
            vol.commit()
            last = time.time()
    vol.commit()
    if p.returncode != 0:
        raise RuntimeError(f"command failed with code {p.returncode}")

@app.function(image=image)
def check():
    print(subprocess.run("wc -c /root/model.py /root/train.py /root/prepare_fineweb.py /root/sft.py",
                         shell=True, capture_output=True, text=True).stdout)

@app.function(image=image, volumes={"/vol": vol}, cpu=8, timeout=60 * 60 * 20)
def prepare():
    run_with_commits(["python", "/root/prepare_fineweb.py"])

@app.function(image=image, volumes={"/vol": vol}, gpu="A100-80GB", timeout=60 * 60 * 24)
def train(max_steps: int = 0, micro_batch: int = 32):
    cmd = ["python", "/root/train.py", "--size", "gpt2", "--compile",
           "--micro_batch", str(micro_batch), "--resume"]
    if max_steps:
        cmd += ["--max_steps", str(max_steps)]
    run_with_commits(cmd)

# the original 124M Alpaca-only run, with its original settings
@app.function(image=image, volumes={"/vol": vol}, gpu="L40S", timeout=60 * 60 * 6)
def sft(base: str = "openai", epochs: int = 3, max_steps: int = 0):
    cmd = ["python", "/root/sft.py", "--base", base, "--epochs", str(epochs),
           "--size", "gpt2", "--data", "alpaca", "--lr", "5e-5",
           "--micro_batch", "16", "--grad_accum", "2", "--max_len", "512"]
    if max_steps:
        cmd += ["--max_steps", str(max_steps)]
    run_with_commits(cmd)

# chat fine-tuning of OpenAI's pretrained GPT-2 (default: large, 774M) on the Alpaca + Dolly + UltraChat mix
@app.function(image=image, volumes={"/vol": vol}, gpu="L40S", timeout=60 * 60 * 8)
def sft_chat(size: str = "gpt2-large", epochs: int = 2, lr: float = 1.5e-5,
             micro_batch: int = 8, grad_accum: int = 4, ultrachat: int = 40000,
             max_steps: int = 0):
    os.environ["HF_HOME"] = "/vol/hf_cache"          # cache the downloaded weights and datasets on the volume
    cmd = ["python", "/root/sft.py", "--base", "openai", "--size", size, "--data", "mix",
           "--epochs", str(epochs), "--lr", str(lr), "--micro_batch", str(micro_batch),
           "--grad_accum", str(grad_accum), "--ultrachat", str(ultrachat), "--max_len", "1024"]
    if max_steps:
        cmd += ["--max_steps", str(max_steps)]
    run_with_commits(cmd)
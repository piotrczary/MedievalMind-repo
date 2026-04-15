"""
Generate Latin text from a trained MedievalMind model.

Usage:
    python generate_medieval.py
    python generate_medieval.py "Respondeo dicendum quod"
    python generate_medieval.py "Utrum Deus sit" --tokens 500 --temperature 1.0
"""

import sys
import os
import argparse
from contextlib import nullcontext

import torch
import sentencepiece as spm
from model import GPTConfig, GPT

# ── Args ─────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser(description="Generate medieval Latin text")
parser.add_argument("prompt", nargs="?", default="Respondeo dicendum quod",
                    help="Latin prompt to continue (default: 'Respondeo dicendum quod')")
parser.add_argument("--tokens", type=int, default=200, help="Number of tokens to generate")
parser.add_argument("--temperature", type=float, default=0.8)
parser.add_argument("--top_k", type=int, default=40)
parser.add_argument("--seed", type=int, default=1337)
parser.add_argument("--device", default="cuda")
parser.add_argument("--checkpoint", default="out-medievalmind/ckpt.pt")
parser.add_argument("--tokenizer", default="../AquinasOperaOmnia/medieval_latin.model")
args = parser.parse_args()

# ── Setup ────────────────────────────────────────────────────────────

torch.manual_seed(args.seed)
if "cuda" in args.device:
    torch.cuda.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

device_type = "cuda" if "cuda" in args.device else "cpu"
ptdtype = torch.float16 if device_type == "cuda" else torch.float32
ctx = nullcontext() if device_type == "cpu" else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

# ── Load tokenizer ──────────────────────────────────────────────────

sp = spm.SentencePieceProcessor(model_file=args.tokenizer)

# ── Load model ──────────────────────────────────────────────────────

print(f"Loading checkpoint: {args.checkpoint}")
checkpoint = torch.load(args.checkpoint, map_location=args.device)
gptconf = GPTConfig(**checkpoint["model_args"])
model = GPT(gptconf)

state_dict = checkpoint["model"]
# strip compiled-model prefix if present
unwanted_prefix = "_orig_mod."
for k in list(state_dict.keys()):
    if k.startswith(unwanted_prefix):
        state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)

model.load_state_dict(state_dict)
model.eval()
model.to(args.device)

# ── Encode prompt ───────────────────────────────────────────────────

prompt_ids = sp.encode(args.prompt, out_type=int)
x = torch.tensor(prompt_ids, dtype=torch.long, device=args.device)[None, ...]

print(f"Prompt: {args.prompt}")
print(f"Prompt tokens: {len(prompt_ids)}")
print(f"Generating {args.tokens} tokens (temperature={args.temperature}, top_k={args.top_k})")
print("-" * 60)

# ── Generate ────────────────────────────────────────────────────────

with torch.no_grad():
    with ctx:
        y = model.generate(x, args.tokens, temperature=args.temperature, top_k=args.top_k)

output_ids = y[0].tolist()
text = sp.decode(output_ids)
print(text)

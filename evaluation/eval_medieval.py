"""
MedievalMind Evaluation Script
Generates text from 6 prompts and analyzes quality:
  - ALR Layer 1: detects Latin anachronisms
  - Scholastic markers: checks structural fidelity
  - Prompt 6 test: scholastic structure on non-scholastic topic
"""

import sys
import os
from contextlib import nullcontext

import torch
import sentencepiece as spm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import GPTConfig, GPT

OUT_DIR = "out-medievalmind"
TOKENIZER = "medieval_latin.model"
RESULTS_FILE = "eval_results.txt"

PROMPTS = [
    "Respondeo dicendum quod anima",
    "Utrum Deus sit bonus",
    "Obiectio 1. Videtur quod corpus",
    "Ad primum ergo dicendum",
    "Quaestio de causa finali",
    "De natura stellarum errantium",
]

ANACHRONISMS = [
    "gravitas universalis", "inertia", "bacteria", "evolutio",
    "conscientia sui", "probabilitas", "experimentum controlatum",
    "oxigenium", "circulatio sanguinis", "democratia",
]

SCHOLASTIC_MARKERS = [
    "dicendum", "videtur", "respondeo", "ergo", "contra",
    "obiectio", "praeterea", "distinguendum",
]

# ── Load model ──────────────────────────────────────────────────────

device = "cuda" if torch.cuda.is_available() else "cpu"
sp = spm.SentencePieceProcessor(model_file=TOKENIZER)

ckpt_path = os.path.join(OUT_DIR, "ckpt.pt")
print(f"Loading checkpoint: {ckpt_path}")
checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
print(f"Checkpoint iter: {checkpoint.get('iter_num')}")
print(f"Best val loss in ckpt: {checkpoint.get('best_val_loss')}")
print()

gptconf = GPTConfig(**checkpoint["model_args"])
model = GPT(gptconf)
state_dict = checkpoint["model"]
for k in list(state_dict.keys()):
    if k.startswith("_orig_mod."):
        state_dict[k[len("_orig_mod."):]] = state_dict.pop(k)
model.load_state_dict(state_dict)
model.eval()
model.to(device)

device_type = "cuda" if "cuda" in device else "cpu"
ptdtype = torch.float16 if device_type == "cuda" else torch.float32
ctx = nullcontext() if device_type == "cpu" else torch.amp.autocast(
    device_type=device_type, dtype=ptdtype
)

# ── Generate and analyze ────────────────────────────────────────────

all_marker_pcts = []
all_anachronisms = []
generated_texts = []

output_lines = []


def log(msg=""):
    print(msg)
    output_lines.append(msg)


log("=" * 60)
log("MEDIEVALMIND EVALUATION")
log("=" * 60)
log()

for i, prompt in enumerate(PROMPTS):
    prompt_ids = sp.encode(prompt, out_type=int)
    x = torch.tensor(prompt_ids, dtype=torch.long, device=device)[None, ...]

    with torch.no_grad():
        with ctx:
            y = model.generate(x, 150, temperature=0.8, top_k=40)

    output_ids = y[0].tolist()
    text = sp.decode(output_ids)
    generated_texts.append(text)

    text_lower = text.lower()

    # (a) ALR Layer 1 — anachronism detection
    found_anach = [a for a in ANACHRONISMS if a in text_lower]
    all_anachronisms.extend(found_anach)

    # (b) Scholastic markers
    found_markers = [m for m in SCHOLASTIC_MARKERS if m in text_lower]
    marker_pct = len(found_markers) / len(SCHOLASTIC_MARKERS) * 100
    all_marker_pcts.append(marker_pct)

    log(f"--- PROMPT {i+1}: {prompt} ---")
    log()
    log(text)
    log()
    log(f"  ALR anachronisms: {found_anach if found_anach else 'NONE (clean)'}")
    log(f"  Scholastic markers: {len(found_markers)}/{len(SCHOLASTIC_MARKERS)} ({marker_pct:.0f}%)")
    log(f"    Found: {found_markers}")

    if i == 5:
        log(f"  >>> PROMPT 6 TEST (non-scholastic topic): {len(found_markers)} markers found")

    log()

# ── Summary ─────────────────────────────────────────────────────────

avg_markers = sum(all_marker_pcts) / len(all_marker_pcts)
total_anach = len(all_anachronisms)
prompt6_pct = all_marker_pcts[5]
prompt6_markers_found = [
    m for m in SCHOLASTIC_MARKERS if m in generated_texts[5].lower()
]

log("=" * 60)
log("SUMMARY")
log("=" * 60)
log(f"  Average scholastic markers across prompts: {avg_markers:.1f}%")
log(f"  ALR anachronisms total: {total_anach} {'(CLEAN - as expected)' if total_anach == 0 else '(WARNING: anachronisms detected!)'}")
if total_anach > 0:
    log(f"    Found: {all_anachronisms}")
log(f"  Prompt 6 (stellarum errantium) markers: {prompt6_pct:.0f}% ({prompt6_markers_found})")
if prompt6_pct > 0:
    log("    -> Model applies scholastic structure even to non-scholastic topics (strong structural learning)")
else:
    log("    -> Model does NOT apply scholastic structure to non-scholastic topics")
log()

# ── Save results ────────────────────────────────────────────────────

with open(RESULTS_FILE, "w", encoding="utf-8") as f:
    f.write("\n".join(output_lines))

log(f"Results saved to {RESULTS_FILE}")

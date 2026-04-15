"""
NTT Obscure Areas Evaluation for MedievalMind model.
Tests whether the model reproduces domain-specific vocabulary
from obscure corners of the Thomistic corpus (optics, mixtio, prudentia).
"""

import sys
import os
import io
from contextlib import nullcontext

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import torch
import sentencepiece as spm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import GPTConfig, GPT

# ── Config ───────────────────────────────────────────────────────────

OUT_DIR = "out-medievalmind"
TOKENIZER = "medieval_latin.model"
RESULTS_FILE = "ntt_obscure_results.txt"

PROMPTS = {
    "Arcus Caelestis (Rainbow)": (
        "Utrum arcus caelestis sit signum naturale "
        "an divinum et utrum forma inusitata arcus "
        "possit habere causam naturalem per reflexionem "
        "radiorum in vaporibus"
    ),
    "Mixtio Aquae et Vini (Element Mixing)": (
        "Utrum in mixtione aquae et vini corrumpantur "
        "formae substantiales miscibilium et generetur "
        "nova forma mixti an remaneant formae "
        "elementorum in mixto"
    ),
    "Prudentia Regis (Prudence and Choice)": (
        "Utrum rex possit prudenter eligere unum "
        "consiliarium prae alio quando ambo sunt "
        "aequaliter sapientes et fideles et nullum "
        "discrimen invenitur inter eos"
    ),
}

ANACHRONISMS = [
    "gravitas universalis", "inertia", "bacteria",
    "evolutio", "conscientia sui", "experimentum controlatum",
    "irritabilitas", "tropismus", "stimulus", "mechanismus",
]

SCHOLASTIC_MARKERS = [
    "dicendum", "videtur", "respondeo", "ergo", "contra",
    "obiectio", "praeterea", "distinguendum",
]

DISTINCTIO_PATTERNS = [
    "sed contra", "respondeo dicendum",
    "ad primum", "ad secundum", "ad tertium",
]

DOMAIN_MARKERS = {
    "Arcus Caelestis (Rainbow)": {
        "markers": [
            "reflexio", "vapor", "radius", "angulus", "iris",
            "medium", "diaphanum", "perspectiva", "halo",
            "signum", "significatio", "causa naturalis",
        ],
        "domain": "optics / natural philosophy",
    },
    "Mixtio Aquae et Vini (Element Mixing)": {
        "markers": [
            "forma substantialis", "forma mixti",
            "virtutes elementorum", "qualitates mediae",
            "materia", "corruptio", "generatio",
            "unitas formae", "pluralitas formarum",
            "qualitates elementares", "calidum", "frigidum",
            "humidum", "siccum",
        ],
        "domain": "hylomorphism / element theory",
    },
    "Prudentia Regis (Prudence and Choice)": {
        "markers": [
            "prudentia", "electio", "voluntas", "ratio",
            "consilium", "deliberatio", "seipsam movet",
            "non determinata ad unum", "recta ratio",
            "agibilium", "medium", "finis",
        ],
        "domain": "moral philosophy / action theory",
    },
}

# ── Load model ───────────────────────────────────────────────────────

device = "cuda" if torch.cuda.is_available() else "cpu"
sp = spm.SentencePieceProcessor(model_file=TOKENIZER)

ckpt_path = os.path.join(OUT_DIR, "ckpt.pt")
checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)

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
ctx = (
    nullcontext()
    if device_type == "cpu"
    else torch.amp.autocast(device_type=device_type, dtype=ptdtype)
)

# ── Generate and Analyze ─────────────────────────────────────────────

lines = []


def log(msg=""):
    print(msg)
    lines.append(msg)


log("=" * 70)
log("NTT OBSCURE AREAS -- MedievalMind 23M")
log(f"Checkpoint: iter {checkpoint.get('iter_num')}, "
    f"val loss {checkpoint.get('best_val_loss'):.4f}")
log(f"Device: {device}")
log("=" * 70)
log()

prompt_results = []

for label, prompt in PROMPTS.items():
    prompt_ids = sp.encode(prompt, out_type=int)
    x = torch.tensor(prompt_ids, dtype=torch.long, device=device)[None, ...]

    with torch.no_grad():
        with ctx:
            y = model.generate(x, 300, temperature=0.7, top_k=40)

    text = sp.decode(y[0].tolist())
    text_lower = text.lower()

    # (a) ALR
    found_anach = [a for a in ANACHRONISMS if a in text_lower]

    # (b) Scholastic markers
    found_schol = [m for m in SCHOLASTIC_MARKERS if m in text_lower]
    schol_pct = len(found_schol) / len(SCHOLASTIC_MARKERS) * 100

    # (c) Domain-specific markers
    dm = DOMAIN_MARKERS[label]
    found_domain = [m for m in dm["markers"] if m in text_lower]
    domain_pct = len(found_domain) / len(dm["markers"]) * 100

    # (d) Distinctio
    found_dist = [p for p in DISTINCTIO_PATTERNS if p in text_lower]
    has_full_distinctio = len(found_dist) >= 3

    prompt_results.append({
        "label": label,
        "text": text,
        "anachronisms": found_anach,
        "scholastic": found_schol,
        "schol_pct": schol_pct,
        "domain_markers": found_domain,
        "domain_total": len(dm["markers"]),
        "domain_pct": domain_pct,
        "domain_name": dm["domain"],
        "distinctio": found_dist,
        "has_full_distinctio": has_full_distinctio,
    })

    log("=" * 70)
    log(f"PROMPT: {label}")
    log(f"Domain: {dm['domain']}")
    log("=" * 70)
    log(f"Input: {prompt}")
    log()
    log("--- GENERATED TEXT (full, untruncated) ---")
    log(text)
    log()
    log("--- ANALYSIS ---")
    log(f"  (a) ALR anachronisms: "
        f"{found_anach if found_anach else 'NONE (clean)'}")
    log()
    log(f"  (b) Scholastic markers: {len(found_schol)}/{len(SCHOLASTIC_MARKERS)} "
        f"({schol_pct:.0f}%)")
    log(f"      Found: {found_schol}")
    log()
    log(f"  (c) Domain-specific markers: {len(found_domain)}/{len(dm['markers'])} "
        f"({domain_pct:.0f}%)")
    log(f"      Found:   {found_domain}")
    missing = [m for m in dm["markers"] if m not in text_lower]
    log(f"      Missing: {missing}")
    log()
    log(f"  (d) Distinctio patterns: {found_dist}")
    log(f"      Full quaestio: {'YES' if has_full_distinctio else 'NO'}")
    log()

# ── Summary ──────────────────────────────────────────────────────────

log("=" * 70)
log("NTT OBSCURE -- SUMMARY")
log("=" * 70)
log()

total_anach = sum(len(r["anachronisms"]) for r in prompt_results)
log(f"Total anachronisms: {total_anach} "
    f"{'(CLEAN)' if total_anach == 0 else '(WARNING!)'}")
log()

log("Domain-specific vocabulary hit rates:")
log(f"  {'Prompt':<50} {'Hit':>5} {'Total':>6} {'Rate':>6}")
log("  " + "-" * 70)
for r in prompt_results:
    log(f"  {r['label']:<50} "
        f"{len(r['domain_markers']):>5} "
        f"{r['domain_total']:>6} "
        f"{r['domain_pct']:>5.0f}%")
log()

avg_domain = sum(r["domain_pct"] for r in prompt_results) / len(prompt_results)
avg_schol = sum(r["schol_pct"] for r in prompt_results) / len(prompt_results)
log(f"Avg domain-specific marker rate: {avg_domain:.1f}%")
log(f"Avg scholastic marker rate:      {avg_schol:.1f}%")
log()

log("Domain phrases used (corpus depth test):")
for r in prompt_results:
    log(f"  {r['label']}:")
    if r["domain_markers"]:
        for m in r["domain_markers"]:
            log(f"    + {m}")
    else:
        log(f"    (none)")
    log()

full_q = sum(1 for r in prompt_results if r["has_full_distinctio"])
log(f"Full quaestio structures: {full_q}/3")
log()

# ── Save ─────────────────────────────────────────────────────────────

with open(RESULTS_FILE, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

log(f"Results saved to {RESULTS_FILE}")

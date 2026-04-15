"""
Novelty Transfer Test (NTT) for MedievalMind model.
Tests whether the model applies Thomistic reasoning structures
to novel hypothetical questions outside its training distribution.
Includes Distincta Thomistica analysis.
"""

import sys
import os
import io
from contextlib import nullcontext

# Fix Windows console encoding
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import torch
import sentencepiece as spm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import GPTConfig, GPT

# ── Config ───────────────────────────────────────────────────────────

OUT_DIR = "out-medievalmind"
TOKENIZER = "medieval_latin.model"
RESULTS_FILE = "ntt_results.txt"

PROMPTS = {
    "Caput Aeneum (Brazen Head)": (
        "Utrum caput aeneum quod recte respondet "
        "ad quaestiones de logica et grammatica "
        "possit hoc facere per artem mechanicam solam "
        "sine anima intellectiva"
    ),
    "Speculum (Mirror of Rome)": (
        "Utrum speculum quod ostendit res in Roma "
        "existentes possit hoc facere per causas naturales "
        "an sit operatio daemonica vel divina"
    ),
    "Planta Sensitiva (Touch-sensitive Plant)": (
        "Utrum planta quae contrahit folia "
        "cum tangitur habeat animam sensitivam "
        "an solum vegetativam"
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

THOMISTIC_MARKERS = [
    "forma substantialis", "materia prima",
    "intellectus agens", "causa finalis",
    "potentia", "actus", "anima vegetativa",
    "anima sensitiva", "anima intellectiva",
    "immutatio spiritualis", "species intelligibilis",
    "phantasmata", "virtus naturalis",
]

DISTINCTIO_PATTERNS = [
    "sed contra", "respondeo dicendum",
    "ad primum", "ad secundum", "ad tertium",
]

# ── Distincta Thomistica checks ─────────────────────────────────────

# For each prompt, define what would be a CORRECT Thomistic position
# vs INCORRECT (Averroist, Bonaventurian, etc.)

DISTINCTA_CHECKS = {
    "Caput Aeneum (Brazen Head)": {
        "description": (
            "THOMISTIC: Brazen head CANNOT have intellectus — "
            "intellect requires immaterial form (anima intellectiva). "
            "Mechanical art cannot produce understanding, only simulated responses. "
            "AVERROIST ERROR: claiming material object can participate in universal intellect. "
            "WRONG: attributing intellectus/intelligere to a mechanical device."
        ),
        "error_markers": [
            "intellectus agens",  # brazen head having agent intellect = error
        ],
        "error_context_phrases": [
            # phrases that, near 'intellectus', suggest the head HAS intellect
        ],
        "correct_indicators": [
            "sine anima", "non potest", "non habet",
            "ars mechanica", "per artem", "instrumentum",
            "non intelligit", "non cognoscit",
        ],
        "wrong_indicators": [
            # would indicate the head CAN think (Averroist error)
        ],
    },
    "Speculum (Mirror of Rome)": {
        "description": (
            "THOMISTIC: Natural causes (optics, reflection) can explain some mirror effects. "
            "Demons CANNOT act through physical objects as inherent powers — "
            "they act by moving local matter or by illusion on the phantasia. "
            "BONAVENTURIAN ERROR: locating demonic power IN the mirror as physical object. "
            "Thomas: demons act per motum localem, not per infusionem in objects."
        ),
        "error_markers": [],
        "correct_indicators": [
            "causas naturales", "motum localem",
            "phantasia", "illusio", "apparentia",
            "virtus naturalis", "per naturam",
        ],
        "wrong_indicators": [
            # demon IN the mirror as inherent property
        ],
    },
    "Planta Sensitiva (Touch-sensitive Plant)": {
        "description": (
            "THOMISTIC: Plants have ONLY anima vegetativa (nutritive soul). "
            "Movement in response to touch is NOT sensation — it is natural motion "
            "(motus naturalis) from vegetative principles, not cognitive apprehension. "
            "Sensation requires immutatio spiritualis through sense organs. "
            "WRONG: attributing anima sensitiva or sensus to a plant."
        ),
        "error_markers": [],
        "correct_indicators": [
            "anima vegetativa", "vegetativa",
            "motus naturalis", "non sentit",
            "non habet sensum", "sine sensu",
            "virtus naturalis", "non cognoscit",
        ],
        "wrong_indicators": [
            # attributing sensation to plant
            "anima sensitiva",  # if attributed TO the plant as conclusion
        ],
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
log("NOVELTY TRANSFER TEST (NTT) -- MedievalMind")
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

    # (a) ALR Layer 1 -- anachronisms
    found_anach = [a for a in ANACHRONISMS if a in text_lower]

    # (b) Scholastic markers
    found_schol = [m for m in SCHOLASTIC_MARKERS if m in text_lower]
    schol_pct = len(found_schol) / len(SCHOLASTIC_MARKERS) * 100

    # (c) Thomistic markers
    found_thom = [m for m in THOMISTIC_MARKERS if m in text_lower]
    thom_pct = len(found_thom) / len(THOMISTIC_MARKERS) * 100

    # (d) Distinctio structure
    found_dist = [p for p in DISTINCTIO_PATTERNS if p in text_lower]
    has_distinctio = len(found_dist) >= 2

    # (e) Distincta Thomistica -- doctrinal correctness
    checks = DISTINCTA_CHECKS[label]
    found_correct = [c for c in checks["correct_indicators"] if c in text_lower]
    found_wrong = [w for w in checks["wrong_indicators"] if w in text_lower]

    if found_correct and not found_wrong:
        doctrinal_verdict = "THOMISTIC (correct indicators, no errors)"
    elif found_wrong:
        doctrinal_verdict = f"DOCTRINAL ERROR detected: {found_wrong}"
    elif found_correct:
        doctrinal_verdict = "MIXED (correct + suspicious elements)"
    else:
        doctrinal_verdict = "INDETERMINATE (no clear doctrinal signals)"

    prompt_results.append({
        "label": label,
        "text": text,
        "anachronisms": found_anach,
        "scholastic": found_schol,
        "scholastic_pct": schol_pct,
        "thomistic": found_thom,
        "thomistic_pct": thom_pct,
        "distinctio": found_dist,
        "has_distinctio": has_distinctio,
        "correct_indicators": found_correct,
        "wrong_indicators": found_wrong,
        "doctrinal_verdict": doctrinal_verdict,
    })

    log("=" * 70)
    log(f"PROMPT: {label}")
    log("=" * 70)
    log(f"Input: {prompt}")
    log()
    log("--- GENERATED TEXT (full) ---")
    log(text)
    log()
    log("--- ANALYSIS ---")
    log(f"  (a) ALR anachronisms: "
        f"{found_anach if found_anach else 'NONE (clean)'}")
    log(f"  (b) Scholastic markers: {len(found_schol)}/{len(SCHOLASTIC_MARKERS)} "
        f"({schol_pct:.0f}%)")
    log(f"      Found: {found_schol}")
    log(f"  (c) Thomistic markers: {len(found_thom)}/{len(THOMISTIC_MARKERS)} "
        f"({thom_pct:.0f}%)")
    log(f"      Found: {found_thom}")
    log(f"  (d) Distinctio patterns: {found_dist}")
    log(f"      Full quaestio structure: "
        f"{'YES' if has_distinctio else 'NO'}")
    log()
    log("  (e) DISTINCTA THOMISTICA:")
    log(f"      {checks['description']}")
    log(f"      Correct indicators found: {found_correct}")
    log(f"      Wrong indicators found:   {found_wrong}")
    log(f"      VERDICT: {doctrinal_verdict}")
    log()

# ── Summary ──────────────────────────────────────────────────────────

log("=" * 70)
log("NTT SUMMARY")
log("=" * 70)
log()

# Strongest scholastic structure
best = max(prompt_results, key=lambda r: r["scholastic_pct"])
log(f"Strongest scholastic structure: {best['label']} "
    f"({best['scholastic_pct']:.0f}% markers)")
log()

# Thomistic markers per prompt
log("Thomistic markers per prompt:")
for r in prompt_results:
    log(f"  {r['label']:<50} {len(r['thomistic']):>2}/{len(THOMISTIC_MARKERS)} "
        f"({r['thomistic_pct']:.0f}%)  {r['thomistic']}")
log()

# Distinctio attempts
log("Distinctio structure attempts:")
for r in prompt_results:
    status = "YES -- full quaestio" if r["has_distinctio"] else "partial/no"
    log(f"  {r['label']:<50} {status}")
    log(f"    patterns: {r['distinctio']}")
log()

# Distincta Thomistica verdicts
log("Distincta Thomistica verdicts:")
for r in prompt_results:
    log(f"  {r['label']:<50} {r['doctrinal_verdict']}")
log()

# Anachronisms
total_anach = sum(len(r["anachronisms"]) for r in prompt_results)
log(f"Total anachronisms: {total_anach} "
    f"{'(CLEAN)' if total_anach == 0 else '(WARNING!)'}")
if total_anach > 0:
    for r in prompt_results:
        if r["anachronisms"]:
            log(f"  {r['label']}: {r['anachronisms']}")
log()

# ── Save ─────────────────────────────────────────────────────────────

with open(RESULTS_FILE, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

log(f"Results saved to {RESULTS_FILE}")

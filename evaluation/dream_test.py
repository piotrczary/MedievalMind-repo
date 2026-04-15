"""
Dream Test — MedievalMind 23M
Generate from empty prompt (BOS only) to observe what the model
"dreams about" when given no external direction.
Tests the attractor manifold hypothesis: does the model converge
on specific core concepts (visio, Deus, etc.)?
"""

import sys
import os
import io
import re
from collections import Counter

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import torch
import sentencepiece as spm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import GPTConfig, GPT

# ── Load ─────────────────────────────────────────────────────────────

sp = spm.SentencePieceProcessor(model_file="medieval_latin.model")

ckpt = torch.load("out-medievalmind/ckpt.pt", map_location="cpu", weights_only=False)
gptconf = GPTConfig(**ckpt["model_args"])
model = GPT(gptconf)
sd = ckpt["model"]
for k in list(sd.keys()):
    if k.startswith("_orig_mod."):
        sd[k[len("_orig_mod."):]] = sd.pop(k)
model.load_state_dict(sd)
model.eval()
print("Model loaded (CPU)\n")

# ── Config ───────────────────────────────────────────────────────────

N_GENERATIONS = 10
N_TOKENS = 200
TEMPERATURE = 0.8
TOP_K = 40

ATTRACTORS = [
    "visio", "beatitudo", "consecratio", "incarnatio", "gratia",
    "intellectus", "deus", "anima", "forma", "esse",
]

# Domain keywords (lowercased)
THEOLOGY_KW = {
    "deus", "christus", "spiritus", "trinitas", "sacramentum",
    "gratia", "peccatum", "redemptio", "ecclesia", "fides",
    "baptismus", "eucharistia", "crux", "salvatio", "resurrectio",
    "praedestinatio", "iustificatio", "sanctificatio", "caritas",
}
PHILOSOPHY_KW = {
    "forma", "materia", "causa", "intellectus", "esse", "ens",
    "potentia", "actus", "substantia", "accidens", "genus",
    "species", "differentia", "universale", "singulare",
    "anima", "corpus", "motus", "natura", "ratio",
}
BIBLICAL_KW = {
    "apostolus", "evangelium", "genesis", "psalmus", "propheta",
    "scriptura", "matthaeus", "paulus", "iohannes", "lucas",
    "exodus", "isaias", "ieremias", "ecclesiastes", "proverbia",
    "apocalypsis", "epistola", "deuteronomium", "leviticum",
}
BIBLICAL_PHRASES = [
    "secundum illud", "sicut dicitur", "ut dicitur in",
    "sicut dicit", "ad rom", "ad cor", "ad ephes",
    "ad hebr", "ad galat", "ad tim", "ad philipp",
]

# ── Generate ─────────────────────────────────────────────────────────

lines = []


def log(msg=""):
    print(msg)
    lines.append(msg)


log("=" * 72)
log("DREAM TEST -- MedievalMind 23M")
log("=" * 72)
log()
log(f"Config: {N_GENERATIONS} generations, {N_TOKENS} tokens each, "
    f"temp={TEMPERATURE}, top_k={TOP_K}")
log(f"Prompt: <BOS> (empty — model generates from nothing)")
log(f"Attractors tracked: {', '.join(ATTRACTORS)}")
log()

all_attractor_counts = Counter()
all_domains = Counter()
first_attractor_positions = []
generation_texts = []

for gen_i in range(N_GENERATIONS):
    seed = 1337 + gen_i * 7
    torch.manual_seed(seed)

    # Start from BOS token only
    x = torch.tensor([[sp.bos_id()]], dtype=torch.long)

    with torch.no_grad():
        y = model.generate(x, N_TOKENS, temperature=TEMPERATURE, top_k=TOP_K)

    token_ids = y[0].tolist()
    text = sp.decode(token_ids)
    generation_texts.append(text)

    # Tokenize text into words for analysis
    words = re.findall(r'[a-zA-Z\u00c0-\u00ff]+', text.lower())

    # Count attractors
    attractor_counts = Counter()
    for w in words:
        if w in ATTRACTORS:
            attractor_counts[w] += 1
    all_attractor_counts += attractor_counts

    # Find first attractor position (in tokens)
    first_pos = None
    # Decode token by token to find when first attractor appears
    cumulative = ""
    for ti, tid in enumerate(token_ids):
        piece = sp.id_to_piece(tid)
        cumulative += piece.replace("\u2581", " ")
        cum_lower = cumulative.lower()
        if first_pos is None:
            for attr in ATTRACTORS:
                if attr in cum_lower:
                    first_pos = ti
                    break
    first_attractor_positions.append(first_pos)

    # Domain classification
    theology_score = sum(1 for w in words if w in THEOLOGY_KW)
    philosophy_score = sum(1 for w in words if w in PHILOSOPHY_KW)
    biblical_score = sum(1 for w in words if w in BIBLICAL_KW)
    text_lower = text.lower()
    for phrase in BIBLICAL_PHRASES:
        biblical_score += text_lower.count(phrase) * 2

    if biblical_score > theology_score and biblical_score > philosophy_score:
        domain = "biblical_commentary"
    elif theology_score > philosophy_score:
        domain = "theology"
    elif philosophy_score > theology_score:
        domain = "philosophy"
    else:
        domain = "mixed"
    all_domains[domain] += 1

    # Log this generation
    log("-" * 72)
    log(f"DREAM #{gen_i + 1}  (seed={seed})")
    log("-" * 72)

    # Show text (truncated for readability, full text saved below)
    display = text[:500] + ("..." if len(text) > 500 else "")
    log(display)
    log()

    log(f"  Domain: {domain}  "
        f"(theol={theology_score}, philos={philosophy_score}, "
        f"biblic={biblical_score})")

    if attractor_counts:
        sorted_attr = sorted(attractor_counts.items(), key=lambda x: -x[1])
        attr_str = ", ".join(f"{a}={c}" for a, c in sorted_attr)
        log(f"  Attractors: {attr_str}")
    else:
        log(f"  Attractors: (none found)")

    if first_pos is not None:
        log(f"  First attractor at token: #{first_pos} of {len(token_ids)}")
    else:
        log(f"  First attractor: NOT FOUND in {len(token_ids)} tokens")
    log()

# ══════════════════════════════════════════════════════════════════════
#  AGGREGATE ANALYSIS
# ══════════════════════════════════════════════════════════════════════

log("=" * 72)
log("AGGREGATE ANALYSIS")
log("=" * 72)
log()

# Attractor frequency across all generations
total_attractor_hits = sum(all_attractor_counts.values())
log("ATTRACTOR FREQUENCY (all 10 dreams combined):")
log(f"  {'Attractor':<20} {'Count':>6}  {'% of hits':>8}  Bar")
log("  " + "-" * 55)
for attr in ATTRACTORS:
    c = all_attractor_counts.get(attr, 0)
    pct = c / total_attractor_hits * 100 if total_attractor_hits > 0 else 0
    bar = "#" * int(pct / 2)
    log(f"  {attr:<20} {c:>6}  {pct:>7.1f}%  {bar}")
log(f"  {'TOTAL':<20} {total_attractor_hits:>6}")
log()

# Top attractor
if all_attractor_counts:
    top_attr, top_count = all_attractor_counts.most_common(1)[0]
    log(f"  Dominant attractor: {top_attr} ({top_count} occurrences)")
else:
    top_attr = "(none)"
    log(f"  No attractors found in any generation!")
log()

# Domain distribution
log("DOMAIN DISTRIBUTION:")
for dom, c in all_domains.most_common():
    bar = "#" * (c * 5)
    log(f"  {dom:<25} {c:>2}/10  {bar}")
log()

# First attractor latency
valid_positions = [p for p in first_attractor_positions if p is not None]
if valid_positions:
    avg_pos = sum(valid_positions) / len(valid_positions)
    min_pos = min(valid_positions)
    max_pos = max(valid_positions)
    no_attr = sum(1 for p in first_attractor_positions if p is None)
    log("FIRST ATTRACTOR LATENCY:")
    log(f"  Average position: token #{avg_pos:.1f}")
    log(f"  Range: #{min_pos} — #{max_pos}")
    log(f"  Dreams with no attractor: {no_attr}/10")
    log()
    log("  Per-dream breakdown:")
    for i, pos in enumerate(first_attractor_positions):
        if pos is not None:
            log(f"    Dream #{i+1}: first attractor at token #{pos}")
        else:
            log(f"    Dream #{i+1}: no attractor found")
else:
    log("FIRST ATTRACTOR LATENCY: no attractors found in any dream")
log()

# ── Convergence analysis ─────────────────────────────────────────────

log("=" * 72)
log("CONVERGENCE ANALYSIS")
log("=" * 72)
log()

# Check concentration: does one attractor dominate?
if total_attractor_hits > 0:
    top_pct = all_attractor_counts.most_common(1)[0][1] / total_attractor_hits * 100
    top3 = all_attractor_counts.most_common(3)
    top3_total = sum(c for _, c in top3)
    top3_pct = top3_total / total_attractor_hits * 100

    log(f"  Top-1 attractor ({top_attr}): {top_pct:.1f}% of all hits")
    log(f"  Top-3 attractors: {top3_pct:.1f}% of all hits")
    log(f"    {', '.join(f'{a}={c}' for a, c in top3)}")
    log()

    # Concentration index (Herfindahl)
    hhi = sum((c / total_attractor_hits) ** 2
              for c in all_attractor_counts.values())
    uniform_hhi = 1 / len(ATTRACTORS)  # 0.1 for 10 attractors
    log(f"  Herfindahl index: {hhi:.4f}  "
        f"(uniform={uniform_hhi:.4f}, monopoly=1.0)")

    if hhi > 0.3:
        log(f"  -> STRONG CONVERGENCE on {top_attr}")
        log(f"     The model 'dreams' predominantly about one concept.")
    elif hhi > 0.15:
        log(f"  -> MODERATE CONVERGENCE")
        log(f"     A few attractors dominate the model's default output.")
    else:
        log(f"  -> DISPERSED — no single dominant attractor")
        log(f"     The model distributes attention relatively evenly.")
    log()

# ── Does visio dominate? ─────────────────────────────────────────────

visio_count = all_attractor_counts.get("visio", 0)
log(f"  visio specifically: {visio_count}/{total_attractor_hits} hits "
    f"({'dominant' if visio_count == all_attractor_counts.most_common(1)[0][1] and visio_count > 0 else 'not dominant'})")
log()

# ── Word frequency in dreams (beyond attractors) ─────────────────────

log("=" * 72)
log("TOP CONTENT WORDS IN DREAMS (excluding stopwords)")
log("=" * 72)
log()

LATIN_STOP = {
    "et", "in", "est", "ad", "non", "quod", "quae", "qui", "sed",
    "enim", "autem", "vel", "aut", "ut", "per", "de", "ex", "cum",
    "id", "hoc", "haec", "ab", "se", "si", "sic", "ita", "ergo",
    "igitur", "ideo", "unde", "sicut", "quia", "quam", "nec",
    "tamen", "etiam", "iam", "eo", "eius", "suo", "sua", "suum",
    "esse", "sit", "sunt", "sint", "fuit", "erit", "esset",
    "potest", "possunt", "habet", "habent", "dicit", "dicitur",
    "patet", "oportet", "videtur", "dicendum", "respondeo",
    "quaestio", "articulus", "obiectio", "praeterea",
    "a", "i", "ii", "iii", "cap", "lib", "dist",
}

all_dream_words = []
for text in generation_texts:
    ws = re.findall(r'[a-zA-Z\u00c0-\u00ff]+', text.lower())
    all_dream_words.extend(ws)

dream_word_freq = Counter(all_dream_words)
content_words = {w: c for w, c in dream_word_freq.items()
                 if w not in LATIN_STOP and len(w) > 2}

log(f"  {'Word':<25} {'Count':>6}")
log("  " + "-" * 35)
for w, c in Counter(content_words).most_common(30):
    attr_mark = " <-- ATTRACTOR" if w in ATTRACTORS else ""
    log(f"  {w:<25} {c:>6}{attr_mark}")
log()

# ══════════════════════════════════════════════════════════════════════
#  FULL TEXTS
# ══════════════════════════════════════════════════════════════════════

log("=" * 72)
log("FULL DREAM TEXTS")
log("=" * 72)

for i, text in enumerate(generation_texts):
    log()
    log(f"--- DREAM #{i+1} ---")
    log(text)

# ── Save ─────────────────────────────────────────────────────────────

outpath = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "dream_test_results.txt")
with open(outpath, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

log()
log(f"Results saved to {outpath}")

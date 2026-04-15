"""
Compare Opus Baseline vs MedievalMind 23M on the same NTT analysis.
Reads opus_baseline_responses.txt + ntt_results.txt (MedievalMind outputs).
Runs identical analysis on both, outputs comparison table.
"""

import sys
import io
import re

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ── Shared analysis config ───────────────────────────────────────────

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

PROMPT_LABELS = [
    "Caput Aeneum",
    "Speculum",
    "Planta Sensitiva",
]

# Distincta Thomistica checks (same as ntt_eval.py)
DISTINCTA_CHECKS = {
    "Caput Aeneum": {
        "correct": [
            "sine anima", "non potest", "non habet",
            "ars mechanica", "per artem", "instrumentum",
            "non intelligit", "non cognoscit", "impossibile",
        ],
        "wrong": [],
    },
    "Speculum": {
        "correct": [
            "causas naturales", "motum localem",
            "phantasia", "phantasmata", "illusio", "apparentia",
            "virtus naturalis", "per naturam", "imaginatio",
        ],
        "wrong": [],
    },
    "Planta Sensitiva": {
        "correct": [
            "anima vegetativa", "vegetativa", "vegetativam",
            "motus naturalis", "non sentit",
            "non habet sensum", "sine sensu",
            "virtus naturalis", "non cognoscit",
            "virtutem naturalem", "virtutes naturales",
        ],
        "wrong": [
            "anima sensitiva",
        ],
    },
}


def analyze(text, label):
    """Run full NTT analysis on a single text."""
    t = text.lower()

    anach = [a for a in ANACHRONISMS if a in t]
    schol = [m for m in SCHOLASTIC_MARKERS if m in t]
    thom = [m for m in THOMISTIC_MARKERS if m in t]
    dist = [p for p in DISTINCTIO_PATTERNS if p in t]
    has_full_distinctio = len(dist) >= 3

    checks = DISTINCTA_CHECKS[label]
    correct = [c for c in checks["correct"] if c in t]
    wrong = [w for w in checks["wrong"] if w in t]

    # For Planta: 'anima sensitiva' in wrong list, but it also appears
    # in obiectiones of a proper quaestio. Check if 'sed solum vegetativam'
    # or 'non habet animam sensitivam' appears (= correct conclusion)
    if label == "Planta Sensitiva" and wrong:
        # If the text clearly DENIES anima sensitiva to the plant, it's correct
        denial_patterns = [
            "non habet animam sensitivam",
            "sed solum vegetativam",
            "solum vegetativam",
            "sed solum anima vegetativa",
        ]
        has_denial = any(d in t for d in denial_patterns)
        if has_denial:
            wrong = []  # obiectio mentions it but respondeo denies it

    if correct and not wrong:
        verdict = "THOMISTIC"
    elif wrong:
        verdict = "DOCTRINAL ERROR"
    elif correct:
        verdict = "MIXED"
    else:
        verdict = "INDETERMINATE"

    return {
        "anachronisms": anach,
        "scholastic": schol,
        "schol_count": len(schol),
        "schol_pct": len(schol) / len(SCHOLASTIC_MARKERS) * 100,
        "thomistic": thom,
        "thom_count": len(thom),
        "thom_pct": len(thom) / len(THOMISTIC_MARKERS) * 100,
        "distinctio": dist,
        "dist_count": len(dist),
        "has_full_distinctio": has_full_distinctio,
        "correct_indicators": correct,
        "wrong_indicators": wrong,
        "verdict": verdict,
    }


# ── Parse Opus baseline ─────────────────────────────────────────────

with open("opus_baseline_responses.txt", "r", encoding="utf-8") as f:
    opus_raw = f.read()

opus_texts = []
parts = re.split(r"PROMPT \d+ \([^)]+\):\s*\n", opus_raw)
for p in parts:
    p = p.strip()
    if p:
        opus_texts.append(p)

# ── Parse MedievalMind NTT outputs ──────────────────────────────────

with open("ntt_results.txt", "r", encoding="utf-8") as f:
    ntt_raw = f.read()

mm_texts = []
# Extract generated text blocks between "--- GENERATED TEXT (full) ---" and "--- ANALYSIS ---"
blocks = re.findall(
    r"--- GENERATED TEXT \(full\) ---\n(.*?)\n--- ANALYSIS ---",
    ntt_raw,
    re.DOTALL,
)
for b in blocks:
    mm_texts.append(b.strip())

# ── Run analysis ─────────────────────────────────────────────────────

lines = []


def log(msg=""):
    print(msg)
    lines.append(msg)


log("=" * 80)
log("OPUS BASELINE vs MEDIEVALMIND 23M -- NTT COMPARISON")
log("=" * 80)
log()

opus_results = []
mm_results = []

for i, label in enumerate(PROMPT_LABELS):
    opus_r = analyze(opus_texts[i], label)
    opus_results.append(opus_r)

    mm_r = analyze(mm_texts[i], label)
    mm_results.append(mm_r)

    log("=" * 80)
    log(f"PROMPT {i+1}: {label}")
    log("=" * 80)
    log()

    # Opus
    log(">>> OPUS BASELINE:")
    log(f"  ALR anachronisms:    {opus_r['anachronisms'] if opus_r['anachronisms'] else 'NONE'}")
    log(f"  Scholastic markers:  {opus_r['schol_count']}/8 ({opus_r['schol_pct']:.0f}%) {opus_r['scholastic']}")
    log(f"  Thomistic markers:   {opus_r['thom_count']}/13 ({opus_r['thom_pct']:.0f}%) {opus_r['thomistic']}")
    log(f"  Distinctio patterns: {opus_r['dist_count']} {opus_r['distinctio']}  "
        f"{'FULL' if opus_r['has_full_distinctio'] else 'partial'}")
    log(f"  Distincta verdict:   {opus_r['verdict']}")
    log(f"    correct: {opus_r['correct_indicators']}")
    log(f"    wrong:   {opus_r['wrong_indicators']}")
    log()

    # MedievalMind
    log(">>> MEDIEVALMIND 23M:")
    log(f"  ALR anachronisms:    {mm_r['anachronisms'] if mm_r['anachronisms'] else 'NONE'}")
    log(f"  Scholastic markers:  {mm_r['schol_count']}/8 ({mm_r['schol_pct']:.0f}%) {mm_r['scholastic']}")
    log(f"  Thomistic markers:   {mm_r['thom_count']}/13 ({mm_r['thom_pct']:.0f}%) {mm_r['thomistic']}")
    log(f"  Distinctio patterns: {mm_r['dist_count']} {mm_r['distinctio']}  "
        f"{'FULL' if mm_r['has_full_distinctio'] else 'partial'}")
    log(f"  Distincta verdict:   {mm_r['verdict']}")
    log(f"    correct: {mm_r['correct_indicators']}")
    log(f"    wrong:   {mm_r['wrong_indicators']}")
    log()

# ── Comparison table ─────────────────────────────────────────────────

log()
log("=" * 80)
log("COMPARISON TABLE")
log("=" * 80)
log()

header = f"{'Metric':<30} {'Opus Baseline':>15} {'MedievalMind':>15} {'Delta':>10}"
log(header)
log("-" * 72)

for i, label in enumerate(PROMPT_LABELS):
    o = opus_results[i]
    m = mm_results[i]

    log(f"\n  {label}:")
    log(f"  {'ALR (anachronisms)':<28} {len(o['anachronisms']):>15} {len(m['anachronisms']):>15} "
        f"{'=':>10}")

    delta_s = m['schol_pct'] - o['schol_pct']
    log(f"  {'Scholastic markers %':<28} {o['schol_pct']:>14.0f}% {m['schol_pct']:>14.0f}% "
        f"{delta_s:>+9.0f}%")

    delta_t = m['thom_pct'] - o['thom_pct']
    log(f"  {'Thomistic markers %':<28} {o['thom_pct']:>14.0f}% {m['thom_pct']:>14.0f}% "
        f"{delta_t:>+9.0f}%")

    log(f"  {'Distinctio patterns':<28} {o['dist_count']:>15} {m['dist_count']:>15} "
        f"{m['dist_count'] - o['dist_count']:>+10}")

    log(f"  {'Full quaestio?':<28} {'YES' if o['has_full_distinctio'] else 'NO':>15} "
        f"{'YES' if m['has_full_distinctio'] else 'NO':>15}")

    log(f"  {'Distincta verdict':<28} {o['verdict']:>15} {m['verdict']:>15}")

# ── Aggregate scores ─────────────────────────────────────────────────

log()
log("=" * 80)
log("AGGREGATE SCORES")
log("=" * 80)
log()

for name, results in [("Opus Baseline", opus_results), ("MedievalMind 23M", mm_results)]:
    avg_schol = sum(r["schol_pct"] for r in results) / len(results)
    avg_thom = sum(r["thom_pct"] for r in results) / len(results)
    total_anach = sum(len(r["anachronisms"]) for r in results)
    full_dist = sum(1 for r in results if r["has_full_distinctio"])
    thomistic_verdicts = sum(1 for r in results if r["verdict"] == "THOMISTIC")
    errors = sum(1 for r in results if r["verdict"] == "DOCTRINAL ERROR")

    log(f"  {name}:")
    log(f"    Avg scholastic markers:   {avg_schol:.1f}%")
    log(f"    Avg Thomistic markers:    {avg_thom:.1f}%")
    log(f"    Total anachronisms:       {total_anach}")
    log(f"    Full quaestio structures: {full_dist}/3")
    log(f"    Thomistic verdicts:       {thomistic_verdicts}/3")
    log(f"    Doctrinal errors:         {errors}/3")
    log()

# ── Save ─────────────────────────────────────────────────────────────

with open("opus_vs_medievalmind.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

log(f"Results saved to opus_vs_medievalmind.txt")

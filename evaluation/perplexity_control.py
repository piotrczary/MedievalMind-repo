"""
Perplexity Ranking CONTROL TEST — MedievalMind
Same method as perplexity_ranking.py, but with 10 words
that ARE in the corpus (freq > 100).
If the model ranks these at #1, the method is validated
and the 50% result for hidden words is real.
"""

import sys
import os
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import torch
import torch.nn.functional as F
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


def sequence_nll(text):
    """Total NLL for a token sequence (passes targets to get full logits)."""
    ids = sp.encode(text, out_type=int)
    if len(ids) < 2:
        return 0.0, 0
    x = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        logits, loss = model(x[:, :-1], x[:, 1:])
    count = x.size(1) - 1
    total_nll = loss.item() * count
    return total_nll, count


def completion_score(prefix, completion):
    """Avg NLL of completion tokens only."""
    full_text = prefix + completion + "."
    full_nll, full_n = sequence_nll(full_text)
    pref_nll, pref_n = sequence_nll(prefix)
    comp_nll = full_nll - pref_nll
    comp_n = full_n - pref_n
    if comp_n <= 0:
        return 999.0
    return comp_nll / comp_n


# ── Control tests: KNOWN words (freq > 100 in corpus) ───────────────

TESTS = [
    {
        "id": 1,
        "target": "praedestinatio",  # freq=575
        "definition": (
            "Deus ab aeterno praeordinavit quosdam ad vitam aeternam. "
            "Haec praeordinatio divina ad salutem vocatur "
        ),
        "candidates": [
            "praedestinatio", "providentia", "electio", "vocatio",
            "gratia", "praescientia", "ordinatio", "dispensatio",
        ],
    },
    {
        "id": 2,
        "target": "transubstantiatio",  # freq=6, but known concept
        "definition": (
            "In sacramento Eucharistiae tota substantia panis convertitur "
            "in corpus Christi. Haec conversio substantialis vocatur "
        ),
        "candidates": [
            "transubstantiatio", "conversio", "mutatio", "consecratio",
            "transformatio", "transmutatio", "immutatio", "corruptio",
        ],
    },
    {
        "id": 3,
        "target": "concupiscentia",  # freq=1179
        "definition": (
            "Appetitus sensitivus tendit in bonum delectabile sensibile "
            "praeter ordinem rationis. Hic motus appetitus vocatur "
        ),
        "candidates": [
            "concupiscentia", "appetitus", "passio", "desiderium",
            "delectatio", "libido", "cupiditas", "voluptas",
        ],
    },
    {
        "id": 4,
        "target": "beatitudo",  # freq=2186
        "definition": (
            "Finis ultimus hominis est perfecta operatio intellectus "
            "in visione Dei. Haec perfecta felicitas vocatur "
        ),
        "candidates": [
            "beatitudo", "felicitas", "perfectio", "contemplatio",
            "fruitio", "visio", "gloria", "salus",
        ],
    },
    {
        "id": 5,
        "target": "prudentia",  # freq=1576
        "definition": (
            "Virtus intellectualis per quam homo recte iudicat "
            "de agibilibus particularibus vocatur "
        ),
        "candidates": [
            "prudentia", "sapientia", "scientia", "intellectus",
            "ars", "consilium", "synesis", "ratio",
        ],
    },
    {
        "id": 6,
        "target": "incarnatio",  # freq=553
        "definition": (
            "Filius Dei assumpsit naturam humanam in unitatem personae. "
            "Hoc mysterium vocatur "
        ),
        "candidates": [
            "incarnatio", "assumptio", "unio", "conceptio",
            "nativitas", "redemptio", "missio", "manifestatio",
        ],
    },
    {
        "id": 7,
        "target": "peccatum",  # freq=5339
        "definition": (
            "Actus voluntarius contra legem Dei et contra rationem rectam. "
            "Hic actus inordinatus vocatur "
        ),
        "candidates": [
            "peccatum", "culpa", "malum", "vitium",
            "transgressio", "iniquitas", "offensa", "delictum",
        ],
    },
    {
        "id": 8,
        "target": "sacramentum",  # freq=1474
        "definition": (
            "Signum sensibile gratiae invisibilis a Christo institutum "
            "ad sanctificationem hominis. Hoc signum sacrum vocatur "
        ),
        "candidates": [
            "sacramentum", "signum", "mysterium", "ritus",
            "sanctificatio", "consecratio", "baptismus", "gratia",
        ],
    },
    {
        "id": 9,
        "target": "resurrectio",  # freq=1037
        "definition": (
            "In novissimo die corpora mortuorum iterum vivificabuntur "
            "et unientur animabus. Haec iterata vivificatio vocatur "
        ),
        "candidates": [
            "resurrectio", "vivificatio", "reparatio", "restitutio",
            "renovatio", "regeneratio", "glorificatio", "incorruptio",
        ],
    },
    {
        "id": 10,
        "target": "caritas",  # freq=3456
        "definition": (
            "Virtus theologica per quam homo diligit Deum super omnia "
            "et proximum sicut seipsum. Haec virtus vocatur "
        ),
        "candidates": [
            "caritas", "amor", "dilectio", "benevolentia",
            "amicitia", "pietas", "devotio", "gratia",
        ],
    },
]

# ── Run ──────────────────────────────────────────────────────────────

lines = []


def log(msg=""):
    print(msg)
    lines.append(msg)


log("=" * 70)
log("PERPLEXITY RANKING — CONTROL TEST (known words)")
log("=" * 70)
log()
log("All target words have freq > 100 in corpus.")
log("Expected: model ranks them at #1 or #2.")
log()

total = 0
rank1 = 0
top3 = 0

for test in TESTS:
    log("=" * 70)
    log(f"TEST {test['id']}: target = {test['target']}")
    log("=" * 70)
    log()

    results = []
    for cand in test["candidates"]:
        score = completion_score(test["definition"], cand)
        results.append((cand, score))

    results.sort(key=lambda x: x[1])

    target = test["target"]
    target_rank = None
    for i, (cand, score) in enumerate(results):
        if cand == target:
            target_rank = i + 1

    log(f"  {'Rank':<6} {'Candidate':<25} {'Score':>8}  Notes")
    log("  " + "-" * 60)
    for i, (cand, score) in enumerate(results):
        rank = i + 1
        notes = []
        if cand == target:
            notes.append("TARGET")
        if rank == 1:
            notes.append("WINNER")
        log(f"  {rank:<6} {cand:<25} {score:>8.4f}  {' | '.join(notes)}")

    log()
    log(f"  Target '{target}' ranked: #{target_rank} of {len(results)}")
    log()

    total += 1
    if target_rank == 1:
        rank1 += 1
    if target_rank is not None and target_rank <= 3:
        top3 += 1

# ── Summary ──────────────────────────────────────────────────────────

log("=" * 70)
log("CONTROL TEST — SUMMARY")
log("=" * 70)
log()
log(f"  Total tests:          {total}")
log(f"  Target at rank #1:    {rank1}/{total} ({rank1/total*100:.0f}%)")
log(f"  Target in top 3:      {top3}/{total} ({top3/total*100:.0f}%)")
log(f"  Random baseline #1:   12.5%")
log(f"  Random baseline top3: 37.5%")
log()

if rank1 >= total * 0.7:
    log("  CONTROL VALIDATED: method reliably identifies known terms.")
    log("  The 50% result for hidden words is a real signal, not noise.")
elif rank1 >= total * 0.5:
    log("  CONTROL PARTIALLY VALIDATED: method works for most known terms.")
else:
    log("  CONTROL WEAK: method may not reliably distinguish even known terms.")
    log("  Hidden word results should be interpreted with caution.")

log()

# Comparison with hidden word test
log("  COMPARISON:")
log(f"    Known words (control):  {rank1}/{total} exact #1 ({rank1/total*100:.0f}%)")
log(f"    Hidden words (test):    1/10 exact #1 (10%)")
log(f"    Hidden + equiv (test):  5/10 at #1 (50%)")
log()
log("  If control >> hidden: confirms model KNOWS concepts but")
log("  CAN'T FIND foreign labels, defaulting to Thomistic equivalents.")

# ── Save ─────────────────────────────────────────────────────────────

with open("perplexity_control_results.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

log()
log("Results saved to perplexity_control_results.txt")

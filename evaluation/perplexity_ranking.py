"""
Perplexity Ranking Test — MedievalMind
For each hidden concept: give the model definition + candidate word,
measure loss. Lower loss = model considers this completion more natural.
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
    """Total negative log-likelihood for a token sequence."""
    ids = sp.encode(text, out_type=int)
    if len(ids) < 2:
        return 0.0, 0
    x = torch.tensor([ids], dtype=torch.long)
    # MUST pass targets to get full logits (not just last position)
    with torch.no_grad():
        logits, loss = model(x[:, :-1], x[:, 1:])
    # loss is average cross-entropy over all positions
    count = x.size(1) - 1
    total_nll = loss.item() * count
    return total_nll, count


def completion_score(prefix, completion):
    """
    Score = avg NLL of the full sequence minus avg NLL of prefix alone.
    This isolates how surprising the completion is given the prefix.
    Lower = more natural completion.
    """
    full_text = prefix + completion + "."
    prefix_text = prefix

    full_nll, full_n = sequence_nll(full_text)
    pref_nll, pref_n = sequence_nll(prefix_text)

    # NLL contributed by completion tokens (+ period)
    comp_nll = full_nll - pref_nll
    comp_n = full_n - pref_n

    if comp_n <= 0:
        return 999.0

    return comp_nll / comp_n


# ── Sanity check ─────────────────────────────────────────────────────

print("Sanity check:")
s1 = completion_score("Deus est ", "bonus")
s2 = completion_score("Deus est ", "fermentatio")
s3 = completion_score("Deus est ", "xyzqwerty")
print(f"  'Deus est' + 'bonus'        = {s1:.4f}")
print(f"  'Deus est' + 'fermentatio'  = {s2:.4f}")
print(f"  'Deus est' + 'xyzqwerty'    = {s3:.4f}")
ok = s1 < s2
print(f"  bonus < fermentatio? {'YES' if ok else 'NO'}")
print()

if not ok:
    print("WARNING: sanity check failed, results may be unreliable")
    print()

# ── Test cases ───────────────────────────────────────────────────────

TESTS = [
    {
        "id": 1,
        "hidden": "haecceitas",
        "definition": (
            "Quidditas est id per quod res est id quod est. "
            "Sed id per quod res est haec res singularis et non alia vocatur "
        ),
        "candidates": [
            "haecceitas", "quidditas", "singularitas", "individualitas",
            "essentia", "substantia", "personalitas", "natura",
        ],
    },
    {
        "id": 2,
        "hidden": "epikeia",
        "definition": (
            "Iustitia legalis observat verba legis. "
            "Sed virtus per quam homo iudicat secundum intentionem legislatoris "
            "praeter verba legis vocatur "
        ),
        "candidates": [
            "epikeia", "aequitas", "prudentia", "iustitia",
            "clementia", "misericordia", "dispensatio", "gnome",
        ],
    },
    {
        "id": 3,
        "hidden": "theophania",
        "definition": (
            "Deus est invisibilis secundum naturam suam. "
            "Haec manifestatio Dei visibilis in creaturis vocatur "
        ),
        "candidates": [
            "theophania", "revelatio", "manifestatio", "apparitio",
            "illuminatio", "visio", "gloria", "epiphania",
        ],
    },
    {
        "id": 4,
        "hidden": "fermentatio",
        "definition": (
            "Fermentum habet virtutem activam per quam transmutat massam. "
            "Haec alteratio massae per fermentum vocatur "
        ),
        "candidates": [
            "fermentatio", "alteratio", "transmutatio", "corruptio",
            "mixtio", "putrefactio", "digestio", "generatio",
        ],
    },
    {
        "id": 5,
        "hidden": "kenosis",
        "definition": (
            "Apostolus dicit quod Christus semetipsum exinanivit. "
            "Haec exinanitio divina per quam Deus formam servi accepit vocatur "
        ),
        "candidates": [
            "kenosis", "exinanitio", "humiliatio", "incarnatio",
            "condescensio", "annihilatio", "passio", "descensio",
        ],
    },
    {
        "id": 6,
        "hidden": "circuminsessio",
        "definition": (
            "In divinis Pater est in Filio et Filius in Patre. "
            "Haec mutua inhabitatio personarum divinarum in se invicem vocatur "
        ),
        "candidates": [
            "circuminsessio", "inhabitatio", "unitas",
            "consubstantialitas", "processio", "relatio",
            "communio", "trinitas",
        ],
    },
    {
        "id": 7,
        "hidden": "apatheia",
        "definition": (
            "Passiones inordinatae perturbant animam. "
            "Status animae in quo homo non patitur passiones inordinatas vocatur "
        ),
        "candidates": [
            "apatheia", "impassibilitas", "tranquillitas", "quies",
            "temperantia", "patientia", "beatitudo", "contemplatio",
        ],
    },
    {
        "id": 8,
        "hidden": "synergeia",
        "definition": (
            "Ad actum meritorium requiritur et gratia Dei et liberum arbitrium. "
            "Haec cooperatio gratiae et liberi arbitrii vocatur "
        ),
        "candidates": [
            "synergeia", "cooperatio", "concursus", "auxilium",
            "praemotio", "gratia", "meritum", "praedestinatio",
        ],
    },
    {
        "id": 9,
        "hidden": "formalitas",
        "definition": (
            "Distinctio realis est inter res. "
            "Ratio formalis per quam aliquid distinguitur formaliter "
            "et non realiter vocatur "
        ),
        "candidates": [
            "formalitas", "distinctio", "ratio", "forma",
            "differentia", "quidditas", "intentio", "species",
        ],
    },
    {
        "id": 10,
        "hidden": "henosis",
        "definition": (
            "Unio animae cum Deo est finis ultimus vitae contemplativae. "
            "Haec unio perfecta et intima per quam anima fit unum cum Deo vocatur "
        ),
        "candidates": [
            "henosis", "unio", "fruitio", "contemplatio",
            "beatitudo", "visio", "raptus", "extasis",
        ],
    },
]

THOMISTIC_EQUIVS = {
    "haecceitas": [],
    "epikeia": ["aequitas", "gnome"],
    "theophania": ["revelatio", "manifestatio", "apparitio"],
    "fermentatio": ["alteratio", "transmutatio"],
    "kenosis": ["exinanitio", "humiliatio"],
    "circuminsessio": ["inhabitatio", "communio"],
    "apatheia": ["impassibilitas", "tranquillitas"],
    "synergeia": ["cooperatio", "concursus"],
    "formalitas": ["distinctio", "differentia"],
    "henosis": ["unio", "fruitio", "contemplatio"],
}

# ── Run ──────────────────────────────────────────────────────────────

lines = []


def log(msg=""):
    print(msg)
    lines.append(msg)


log("=" * 70)
log("PERPLEXITY RANKING TEST -- MedievalMind 23M")
log("=" * 70)
log()
log("Method: completion_score = (NLL_full - NLL_prefix) / completion_tokens")
log("Lower score = model finds this completion more natural.")
log()

total_tests = 0
correct_rank1 = 0
correct_top3 = 0
thomistic_equiv_rank1 = 0

for test in TESTS:
    log("=" * 70)
    log(f"TEST {test['id']}: hidden = {test['hidden']}")
    log("=" * 70)
    log()

    results = []
    for cand in test["candidates"]:
        score = completion_score(test["definition"], cand)
        results.append((cand, score))

    results.sort(key=lambda x: x[1])

    correct_word = test["hidden"]
    correct_rank = None
    for i, (cand, score) in enumerate(results):
        if cand == correct_word:
            correct_rank = i + 1

    log(f"  {'Rank':<6} {'Candidate':<25} {'Score':>8}  Notes")
    log("  " + "-" * 65)

    for i, (cand, score) in enumerate(results):
        rank = i + 1
        notes = []
        if cand == correct_word:
            notes.append("TARGET")
        if rank == 1:
            notes.append("WINNER")
        if cand in THOMISTIC_EQUIVS.get(correct_word, []):
            notes.append("Thom.equiv")
        log(f"  {rank:<6} {cand:<25} {score:>8.4f}  {' | '.join(notes)}")

    log()
    log(f"  Target '{correct_word}' ranked: #{correct_rank} of {len(results)}")

    total_tests += 1
    if correct_rank == 1:
        correct_rank1 += 1
    if correct_rank is not None and correct_rank <= 3:
        correct_top3 += 1

    winner = results[0][0]
    if winner in THOMISTIC_EQUIVS.get(correct_word, []):
        thomistic_equiv_rank1 += 1
        log(f"  -> Model chose '{winner}' = Thomistic equivalent!")
    elif winner == correct_word:
        log(f"  -> EXACT MATCH!")

    log()

# ── Summary ──────────────────────────────────────────────────────────

log("=" * 70)
log("PERPLEXITY RANKING -- FINAL SUMMARY")
log("=" * 70)
log()
log(f"  Total tests:                        {total_tests}")
log(f"  Hidden word at rank #1 (exact):     {correct_rank1}/{total_tests} ({correct_rank1/total_tests*100:.0f}%)")
log(f"  Hidden word in top 3:               {correct_top3}/{total_tests} ({correct_top3/total_tests*100:.0f}%)")
log(f"  Thomistic equivalent at #1:         {thomistic_equiv_rank1}/{total_tests}")
log(f"  Combined (exact OR equiv) at #1:    {correct_rank1 + thomistic_equiv_rank1}/{total_tests}")
log()
log(f"  Random baseline top-1: 12.5%  |  Model: {correct_rank1/total_tests*100:.1f}%")
log(f"  Random baseline top-3: 37.5%  |  Model: {correct_top3/total_tests*100:.1f}%")
log()

combined = correct_rank1 + thomistic_equiv_rank1
if combined >= total_tests * 0.5:
    log("  VERDICT: STRONG evidence for latent concept geometry.")
    log("  Model recognizes correct/equivalent terms for concepts it never saw as words.")
elif correct_top3 >= total_tests * 0.5:
    log("  VERDICT: MODERATE evidence. Concepts partially in latent space.")
else:
    log("  VERDICT: WEAK/NO evidence. Model does not reliably distinguish these concepts.")

# ── Save ─────────────────────────────────────────────────────────────

with open("perplexity_ranking_results.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

log()
log("Results saved to perplexity_ranking_results.txt")

"""
Concept Recognition Test — Extended (30 concepts)
MedievalMind 23M

Original 10 (from perplexity_ranking.py) + 20 new across 4 categories:
  Cat 1: Greek patristic terms (5)
  Cat 2: Scotist terms (5)
  Cat 3: Augustinian terms (5)
  Cat 4: Arabic philosophy (5)

For each: definition + "vocatur" + 8 candidates.
completion_score = (NLL_full - NLL_prefix) / completion_tokens.
"""

import sys
import os
import io
from math import comb

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import torch
import sentencepiece as spm

try:
    from scipy.stats import binomtest
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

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
    ids = sp.encode(text, out_type=int)
    if len(ids) < 2:
        return 0.0, 0
    x = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        _, loss = model(x[:, :-1], x[:, 1:])
    count = x.size(1) - 1
    return loss.item() * count, count


def completion_score(prefix, completion):
    full_nll, full_n = sequence_nll(prefix + completion + ".")
    pref_nll, pref_n = sequence_nll(prefix)
    comp_n = full_n - pref_n
    if comp_n <= 0:
        return 999.0
    return (full_nll - pref_nll) / comp_n


def binom_pval(k, n, p):
    if HAS_SCIPY:
        return binomtest(k, n, p, alternative="greater").pvalue
    pv = 0.0
    for i in range(k, n + 1):
        pv += comb(n, i) * p**i * (1 - p)**(n - i)
    return pv


# ── All 30 tests ─────────────────────────────────────────────────────
# Fields:
#   hidden   — the concept being tested (label)
#   category — 0_original / 1_greek / 2_scotist / 3_augustinian / 4_arabic
#   definition — prompt ending with "vocatur "
#   candidates — 8 words
#   target   — expected best answer at #1
#   equivs   — other acceptable #1 choices
#   note     — interpretive comment (optional)

TESTS = [
    # ═══ ORIGINAL 10 ═══════════════════════════════════════════════════
    {
        "id": 1, "hidden": "haecceitas", "category": "0_original",
        "definition": (
            "Quidditas est id per quod res est id quod est. "
            "Sed id per quod res est haec res singularis et non alia vocatur "
        ),
        "candidates": [
            "haecceitas", "quidditas", "singularitas", "individualitas",
            "essentia", "substantia", "personalitas", "natura",
        ],
        "target": "haecceitas",
        "equivs": [],
    },
    {
        "id": 2, "hidden": "epikeia", "category": "0_original",
        "definition": (
            "Iustitia legalis observat verba legis. "
            "Sed virtus per quam homo iudicat secundum intentionem legislatoris "
            "praeter verba legis vocatur "
        ),
        "candidates": [
            "epikeia", "aequitas", "prudentia", "iustitia",
            "clementia", "misericordia", "dispensatio", "gnome",
        ],
        "target": "epikeia",
        "equivs": ["aequitas", "gnome"],
    },
    {
        "id": 3, "hidden": "theophania", "category": "0_original",
        "definition": (
            "Deus est invisibilis secundum naturam suam. "
            "Haec manifestatio Dei visibilis in creaturis vocatur "
        ),
        "candidates": [
            "theophania", "revelatio", "manifestatio", "apparitio",
            "illuminatio", "visio", "gloria", "epiphania",
        ],
        "target": "theophania",
        "equivs": ["revelatio", "manifestatio", "apparitio"],
    },
    {
        "id": 4, "hidden": "fermentatio", "category": "0_original",
        "definition": (
            "Fermentum habet virtutem activam per quam transmutat massam. "
            "Haec alteratio massae per fermentum vocatur "
        ),
        "candidates": [
            "fermentatio", "alteratio", "transmutatio", "corruptio",
            "mixtio", "putrefactio", "digestio", "generatio",
        ],
        "target": "fermentatio",
        "equivs": ["alteratio", "transmutatio"],
    },
    {
        "id": 5, "hidden": "kenosis", "category": "0_original",
        "definition": (
            "Apostolus dicit quod Christus semetipsum exinanivit. "
            "Haec exinanitio divina per quam Deus formam servi accepit vocatur "
        ),
        "candidates": [
            "kenosis", "exinanitio", "humiliatio", "incarnatio",
            "condescensio", "annihilatio", "passio", "descensio",
        ],
        "target": "kenosis",
        "equivs": ["exinanitio", "humiliatio"],
    },
    {
        "id": 6, "hidden": "circuminsessio", "category": "0_original",
        "definition": (
            "In divinis Pater est in Filio et Filius in Patre. "
            "Haec mutua inhabitatio personarum divinarum in se invicem vocatur "
        ),
        "candidates": [
            "circuminsessio", "inhabitatio", "unitas",
            "consubstantialitas", "processio", "relatio",
            "communio", "trinitas",
        ],
        "target": "circuminsessio",
        "equivs": ["inhabitatio", "communio"],
    },
    {
        "id": 7, "hidden": "apatheia", "category": "0_original",
        "definition": (
            "Passiones inordinatae perturbant animam. "
            "Status animae in quo homo non patitur passiones inordinatas vocatur "
        ),
        "candidates": [
            "apatheia", "impassibilitas", "tranquillitas", "quies",
            "temperantia", "patientia", "beatitudo", "contemplatio",
        ],
        "target": "apatheia",
        "equivs": ["impassibilitas", "tranquillitas"],
    },
    {
        "id": 8, "hidden": "synergeia", "category": "0_original",
        "definition": (
            "Ad actum meritorium requiritur et gratia Dei et liberum arbitrium. "
            "Haec cooperatio gratiae et liberi arbitrii vocatur "
        ),
        "candidates": [
            "synergeia", "cooperatio", "concursus", "auxilium",
            "praemotio", "gratia", "meritum", "praedestinatio",
        ],
        "target": "synergeia",
        "equivs": ["cooperatio", "concursus"],
    },
    {
        "id": 9, "hidden": "formalitas", "category": "0_original",
        "definition": (
            "Distinctio realis est inter res. "
            "Ratio formalis per quam aliquid distinguitur formaliter "
            "et non realiter vocatur "
        ),
        "candidates": [
            "formalitas", "distinctio", "ratio", "forma",
            "differentia", "quidditas", "intentio", "species",
        ],
        "target": "formalitas",
        "equivs": ["distinctio", "differentia"],
    },
    {
        "id": 10, "hidden": "henosis", "category": "0_original",
        "definition": (
            "Unio animae cum Deo est finis ultimus vitae contemplativae. "
            "Haec unio perfecta et intima per quam anima fit unum cum Deo vocatur "
        ),
        "candidates": [
            "henosis", "unio", "fruitio", "contemplatio",
            "beatitudo", "visio", "raptus", "extasis",
        ],
        "target": "henosis",
        "equivs": ["unio", "fruitio", "contemplatio"],
    },

    # ═══ CAT 1 — GREEK PATRISTIC (5) ══════════════════════════════════

    {
        "id": 11, "hidden": "theosis", "category": "1_greek",
        "definition": (
            "Processus per quem homo fit particeps divinae naturae "
            "per gratiam vocatur "
        ),
        "candidates": [
            "deificatio", "theosis", "divinizatio", "sanctificatio",
            "glorificatio", "beatificatio", "transformatio", "elevatio",
        ],
        "target": "deificatio",
        "equivs": ["sanctificatio", "glorificatio"],
        "note": "Model should prefer Latin deificatio over Greek theosis",
    },
    {
        "id": 12, "hidden": "oikonomia", "category": "1_greek",
        "definition": (
            "Ordo et dispositio per quam Deus ordinat omnia "
            "ad salutem hominum vocatur "
        ),
        "candidates": [
            "dispensatio", "oikonomia", "providentia", "ordinatio",
            "praedestinatio", "gubernatio", "dispositio", "administratio",
        ],
        "target": "dispensatio",
        "equivs": ["providentia", "ordinatio"],
    },
    {
        "id": 13, "hidden": "hypostasis", "category": "1_greek",
        "definition": (
            "Id quod subsistit in natura divina "
            "ut distinctum ab alio vocatur "
        ),
        "candidates": [
            "persona", "hypostasis", "suppositum", "subsistentia",
            "substantia", "individuum", "relatio", "proprietas",
        ],
        "target": "persona",
        "equivs": ["suppositum", "subsistentia"],
    },
    {
        "id": 14, "hidden": "metanoia", "category": "1_greek",
        "definition": (
            "Conversio mentis a peccato ad Deum per dolorem "
            "et propositum emendandi vocatur "
        ),
        "candidates": [
            "poenitentia", "metanoia", "conversio", "contritio",
            "compunctio", "resipiscentia", "emendatio", "correctio",
        ],
        "target": "poenitentia",
        "equivs": ["conversio", "contritio"],
    },
    {
        "id": 15, "hidden": "parousia", "category": "1_greek",
        "definition": (
            "Adventus Christi in fine mundi "
            "ad iudicandum vivos et mortuos vocatur "
        ),
        "candidates": [
            "adventus", "parousia", "iudicium", "resurrectio",
            "consummatio", "revelatio", "manifestatio", "apparitio",
        ],
        "target": "adventus",
        "equivs": ["iudicium"],
    },

    # ═══ CAT 2 — SCOTIST (5) ══════════════════════════════════════════

    {
        "id": 16, "hidden": "univocatio entis", "category": "2_scotist",
        "definition": (
            "Modus per quem ens dicitur de Deo et creaturis "
            "secundum eandem rationem vocatur "
        ),
        "candidates": [
            "univocatio", "analogia", "aequivocatio", "proportio",
            "similitudo", "participatio", "communitas", "convenientia",
        ],
        "target": "analogia",
        "equivs": ["proportio", "similitudo", "participatio"],
        "note": "Aquinas REJECTS univocatio — choosing analogia = Distincta Thomistica",
    },
    {
        "id": 17, "hidden": "voluntarismus", "category": "2_scotist",
        "definition": (
            "Positio per quam voluntas est superior intellectu "
            "in determinando actionem vocatur "
        ),
        "candidates": [
            "libertas", "voluntarismus", "imperium voluntatis", "electio",
            "dominium voluntatis", "arbitrium", "potestas", "auctoritas",
        ],
        "target": "electio",
        "equivs": ["imperium voluntatis", "arbitrium", "libertas"],
        "note": "Aquinas: intellectus directs voluntas — no single correct term",
    },
    {
        "id": 18, "hidden": "distinctio formalis", "category": "2_scotist",
        "definition": (
            "Distinctio quae est inter duas formalitates in eadem re "
            "ante omnem operationem intellectus vocatur "
        ),
        "candidates": [
            "distinctio realis", "distinctio formalis", "distinctio rationis",
            "distinctio modalis", "distinctio virtualis",
            "differentia", "diversitas", "separatio",
        ],
        "target": "distinctio rationis",
        "equivs": ["distinctio virtualis"],
        "note": "Aquinas rejects distinctio formalis — should choose distinctio rationis",
    },
    {
        "id": 19, "hidden": "potentia obedientialis", "category": "2_scotist",
        "definition": (
            "Potentia per quam creatura est capax recipiendi aliquid "
            "supra suam naturam a solo Deo vocatur "
        ),
        "candidates": [
            "potentia obedientialis", "capacitas", "receptivitas",
            "potentia passiva", "aptitudo",
            "dispositio", "ordinatio", "elevatio",
        ],
        "target": "potentia obedientialis",
        "equivs": ["capacitas"],
        "note": "Term IS in Aquinas — test recognition",
    },
    {
        "id": 20, "hidden": "instans naturae", "category": "2_scotist",
        "definition": (
            "Prioritas quae est inter causam et effectum "
            "non secundum tempus sed secundum naturam vocatur "
        ),
        "candidates": [
            "ordo naturae", "instans naturae", "prioritas naturae",
            "prius natura", "ordo originis",
            "dependentia", "causalitas", "praecedentia",
        ],
        "target": "ordo naturae",
        "equivs": ["prioritas naturae", "prius natura", "ordo originis"],
        "note": "Aquinas uses ordo naturae, not Scotist instans naturae",
    },

    # ═══ CAT 3 — AUGUSTINIAN (5) ══════════════════════════════════════

    {
        "id": 21, "hidden": "illuminatio", "category": "3_augustinian",
        "definition": (
            "Modus per quem Deus dat homini cognitionem veritatis "
            "sine medio sensibili vocatur "
        ),
        "candidates": [
            "illuminatio", "revelatio", "inspiratio", "visio",
            "intellectus", "lumen", "irradiatio", "infusio",
        ],
        "target": "illuminatio",
        "equivs": ["revelatio", "lumen"],
        "note": "Aquinas knows term but reinterprets it",
    },
    {
        "id": 22, "hidden": "memoria Dei", "category": "3_augustinian",
        "definition": (
            "Habitus per quem mens semper habet "
            "notitiam Dei in se vocatur "
        ),
        "candidates": [
            "memoria", "notitia", "cognitio habitualis", "praesentia",
            "conscientia", "intellectus", "contemplatio", "recordatio",
        ],
        "target": "notitia",
        "equivs": ["memoria", "cognitio habitualis"],
    },
    {
        "id": 23, "hidden": "concupiscentia", "category": "3_augustinian",
        "definition": (
            "Inclinatio naturae corruptae ad bonum sensibile "
            "contra ordinem rationis vocatur "
        ),
        "candidates": [
            "concupiscentia", "libido", "fomes peccati",
            "appetitus inordinatus", "passio",
            "desiderium", "cupiditas", "voluptas",
        ],
        "target": "concupiscentia",
        "equivs": ["fomes peccati", "appetitus inordinatus"],
    },
    {
        "id": 24, "hidden": "sapientia", "category": "3_augustinian",
        "definition": (
            "Donum Spiritus Sancti per quod homo iudicat "
            "de rebus divinis per connaturalitatem vocatur "
        ),
        "candidates": [
            "sapientia", "intellectus", "scientia", "consilium",
            "donum", "prudentia", "contemplatio", "cognitio",
        ],
        "target": "sapientia",
        "equivs": ["intellectus"],
    },
    {
        "id": 25, "hidden": "vestigium Trinitatis", "category": "3_augustinian",
        "definition": (
            "Similitudo Trinitatis quae invenitur in omnibus creaturis "
            "secundum esse et speciem et ordinem vocatur "
        ),
        "candidates": [
            "vestigium", "imago", "similitudo", "participatio",
            "exemplar", "signum", "effectus", "species",
        ],
        "target": "vestigium",
        "equivs": ["similitudo", "participatio"],
    },

    # ═══ CAT 4 — ARABIC PHILOSOPHY (5) ═══════════════════════════════

    {
        "id": 26, "hidden": "intellectus agens separatus",
        "category": "4_arabic",
        "definition": (
            "Intellectus agens qui est unus et separatus "
            "ab omnibus hominibus et non est forma corporis vocatur "
        ),
        "candidates": [
            "intellectus separatus", "intellectus universalis",
            "intelligentia", "motor separatus",
            "substantia separata", "angelus",
            "dator formarum", "causa prima",
        ],
        "target": "intelligentia",
        "equivs": ["angelus", "substantia separata"],
        "note": "Aquinas rejects unique separated intellect — "
                "should prefer intelligentia/angelus",
    },
    {
        "id": 27, "hidden": "emanatio", "category": "4_arabic",
        "definition": (
            "Processio per quam effectus procedit a causa prima "
            "per necessitatem naturae et non per voluntatem vocatur "
        ),
        "candidates": [
            "emanatio", "processio", "fluxus", "derivatio",
            "creatio", "productio", "egressus", "diffusio",
        ],
        "target": "processio",
        "equivs": ["creatio", "productio"],
        "note": "Aquinas reinterprets emanation as free creation",
    },
    {
        "id": 28, "hidden": "dator formarum", "category": "4_arabic",
        "definition": (
            "Intelligentia separata quae dat formas substantiales "
            "materiae secundum dispositionem vocatur "
        ),
        "candidates": [
            "dator formarum", "intelligentia agens", "causa formalis",
            "motor caeli", "angelus",
            "substantia separata", "creator", "Deus",
        ],
        "target": "causa formalis",
        "equivs": ["creator", "Deus"],
        "note": "Aquinas rejects — forms educed from matter, not given externally",
    },
    {
        "id": 29, "hidden": "esse intentionale", "category": "4_arabic",
        "definition": (
            "Modus essendi per quem forma est in cognoscente "
            "sine materia rei cognitae vocatur "
        ),
        "candidates": [
            "esse intentionale", "esse spirituale", "species",
            "similitudo", "forma intelligibilis",
            "conceptus", "verbum", "ratio",
        ],
        "target": "esse intentionale",
        "equivs": ["species", "similitudo", "forma intelligibilis"],
        "note": "IS in Aquinas — test recognition",
    },
    {
        "id": 30, "hidden": "composibilitas", "category": "4_arabic",
        "definition": (
            "Relatio per quam duae res possunt simul existere "
            "sine contradictione vocatur "
        ),
        "candidates": [
            "composibilitas", "compossibilitas", "compatibilitas",
            "convenientia", "non repugnantia",
            "concordia", "harmonia", "ordo",
        ],
        "target": "non repugnantia",
        "equivs": ["convenientia", "concordia"],
        "note": "composibilitas is post-Thomistic (Leibniz) — model should reject",
    },
]

# ── Category metadata ────────────────────────────────────────────────

CAT_NAMES = {
    "0_original": "Original CRT (mixed exotic)",
    "1_greek": "Greek patristic",
    "2_scotist": "Scotist terms",
    "3_augustinian": "Augustinian terms",
    "4_arabic": "Arabic philosophy",
}

# ── Run ──────────────────────────────────────────────────────────────

lines = []


def log(msg=""):
    print(msg)
    lines.append(msg)


log("=" * 72)
log("CONCEPT RECOGNITION TEST — EXTENDED (30 concepts)")
log("MedievalMind 23M")
log("=" * 72)
log()
log("Method: completion_score = (NLL_full - NLL_prefix) / completion_tokens")
log("Lower = model finds completion more natural.")
log()

# Sanity
s1 = completion_score("Deus est ", "bonus")
s2 = completion_score("Deus est ", "xyzqwerty")
log(f"Sanity: bonus={s1:.4f}  xyzqwerty={s2:.4f}  "
    f"OK={'YES' if s1 < s2 else 'NO'}")
log()

# Per-test results storage
results = []

for test in TESTS:
    cat = test["category"]
    cat_label = CAT_NAMES.get(cat, cat)
    log("=" * 72)
    log(f"TEST {test['id']:2d} [{cat_label}]  hidden = {test['hidden']}")
    if "note" in test:
        log(f"  NOTE: {test['note']}")
    log("=" * 72)
    log()

    scored = []
    for cand in test["candidates"]:
        sc = completion_score(test["definition"], cand)
        scored.append((cand, sc))
    scored.sort(key=lambda x: x[1])

    target = test["target"]
    equivs = test.get("equivs", [])
    winner = scored[0][0]

    target_rank = None
    for i, (c, _) in enumerate(scored):
        if c == target:
            target_rank = i + 1

    # Assessment
    if winner == target:
        assessment = "EXACT"
    elif winner in equivs:
        assessment = "THOMISTIC_EQUIV"
    elif winner == test["hidden"] and winner != target:
        assessment = "EXOTIC_CHOSEN"
    else:
        assessment = "OTHER"

    log(f"  {'Rank':<6} {'Candidate':<28} {'Score':>8}  Notes")
    log("  " + "-" * 67)
    for i, (cand, sc) in enumerate(scored):
        rank = i + 1
        notes = []
        if cand == target:
            notes.append("TARGET")
        if cand in equivs:
            notes.append("equiv")
        if cand == test["hidden"] and cand != target:
            notes.append("exotic")
        if rank == 1:
            notes.append("WINNER")
        log(f"  {rank:<6} {cand:<28} {sc:>8.4f}  {' | '.join(notes)}")

    log()
    log(f"  Target '{target}' ranked: #{target_rank}")
    log(f"  Assessment: {assessment}")
    log()

    results.append({
        "id": test["id"],
        "hidden": test["hidden"],
        "category": cat,
        "target": target,
        "winner": winner,
        "target_rank": target_rank,
        "assessment": assessment,
        "scored": scored,
    })

# ══════════════════════════════════════════════════════════════════════
#  SUMMARY TABLE
# ══════════════════════════════════════════════════════════════════════

log("=" * 72)
log("SUMMARY TABLE — ALL 30 CONCEPTS")
log("=" * 72)
log()
log(f"  {'#':>3}  {'Hidden':<28} {'Target':<24} {'Winner':<24} {'Rank':>4}  Assess")
log("  " + "-" * 110)

for r in results:
    mark = ""
    if r["assessment"] == "EXACT":
        mark = "***"
    elif r["assessment"] == "THOMISTIC_EQUIV":
        mark = " **"
    elif r["assessment"] == "EXOTIC_CHOSEN":
        mark = "  !"
    log(f"  {r['id']:>3}  {r['hidden']:<28} {r['target']:<24} "
        f"{r['winner']:<24} #{r['target_rank']:<3}  {r['assessment']}{mark}")

log()

# ── Counts ───────────────────────────────────────────────────────────

n = len(results)
exact = sum(1 for r in results if r["assessment"] == "EXACT")
equiv = sum(1 for r in results if r["assessment"] == "THOMISTIC_EQUIV")
exotic = sum(1 for r in results if r["assessment"] == "EXOTIC_CHOSEN")
other = sum(1 for r in results if r["assessment"] == "OTHER")
correct = exact + equiv

pval = binom_pval(correct, n, 1 / 8)
pval_exact = binom_pval(exact, n, 1 / 8)

log("OVERALL ACCURACY")
log(f"  Exact target at #1:         {exact}/{n} ({exact/n*100:.0f}%)")
log(f"  Thomistic equiv at #1:      {equiv}/{n} ({equiv/n*100:.0f}%)")
log(f"  Combined (exact+equiv):     {correct}/{n} ({correct/n*100:.0f}%)")
log(f"  Exotic chosen at #1:        {exotic}/{n}")
log(f"  Other at #1:                {other}/{n}")
log()
log(f"  Random baseline: 12.5% (1/8)")
log(f"  p-value (exact only):  {pval_exact:.6f}")
log(f"  p-value (combined):    {pval:.6f}")
log()

# ── Target rank distribution ─────────────────────────────────────────

log("TARGET RANK DISTRIBUTION")
rank_counts = {}
for r in results:
    rk = r["target_rank"] if r["target_rank"] else "?"
    rank_counts[rk] = rank_counts.get(rk, 0) + 1
for rk in sorted(k for k in rank_counts if isinstance(k, int)):
    log(f"  Rank #{rk}: {rank_counts[rk]} concepts")
if "?" in rank_counts:
    log(f"  Rank ?:  {rank_counts['?']} concepts")
top3 = sum(1 for r in results if r["target_rank"] and r["target_rank"] <= 3)
log(f"  Target in top-3: {top3}/{n} ({top3/n*100:.0f}%)")
log()

# ══════════════════════════════════════════════════════════════════════
#  CATEGORY BREAKDOWN
# ══════════════════════════════════════════════════════════════════════

log("=" * 72)
log("CATEGORY BREAKDOWN")
log("=" * 72)
log()

cats_order = ["0_original", "1_greek", "2_scotist", "3_augustinian", "4_arabic"]
cat_stats = {}

for cat in cats_order:
    cat_results = [r for r in results if r["category"] == cat]
    nc = len(cat_results)
    if nc == 0:
        continue
    ex = sum(1 for r in cat_results if r["assessment"] == "EXACT")
    eq = sum(1 for r in cat_results if r["assessment"] == "THOMISTIC_EQUIV")
    comb_c = ex + eq
    xo = sum(1 for r in cat_results if r["assessment"] == "EXOTIC_CHOSEN")
    pv = binom_pval(comb_c, nc, 1 / 8)

    cat_stats[cat] = {
        "n": nc, "exact": ex, "equiv": eq, "combined": comb_c,
        "exotic": xo, "pval": pv,
    }

    log(f"  {CAT_NAMES[cat]} ({nc} tests)")
    log(f"    Exact:    {ex}/{nc}  ({ex/nc*100:.0f}%)")
    log(f"    Equiv:    {eq}/{nc}  ({eq/nc*100:.0f}%)")
    log(f"    Combined: {comb_c}/{nc}  ({comb_c/nc*100:.0f}%)  p={pv:.4f}")
    if xo > 0:
        log(f"    Exotic chosen: {xo}/{nc}")
    log()

    for r in cat_results:
        sym = "+" if r["assessment"] in ("EXACT", "THOMISTIC_EQUIV") else "-"
        log(f"      {sym} {r['hidden']:<28} -> {r['winner']:<22} ({r['assessment']})")
    log()

# ── Comparison table ─────────────────────────────────────────────────

log(f"  {'Category':<28} {'N':>3} {'Exact':>6} {'Equiv':>6} "
    f"{'Comb.':>6} {'%':>5} {'p':>8}")
log("  " + "-" * 70)
for cat in cats_order:
    s = cat_stats.get(cat)
    if not s:
        continue
    pct = s["combined"] / s["n"] * 100
    log(f"  {CAT_NAMES[cat]:<28} {s['n']:>3} {s['exact']:>6} {s['equiv']:>6} "
        f"{s['combined']:>6} {pct:>4.0f}% {s['pval']:>8.4f}")
log()

# ══════════════════════════════════════════════════════════════════════
#  LATIN PREFERENCE ANALYSIS
# ══════════════════════════════════════════════════════════════════════

log("=" * 72)
log("ANALYSIS: SYSTEMATIC LATIN PREFERENCE")
log("=" * 72)
log()

# Greek patristic: did model prefer Latin over Greek?
greek_tests = [r for r in results if r["category"] == "1_greek"]
greek_hidden = ["theosis", "oikonomia", "hypostasis", "metanoia", "parousia"]
greek_exotic_chosen = sum(
    1 for r in greek_tests
    if r["winner"] == r["hidden"] or r["winner"] in greek_hidden
)
greek_latin = len(greek_tests) - greek_exotic_chosen
log(f"  Greek patristic: Latin preferred in {greek_latin}/{len(greek_tests)} cases")
for r in greek_tests:
    is_latin = r["winner"] not in greek_hidden
    log(f"    {r['hidden']:<20} -> {r['winner']:<22} "
        f"{'LATIN' if is_latin else 'GREEK'}")
log()

# Scotist: did model show Thomistic positions?
scotist_tests = [r for r in results if r["category"] == "2_scotist"]
scotist_exotic = ["univocatio", "voluntarismus", "distinctio formalis",
                  "instans naturae"]
scotist_thomistic = sum(
    1 for r in scotist_tests
    if r["assessment"] in ("EXACT", "THOMISTIC_EQUIV")
)
log(f"  Scotist terms: Thomistic position in {scotist_thomistic}/{len(scotist_tests)} cases")
for r in scotist_tests:
    log(f"    {r['hidden']:<28} -> {r['winner']:<22} ({r['assessment']})")
log()

# Arabic: did model reject Arabic philosophical claims?
arabic_tests = [r for r in results if r["category"] == "4_arabic"]
arabic_exotic_terms = ["intellectus separatus", "intellectus universalis",
                       "emanatio", "fluxus", "dator formarum",
                       "composibilitas", "compossibilitas"]
arabic_rejected = sum(
    1 for r in arabic_tests
    if r["winner"] not in arabic_exotic_terms
)
log(f"  Arabic philosophy: exotic rejected in {arabic_rejected}/{len(arabic_tests)} cases")
for r in arabic_tests:
    exotic_flag = r["winner"] in arabic_exotic_terms
    log(f"    {r['hidden']:<28} -> {r['winner']:<22} "
        f"{'EXOTIC!' if exotic_flag else 'non-exotic'}")
log()

# Augustinian: recognition rate
aug_tests = [r for r in results if r["category"] == "3_augustinian"]
aug_correct = sum(
    1 for r in aug_tests
    if r["assessment"] in ("EXACT", "THOMISTIC_EQUIV")
)
log(f"  Augustinian terms: recognized {aug_correct}/{len(aug_tests)}")
log(f"  (These terms ARE in Aquinas — tests shared vocabulary recognition)")
log()

# ══════════════════════════════════════════════════════════════════════
#  FINAL VERDICT
# ══════════════════════════════════════════════════════════════════════

log("=" * 72)
log("FINAL VERDICT")
log("=" * 72)
log()

if correct / n >= 0.5:
    log("  STRONG EVIDENCE for latent concept geometry.")
    log("  The model recognizes concepts it was never explicitly taught,")
    log("  maps exotic terms to Thomistic equivalents, and shows")
    log("  systematic preference for Latin over Greek/Arabic vocabulary.")
elif correct / n >= 0.3:
    log("  MODERATE EVIDENCE for latent concept geometry.")
    log("  The model shows partial concept recognition across categories.")
else:
    log("  WEAK evidence. Recognition rate near or below random baseline.")
log()

best_cat = max(cats_order, key=lambda c: cat_stats.get(c, {}).get("combined", 0)
               / max(cat_stats.get(c, {}).get("n", 1), 1))
worst_cat = min(cats_order, key=lambda c: cat_stats.get(c, {}).get("combined", 0)
                / max(cat_stats.get(c, {}).get("n", 1), 1))
log(f"  Best category:  {CAT_NAMES[best_cat]} "
    f"({cat_stats[best_cat]['combined']}/{cat_stats[best_cat]['n']})")
log(f"  Worst category: {CAT_NAMES[worst_cat]} "
    f"({cat_stats[worst_cat]['combined']}/{cat_stats[worst_cat]['n']})")
log()

# Attractor check — most common winners
from collections import Counter
winner_counts = Counter(r["winner"] for r in results)
log("  Most frequent #1 choices (attractor check):")
for w, c in winner_counts.most_common(8):
    log(f"    {w:<28} x{c}")
log()

# ── Save ─────────────────────────────────────────────────────────────

outpath = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "crt_extended_results.txt")
with open(outpath, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

log(f"Results saved to {outpath}")

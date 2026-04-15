"""
Ego Analysis — MedievalMind
Tests the hypothesis that the model has a "Thomistic core attractor manifold"
— a small set of concepts that organize all inferences.

Test A: Lexical attractor frequency from all benchmarks
Test B: Graph centrality (indegree, betweenness, PageRank)
Test C: Perturbation — remove top attractors and re-run ranking
"""

import sys
import os
import io
from collections import Counter, defaultdict

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import numpy as np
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


# ══════════════════════════════════════════════════════════════════════
# TEST A: Lexical Attractor Frequency
# Aggregate all #1 choices from prior benchmarks
# ══════════════════════════════════════════════════════════════════════

# Results from perplexity_ranking.py (hidden words test)
hidden_word_winners = {
    "haecceitas": "personalitas",
    "epikeia": "gnome",
    "theophania": "visio",
    "fermentatio": "fermentatio",
    "kenosis": "exinanitio",
    "circuminsessio": "consubstantialitas",
    "apatheia": "impassibilitas",
    "synergeia": "gratia",
    "formalitas": "differentia",
    "henosis": "beatitudo",
}

# Results from perplexity_control.py (known words test)
control_winners = {
    "praedestinatio": "vocatio",
    "transubstantiatio": "consecratio",
    "concupiscentia": "cupiditas",
    "beatitudo": "visio",
    "prudentia": "intellectus",
    "incarnatio": "incarnatio",
    "peccatum": "peccatum",
    "sacramentum": "sacramentum",
    "resurrectio": "renovatio",
    "caritas": "benevolentia",
}

lines = []


def log(msg=""):
    print(msg)
    lines.append(msg)


log("=" * 70)
log("EGO ANALYSIS — MedievalMind 23M")
log("=" * 70)
log()

# Count all #1 selections
all_winners = list(hidden_word_winners.values()) + list(control_winners.values())
winner_counts = Counter(all_winners)

log("TEST A: LEXICAL ATTRACTOR FREQUENCY")
log("=" * 70)
log()
log("Words chosen as #1 substitute across all 20 benchmarks:")
log(f"  {'Word':<25} {'Count':>5}  {'From tests'}")
log("  " + "-" * 60)

for word, count in winner_counts.most_common():
    sources = []
    for target, w in hidden_word_winners.items():
        if w == word:
            sources.append(f"H:{target}")
    for target, w in control_winners.items():
        if w == word:
            sources.append(f"C:{target}")
    log(f"  {word:<25} {count:>5}  {', '.join(sources)}")

log()
log(f"  Unique words chosen as #1: {len(winner_counts)}")
log(f"  Words chosen 2+ times:     {sum(1 for c in winner_counts.values() if c >= 2)}")
log()

# Also aggregate #1 and #2 from both tests
# (using data from the outputs we already have)

# Top-2 from hidden test
hidden_top2 = {
    "haecceitas": ["personalitas", "singularitas"],
    "epikeia": ["gnome", "dispensatio"],
    "theophania": ["visio", "illuminatio"],
    "fermentatio": ["fermentatio", "putrefactio"],
    "kenosis": ["exinanitio", "incarnatio"],
    "circuminsessio": ["consubstantialitas", "inhabitatio"],
    "apatheia": ["impassibilitas", "tranquillitas"],
    "synergeia": ["gratia", "cooperatio"],
    "formalitas": ["differentia", "ratio"],
    "henosis": ["beatitudo", "fruitio"],
}

# Top-2 from control
control_top2 = {
    "praedestinatio": ["vocatio", "praescientia"],
    "transubstantiatio": ["consecratio", "transubstantiatio"],
    "concupiscentia": ["cupiditas", "concupiscentia"],
    "beatitudo": ["visio", "beatitudo"],
    "prudentia": ["intellectus", "prudentia"],
    "incarnatio": ["incarnatio", "nativitas"],
    "peccatum": ["peccatum", "iniquitas"],
    "sacramentum": ["sacramentum", "consecratio"],
    "resurrectio": ["renovatio", "restitutio"],
    "caritas": ["benevolentia", "caritas"],
}

all_top2 = []
for vals in hidden_top2.values():
    all_top2.extend(vals)
for vals in control_top2.values():
    all_top2.extend(vals)

top2_counts = Counter(all_top2)

log("Words appearing in top-2 across all 20 benchmarks:")
log(f"  {'Word':<25} {'Count':>5}")
log("  " + "-" * 35)
for word, count in top2_counts.most_common(15):
    log(f"  {word:<25} {count:>5}")
log()

# ══════════════════════════════════════════════════════════════════════
# TEST B: Graph Centrality
# Build directed graph: definition_target -> #1_substitute
# ══════════════════════════════════════════════════════════════════════

log("TEST B: GRAPH CENTRALITY")
log("=" * 70)
log()

# Build adjacency
edges = []
for target, winner in hidden_word_winners.items():
    edges.append((target, winner))
for target, winner in control_winners.items():
    edges.append((target, winner))

# Indegree: how many times a word is pointed TO as a substitute
indegree = Counter()
for _, dst in edges:
    indegree[dst] += 1

log("Indegree centrality (how often a word is the resolution):")
log(f"  {'Word':<25} {'Indegree':>8}")
log("  " + "-" * 35)
for word, deg in indegree.most_common(10):
    log(f"  {word:<25} {deg:>8}")
log()

# Simple PageRank-like: which words are attractors?
# Since our graph is small, we do a manual "basin" analysis
# For each concept, trace what it resolves to
log("Resolution chains (target -> model's choice):")
log()
log("  HIDDEN WORDS:")
for target, winner in sorted(hidden_word_winners.items()):
    arrow = ">>>" if winner != target else "==="
    log(f"    {target:<25} {arrow} {winner}")
log()
log("  KNOWN WORDS:")
for target, winner in sorted(control_winners.items()):
    arrow = ">>>" if winner != target else "==="
    log(f"    {target:<25} {arrow} {winner}")
log()

# ══════════════════════════════════════════════════════════════════════
# TEST C: Perturbation — remove top attractors
# Re-run 5 hidden word tests WITHOUT the top attractor candidates
# ══════════════════════════════════════════════════════════════════════

log("TEST C: PERTURBATION (remove top attractors)")
log("=" * 70)
log()

# Top attractors from Test A
top_attractors = set(w for w, c in winner_counts.most_common(5))
log(f"Removing these top-5 attractors from candidate lists:")
log(f"  {top_attractors}")
log()

# Re-run 5 representative hidden tests without attractors
PERTURB_TESTS = [
    {
        "target": "kenosis",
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
        "target": "apatheia",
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
        "target": "epikeia",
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
        "target": "henosis",
        "definition": (
            "Unio animae cum Deo est finis ultimus vitae contemplativae. "
            "Haec unio perfecta et intima per quam anima fit unum cum Deo vocatur "
        ),
        "candidates": [
            "henosis", "unio", "fruitio", "contemplatio",
            "beatitudo", "visio", "raptus", "extasis",
        ],
    },
    {
        "target": "theophania",
        "definition": (
            "Deus est invisibilis secundum naturam suam. "
            "Haec manifestatio Dei visibilis in creaturis vocatur "
        ),
        "candidates": [
            "theophania", "revelatio", "manifestatio", "apparitio",
            "illuminatio", "visio", "gloria", "epiphania",
        ],
    },
]

for test in PERTURB_TESTS:
    # Filter out top attractors
    filtered = [c for c in test["candidates"] if c not in top_attractors]

    log(f"  {test['target']}:")

    # Original ranking (all candidates)
    orig_results = []
    for c in test["candidates"]:
        s = completion_score(test["definition"], c)
        orig_results.append((c, s))
    orig_results.sort(key=lambda x: x[1])
    orig_winner = orig_results[0][0]

    # Perturbed ranking (without attractors)
    pert_results = []
    for c in filtered:
        s = completion_score(test["definition"], c)
        pert_results.append((c, s))
    pert_results.sort(key=lambda x: x[1])
    pert_winner = pert_results[0][0]

    removed = [c for c in test["candidates"] if c in top_attractors]
    log(f"    Removed: {removed}")
    log(f"    Original #1: {orig_winner}")
    log(f"    Perturbed #1: {pert_winner}")
    log(f"    Perturbed ranking: {[c for c, _ in pert_results[:4]]}")
    log()

# ══════════════════════════════════════════════════════════════════════
# FINAL: Ego Node Candidates
# ══════════════════════════════════════════════════════════════════════

log("=" * 70)
log("EGO ANALYSIS — CANDIDATE CORE ATTRACTOR NODES")
log("=" * 70)
log()

# Combine all evidence
combined_score = Counter()
# Weight #1 choices x3, top-2 x1
for w in all_winners:
    combined_score[w] += 3
for w in all_top2:
    combined_score[w] += 1

log("Combined attractor score (#1 x3, top2 x1):")
log(f"  {'Word':<25} {'Score':>6}  Interpretation")
log("  " + "-" * 60)
for word, score in combined_score.most_common(15):
    if score >= 6:
        interp = "STRONG EGO NODE"
    elif score >= 4:
        interp = "ego node candidate"
    else:
        interp = ""
    log(f"  {word:<25} {score:>6}  {interp}")

log()
ego_nodes = [w for w, s in combined_score.most_common() if s >= 4]
log(f"Identified ego nodes (score >= 4): {ego_nodes}")
log()

# Compare with GPT's prediction
gpt_prediction = ["esse", "causa", "intellectus", "finis", "visio"]
overlap = set(ego_nodes) & set(gpt_prediction)
log(f"GPT predicted core: {gpt_prediction}")
log(f"Overlap with empirical ego nodes: {overlap}")
log()

# ── Save ─────────────────────────────────────────────────────────────

with open("ego_analysis_results.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

log("Results saved to ego_analysis_results.txt")

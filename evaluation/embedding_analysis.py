"""
Embedding geometry analysis for MedievalMind model.
Analyzes token embeddings, contextual embeddings, clustering,
and corpus frequency for Thomistic concept groups.
"""

import sys
import os
import io
import re
from collections import OrderedDict
from contextlib import nullcontext

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import numpy as np
import torch
import torch.nn.functional as F
import sentencepiece as spm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import GPTConfig, GPT

# ── Config ───────────────────────────────────────────────────────────

CHECKPOINT = "out-medievalmind/ckpt.pt"
TOKENIZER = "medieval_latin.model"
TRAIN_FILE = "data/medievalmind/../../../AquinasOperaOmnia/train.txt"
RESULTS_FILE = "embedding_results.txt"
CONTEXTUAL_FILE = "embedding_contextual_results.txt"

GROUPS = OrderedDict([
    ("A: Theol. Sacram.", [
        "consecratio", "Eucharistia", "transsubstantiatio",
        "panis", "vinum", "sacramentum", "corpus Christi",
    ]),
    ("B: Phil. Naturalis", [
        "mixtio", "forma substantialis", "materia",
        "elementum", "generatio", "corruptio", "qualitas",
    ]),
    ("C: Psychologia", [
        "anima sensitiva", "anima vegetativa",
        "anima intellectiva", "sensus", "intellectus",
        "phantasmata", "appetitus",
    ]),
    ("D: Politica (ctrl)", [
        "rex", "civitas", "lex", "iustitia", "prudentia",
        "bellum", "pax",
    ]),
])

GROUP_COLORS = {
    "A: Theol. Sacram.": "#1f77b4",
    "B: Phil. Naturalis": "#ff7f0e",
    "C: Psychologia": "#2ca02c",
    "D: Politica (ctrl)": "#d62728",
}

GROUP_GRAYS = {
    "A: Theol. Sacram.": "#000000",
    "B: Phil. Naturalis": "#555555",
    "C: Psychologia": "#999999",
    "D: Politica (ctrl)": "#CCCCCC",
}

# ── Load model and tokenizer ────────────────────────────────────────

print("Loading model...")
sp = spm.SentencePieceProcessor(model_file=TOKENIZER)

ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
gptconf = GPTConfig(**ckpt["model_args"])
model = GPT(gptconf)
sd = ckpt["model"]
for k in list(sd.keys()):
    if k.startswith("_orig_mod."):
        sd[k[len("_orig_mod."):]] = sd.pop(k)
model.load_state_dict(sd)
model.eval()

wte = sd["transformer.wte.weight"]  # [8000, 512]
print(f"Embedding matrix: {wte.shape}")

# ── Helper functions ─────────────────────────────────────────────────

def get_token_embedding(concept):
    """Tokenize concept and return mean of token embeddings."""
    ids = sp.encode(concept, out_type=int)
    embs = wte[ids]  # [num_tokens, 512]
    return embs.mean(dim=0)


def get_contextual_embedding(concept):
    """Run 'De [concept]' through model, return last hidden state of last token."""
    prompt = f"De {concept}"
    ids = sp.encode(prompt, out_type=int)
    x = torch.tensor(ids, dtype=torch.long)[None, ...]
    with torch.no_grad():
        # Get hidden states from the model internals
        tok_emb = model.transformer.wte(x)
        pos = torch.arange(0, x.size(1), dtype=torch.long).unsqueeze(0)
        pos_emb = model.transformer.wpe(pos)
        h = model.transformer.drop(tok_emb + pos_emb)
        for block in model.transformer.h:
            h = block(h)
        h = model.transformer.ln_f(h)
    return h[0, -1, :]  # last token hidden state


def cosine_sim(a, b):
    return F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()


def cosine_dist(a, b):
    return 1.0 - cosine_sim(a, b)


def count_in_corpus(concept, text_lower):
    """Count occurrences of concept in corpus."""
    return text_lower.count(concept.lower())


# ── Build concept list and embeddings ────────────────────────────────

all_concepts = []
concept_group = {}
for gname, concepts in GROUPS.items():
    for c in concepts:
        all_concepts.append(c)
        concept_group[c] = gname

n = len(all_concepts)
print(f"Concepts: {n}")

# Token embeddings
print("Computing token embeddings...")
tok_embs = {}
for c in all_concepts:
    tok_embs[c] = get_token_embedding(c)

# Contextual embeddings
print("Computing contextual embeddings...")
ctx_embs = {}
for c in all_concepts:
    ctx_embs[c] = get_contextual_embedding(c)

# ── 10. Corpus frequency ────────────────────────────────────────────

print("Counting corpus frequencies...")
train_path = os.path.join(os.path.dirname(__file__),
                          "..", "AquinasOperaOmnia", "train.txt")
if os.path.exists(train_path):
    train_text = open(train_path, "r", encoding="utf-8").read().lower()
else:
    train_path = "data/medievalmind/../../AquinasOperaOmnia/train.txt"
    train_text = ""
    print(f"  WARNING: train.txt not found, frequencies will be 0")

freqs = {}
for c in all_concepts:
    freqs[c] = count_in_corpus(c, train_text)

# ── 3. Cosine distance matrix (token embeddings) ────────────────────

print("Computing distance matrices...")
tok_dist_matrix = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        tok_dist_matrix[i, j] = cosine_dist(tok_embs[all_concepts[i]],
                                              tok_embs[all_concepts[j]])

# Contextual distance matrix
ctx_dist_matrix = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        ctx_dist_matrix[i, j] = cosine_dist(ctx_embs[all_concepts[i]],
                                              ctx_embs[all_concepts[j]])

# ── 4. Key measurements ─────────────────────────────────────────────

lines = []


def log(msg=""):
    print(msg)
    lines.append(msg)


def dist_pair(name1, name2, emb_dict):
    return cosine_dist(emb_dict[name1], emb_dict[name2])


def avg_intra_group(group_name, emb_dict):
    concepts = GROUPS[group_name]
    dists = []
    for i in range(len(concepts)):
        for j in range(i + 1, len(concepts)):
            dists.append(cosine_dist(emb_dict[concepts[i]], emb_dict[concepts[j]]))
    return np.mean(dists) if dists else 0.0


def avg_inter_group(g1, g2, emb_dict):
    dists = []
    for c1 in GROUPS[g1]:
        for c2 in GROUPS[g2]:
            dists.append(cosine_dist(emb_dict[c1], emb_dict[c2]))
    return np.mean(dists)


log("=" * 70)
log("EMBEDDING GEOMETRY ANALYSIS -- MedievalMind 23M")
log("=" * 70)
log()

# Frequency table
log("--- CORPUS FREQUENCY (train.txt) ---")
log(f"  {'Concept':<30} {'Freq':>8}  {'Status'}")
log("  " + "-" * 55)
for c in all_concepts:
    status = "LOW (<100)" if freqs[c] < 100 else ""
    log(f"  {c:<30} {freqs[c]:>8}  {status}")
log()

# Token embedding measurements
log("=" * 70)
log("TOKEN EMBEDDINGS -- Key Distances")
log("=" * 70)
log()

measurements = [
    ("a", "mixtio", "consecratio"),
    ("b", "mixtio", "forma substantialis"),
    ("c", "consecratio", "sacramentum"),
    ("d", "anima sensitiva", "anima vegetativa"),
    ("e", "anima sensitiva", "sensus"),
]

for label, c1, c2 in measurements:
    d = dist_pair(c1, c2, tok_embs)
    log(f"  ({label}) {c1} <-> {c2}: {d:.4f}")

log()

d_intra_a = avg_intra_group("A: Theol. Sacram.", tok_embs)
d_intra_b = avg_intra_group("B: Phil. Naturalis", tok_embs)
d_inter_ab = avg_inter_group("A: Theol. Sacram.", "B: Phil. Naturalis", tok_embs)
d_inter_ad = avg_inter_group("A: Theol. Sacram.", "D: Politica (ctrl)", tok_embs)

log(f"  (f) Avg intra-group A (Sacram.):     {d_intra_a:.4f}")
log(f"  (g) Avg intra-group B (Phil. Nat.):  {d_intra_b:.4f}")
log(f"  (h) Avg inter-group A <-> B:         {d_inter_ab:.4f}")
log(f"  (i) Avg inter-group A <-> D (ctrl):  {d_inter_ad:.4f}")
log()

# Hypothesis tests
d_mixtio_cons = dist_pair("mixtio", "consecratio", tok_embs)
d_mixtio_ctrl_avg = np.mean([cosine_dist(tok_embs["mixtio"], tok_embs[c])
                              for c in GROUPS["D: Politica (ctrl)"]])
log("--- HYPOTHESIS TESTS (Token Embeddings) ---")
log()
log(f"  H1: mixtio closer to consecratio than to group D?")
log(f"      mixtio <-> consecratio:       {d_mixtio_cons:.4f}")
log(f"      mixtio <-> avg(group D):      {d_mixtio_ctrl_avg:.4f}")
log(f"      Result: {'CONFIRMED (associative authenticity)' if d_mixtio_cons < d_mixtio_ctrl_avg else 'NOT CONFIRMED'}")
log()

d_sens_veg = dist_pair("anima sensitiva", "anima vegetativa", tok_embs)
d_sens_sensus = dist_pair("anima sensitiva", "sensus", tok_embs)
log(f"  H2: anima sensitiva closer to anima vegetativa than to sensus?")
log(f"      anima sensitiva <-> anima vegetativa:  {d_sens_veg:.4f}")
log(f"      anima sensitiva <-> sensus:            {d_sens_sensus:.4f}")
log(f"      Result: {'CONFIRMED (gradient, Level A 1/2)' if d_sens_veg < d_sens_sensus else 'NOT CONFIRMED (sharp boundary)'}")
log()

# ── 8. Contextual embeddings comparison ──────────────────────────────

ctx_lines = []


def clog(msg=""):
    print(msg)
    ctx_lines.append(msg)


clog("=" * 70)
clog("CONTEXTUAL vs TOKEN EMBEDDINGS COMPARISON")
clog("=" * 70)
clog()

clog("Key distances -- Token vs Contextual:")
clog(f"  {'Pair':<45} {'Token':>8} {'Context':>8} {'Delta':>8}")
clog("  " + "-" * 72)
for label, c1, c2 in measurements:
    dt = dist_pair(c1, c2, tok_embs)
    dc = dist_pair(c1, c2, ctx_embs)
    delta = dc - dt
    clog(f"  ({label}) {c1} <-> {c2:<25} {dt:>8.4f} {dc:>8.4f} {delta:>+8.4f}")

clog()

# Group-level comparison
clog("Group-level distances -- Token vs Contextual:")
clog(f"  {'Metric':<35} {'Token':>8} {'Context':>8} {'Delta':>8}")
clog("  " + "-" * 62)

for gname in GROUPS:
    dt = avg_intra_group(gname, tok_embs)
    dc = avg_intra_group(gname, ctx_embs)
    short = gname.split(":")[0].strip()
    clog(f"  Intra {short:<28} {dt:>8.4f} {dc:>8.4f} {dc - dt:>+8.4f}")

dt_ab = avg_inter_group("A: Theol. Sacram.", "B: Phil. Naturalis", tok_embs)
dc_ab = avg_inter_group("A: Theol. Sacram.", "B: Phil. Naturalis", ctx_embs)
clog(f"  Inter A <-> B{'':<21} {dt_ab:>8.4f} {dc_ab:>8.4f} {dc_ab - dt_ab:>+8.4f}")

dt_ad = avg_inter_group("A: Theol. Sacram.", "D: Politica (ctrl)", tok_embs)
dc_ad = avg_inter_group("A: Theol. Sacram.", "D: Politica (ctrl)", ctx_embs)
clog(f"  Inter A <-> D (ctrl){'':<14} {dt_ad:>8.4f} {dc_ad:>8.4f} {dc_ad - dt_ad:>+8.4f}")

clog()

# Contextual hypothesis tests
d_mixtio_cons_ctx = dist_pair("mixtio", "consecratio", ctx_embs)
d_mixtio_ctrl_ctx = np.mean([cosine_dist(ctx_embs["mixtio"], ctx_embs[c])
                              for c in GROUPS["D: Politica (ctrl)"]])

clog("--- HYPOTHESIS TESTS (Contextual Embeddings) ---")
clog()
clog(f"  H1: mixtio closer to consecratio than to group D?")
clog(f"      mixtio <-> consecratio:       {d_mixtio_cons_ctx:.4f}")
clog(f"      mixtio <-> avg(group D):      {d_mixtio_ctrl_ctx:.4f}")
clog(f"      Result: {'CONFIRMED' if d_mixtio_cons_ctx < d_mixtio_ctrl_ctx else 'NOT CONFIRMED'}")
clog()

d_sv_ctx = dist_pair("anima sensitiva", "anima vegetativa", ctx_embs)
d_ss_ctx = dist_pair("anima sensitiva", "sensus", ctx_embs)
clog(f"  H2: anima sensitiva closer to anima vegetativa than to sensus?")
clog(f"      anima sensitiva <-> anima vegetativa:  {d_sv_ctx:.4f}")
clog(f"      anima sensitiva <-> sensus:            {d_ss_ctx:.4f}")
clog(f"      Result: {'CONFIRMED (gradient preserved)' if d_sv_ctx < d_ss_ctx else 'NOT CONFIRMED (geometry changed)'}")
clog()

clog("Geometry preservation summary:")
preserved = 0
total_tests = 0
for label, c1, c2 in measurements:
    dt = dist_pair(c1, c2, tok_embs)
    dc = dist_pair(c1, c2, ctx_embs)
    total_tests += 1
    if abs(dc - dt) / max(dt, 0.001) < 0.5:
        preserved += 1
clog(f"  Pairs with <50% relative change: {preserved}/{total_tests}")
clog()

# ── 5. Heatmap (grayscale, academic) ────────────────────────────────

print("Generating heatmap...")

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 7,
    "axes.titlesize": 10,
    "figure.dpi": 300,
})

fig, ax = plt.subplots(figsize=(10, 8.5))

# Group boundaries
group_sizes = [len(v) for v in GROUPS.values()]
boundaries = np.cumsum([0] + group_sizes)

im = ax.imshow(tok_dist_matrix, cmap="Greys", aspect="equal",
               vmin=0, vmax=np.max(tok_dist_matrix))

ax.set_xticks(range(n))
ax.set_xticklabels(all_concepts, rotation=65, ha="right", fontsize=6)
ax.set_yticks(range(n))
ax.set_yticklabels(all_concepts, fontsize=6)

# Group dividers
for b in boundaries[1:-1]:
    ax.axhline(b - 0.5, color="black", linewidth=1.5)
    ax.axvline(b - 0.5, color="black", linewidth=1.5)

# Group labels on right
for i, gname in enumerate(GROUPS):
    mid = (boundaries[i] + boundaries[i + 1]) / 2
    ax.text(n + 0.5, mid, gname, va="center", ha="left", fontsize=7,
            fontweight="bold")

cb = fig.colorbar(im, ax=ax, shrink=0.8, label="Cosine Distance")
ax.set_title("Token Embedding Cosine Distance Matrix — MedievalMind 23M",
             fontweight="bold", pad=12)

fig.tight_layout()
fig.savefig("embedding_heatmap.pdf", bbox_inches="tight")
print("  Saved: embedding_heatmap.pdf")
plt.close()

# ── 6. PCA / t-SNE projection ───────────────────────────────────────

print("Generating projection plots...")

emb_matrix = torch.stack([tok_embs[c] for c in all_concepts]).numpy()

# PCA
pca = PCA(n_components=2)
pca_coords = pca.fit_transform(emb_matrix)

# t-SNE
tsne = TSNE(n_components=2, perplexity=min(8, n - 1), random_state=42,
            init="pca", learning_rate="auto")
tsne_coords = tsne.fit_transform(emb_matrix)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for ax, coords, title in [
    (axes[0], pca_coords, f"PCA (var explained: {pca.explained_variance_ratio_.sum():.1%})"),
    (axes[1], tsne_coords, "t-SNE"),
]:
    for i, c in enumerate(all_concepts):
        g = concept_group[c]
        color = GROUP_COLORS[g]
        marker = ["o", "s", "^", "D"][list(GROUPS.keys()).index(g)]
        ax.scatter(coords[i, 0], coords[i, 1], c=color, marker=marker,
                   s=60, edgecolors="black", linewidths=0.5, zorder=3)
        ax.annotate(c, (coords[i, 0], coords[i, 1]),
                    fontsize=5.5, ha="left", va="bottom",
                    xytext=(4, 3), textcoords="offset points")

    ax.set_title(title, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("Dim 1")
    ax.set_ylabel("Dim 2")

# Legend
from matplotlib.lines import Line2D
legend_elements = []
for i, (gname, _) in enumerate(GROUPS.items()):
    marker = ["o", "s", "^", "D"][i]
    legend_elements.append(
        Line2D([0], [0], marker=marker, color="w",
               markerfacecolor=GROUP_COLORS[gname],
               markeredgecolor="black", markersize=8, label=gname)
    )
axes[1].legend(handles=legend_elements, loc="best", fontsize=7)

fig.suptitle("Embedding Projections — MedievalMind 23M", fontweight="bold", y=1.02)
fig.tight_layout()
fig.savefig("embedding_projection.pdf", bbox_inches="tight")
print("  Saved: embedding_projection.pdf")
plt.close()

# ── 9. Dendrogram ───────────────────────────────────────────────────

print("Generating dendrogram...")

condensed = squareform(tok_dist_matrix, checks=False)
Z = linkage(condensed, method="ward")

fig, ax = plt.subplots(figsize=(12, 6))

# Color function by group
group_idx = {c: list(GROUPS.keys()).index(concept_group[c]) for c in all_concepts}
label_colors = {c: list(GROUP_COLORS.values())[group_idx[c]] for c in all_concepts}

dn = dendrogram(Z, labels=all_concepts, ax=ax, leaf_rotation=55,
                leaf_font_size=7, above_threshold_color="gray")

# Color the leaf labels
xlbls = ax.get_xticklabels()
for lbl in xlbls:
    concept_name = lbl.get_text()
    if concept_name in label_colors:
        lbl.set_color(label_colors[concept_name])
        lbl.set_fontweight("bold")

ax.set_title("Hierarchical Clustering (Ward Linkage) — Token Embeddings",
             fontweight="bold")
ax.set_ylabel("Cosine Distance (Ward)")

# Legend
legend_elements2 = []
for gname in GROUPS:
    legend_elements2.append(
        Line2D([0], [0], color=GROUP_COLORS[gname], lw=3, label=gname)
    )
ax.legend(handles=legend_elements2, loc="upper right", fontsize=7)

fig.tight_layout()
fig.savefig("embedding_dendrogram.pdf", bbox_inches="tight")
print("  Saved: embedding_dendrogram.pdf")
plt.close()

# ── Save results ─────────────────────────────────────────────────────

with open(RESULTS_FILE, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print(f"Saved: {RESULTS_FILE}")

with open(CONTEXTUAL_FILE, "w", encoding="utf-8") as f:
    f.write("\n".join(ctx_lines))
print(f"Saved: {CONTEXTUAL_FILE}")

print("\nDone.")

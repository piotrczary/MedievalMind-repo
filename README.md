# MedievalMind

A 23M-parameter language model trained exclusively on the Latin works of Thomas Aquinas (6.58M words), with comprehensive evaluation benchmarks for epistemic authenticity.

## Papers

**Paper 1:** "Reconstruction vs. Simulation: Two Modes of Epistemic Authenticity in Corpus-Constrained Language Models — A Case Study in Thomistic Scholasticism"

**Paper 2:** (companion paper) — Morphological Composition Test (MCT), Concept Recognition Test (CRT), Dream Test, Ego Analysis

## Repository Structure

```
MedievalMind/
├── corpus/                   Latin extraction pipeline
│   ├── extract_latin.py            Extract Latin from bilingual HTM files
│   ├── prepare_and_train.py        Train/val split + SentencePiece training
│   └── tokenize_to_bin.py          Tokenize to nanoGPT binary format
├── tokenizer/                SentencePiece BPE model (vocab 8000)
│   ├── medieval_latin.model
│   └── medieval_latin.vocab
├── model/                    nanoGPT config and generation
│   ├── train_medievalmind.py         Local 4GB GPU config
│   ├── train_medievalmind_runpod.py  A100 cloud config
│   └── generate_medieval.py          Text generation script
├── evaluation/               All evaluation scripts and results
│   ├── eval_medieval.py              ALR + SRS (6 prompts)
│   ├── ntt_eval.py                   Novelty Transfer Test (3 prompts)
│   ├── ntt_obscure_eval.py           NTT obscure areas (3 prompts)
│   ├── compare_opus_vs_mm.py         Opus baseline comparison
│   ├── perplexity_ranking.py         Hidden word perplexity ranking (10 concepts)
│   ├── perplexity_control.py         Known word control test (10 concepts)
│   ├── concept_reconstruction.py     Concept reconstruction test
│   ├── concept_constrained.py        Concept constrained generation
│   ├── embedding_analysis.py         Embedding space analysis + visualizations
│   ├── ego_analysis.py               Attractor manifold / ego node analysis
│   ├── morphological_composition_test.py  MCT: suffixation, prefixation, composition
│   ├── crt_extended.py               CRT: 30 concepts across 5 categories
│   ├── dream_test.py                 Dream test: BOS-only generation analysis
│   ├── embedding_heatmap.pdf         Cosine similarity heatmap
│   ├── embedding_projection.pdf      2D MDS projection
│   ├── embedding_dendrogram.pdf      Hierarchical clustering
│   └── *_results.txt                 All result files
└── paper/                    Manuscript PDF
```

## Quick Start

### 1. Clone the corpus

```bash
git clone https://github.com/Geremia/AquinasOperaOmnia
```

### 2. Extract Latin text

```bash
python corpus/extract_latin.py
# Output: corpus_latin.txt (6.58M words, 728 files)
```

### 3. Prepare data

```bash
python corpus/prepare_and_train.py
# Output: train.txt, val.txt, medieval_latin.model
python corpus/tokenize_to_bin.py
# Output: train.bin (8.87M tokens), val.bin (974K tokens)
```

### 4. Train model

```bash
git clone https://github.com/karpathy/nanoGPT.git
cp model/train_medievalmind.py nanoGPT/config/
mkdir -p nanoGPT/data/medievalmind
cp train.bin val.bin nanoGPT/data/medievalmind/
cd nanoGPT
python train.py config/train_medievalmind.py
```

For cloud training (A100, ~30 min):
```bash
python train.py config/train_medievalmind_runpod.py
```

### 5. Generate text

```bash
python model/generate_medieval.py "Respondeo dicendum quod"
python model/generate_medieval.py "Utrum Deus sit" --tokens 500 --temperature 0.9
```

### 6. Evaluate

All evaluation scripts are designed to run from the nanoGPT directory with the checkpoint at `out-medievalmind/ckpt.pt` and tokenizer at `medieval_latin.model`.

```bash
# Paper 1 evaluations
python evaluation/eval_medieval.py                    # ALR + SRS
python evaluation/ntt_eval.py                         # NTT standard
python evaluation/ntt_obscure_eval.py                 # NTT obscure
python evaluation/compare_opus_vs_mm.py               # Opus baseline
python evaluation/perplexity_ranking.py               # Hidden word ranking
python evaluation/perplexity_control.py               # Known word control
python evaluation/embedding_analysis.py               # Embedding analysis
python evaluation/concept_reconstruction.py           # Concept reconstruction
python evaluation/concept_constrained.py              # Constrained generation

# Paper 2 evaluations
python evaluation/morphological_composition_test.py   # MCT (A-D)
python evaluation/crt_extended.py                     # CRT (30 concepts)
python evaluation/dream_test.py                       # Dream test
python evaluation/ego_analysis.py                     # Ego analysis
```

## Requirements

```bash
pip install torch sentencepiece beautifulsoup4 numpy lxml scipy scikit-learn matplotlib
```

## Model Architecture

| Parameter | Value |
|-----------|-------|
| Parameters | 22.98M |
| Layers | 6 |
| Heads | 8 |
| Embedding dim | 512 |
| Block size | 1024 |
| Vocab size | 8000 (SentencePiece BPE) |
| Dropout | 0.1 |

## Training

| Parameter | Value |
|-----------|-------|
| Corpus | Thomas Aquinas Opera Omnia (Latin) |
| Words | 6,588,361 |
| Tokens | 8,869,445 (train) + 973,967 (val) |
| Iterations | 20,000 |
| Final train loss | 1.86 |
| Best val loss | 3.34 (step 5500) |
| Training time | ~30 min (A100 80GB) |
| Cost | ~$1.50 USD (RunPod) |

## Results Summary

### Paper 1: Reconstruction vs. Simulation

#### ALR (Anachronism Leak Rate)
- **0 anachronisms** across all evaluation prompts
- Tested: gravitas universalis, inertia, bacteria, evolutio, etc.

#### SRS (Structural Reproduction Score)
- **50% scholastic markers** on neutral prompt ("De natura stellarum errantium")
- Model applies quaestio structure even to non-scholastic topics

#### NTT (Novelty Transfer Test)
- **Caput Aeneum**: Full quaestio structure, Thomistic verdict
- **Speculum**: Full quaestio structure, Thomistic verdict
- **Planta Sensitiva**: Partial structure, doctrinal ambiguity

#### Perplexity Ranking (Hidden Words)
- 10 concepts the model never saw as explicit terms
- Exact match at #1: 1/10 (10%)
- Thomistic equivalent at #1: 4/10
- **Combined (exact + equiv) at #1: 5/10 (50%)** vs 12.5% random baseline

#### Perplexity Ranking (Known Words — Control)
- 10 concepts present in training corpus
- Exact match at #1: 3/10 (30%)
- Top 3: 8/10 (80%)

#### Embedding Analysis
- Semantic neighborhoods verified via cosine similarity
- Hierarchical clustering matches Thomistic category boundaries
- MDS projection shows theology/philosophy separation

#### MedievalMind 23M vs Opus Baseline

| Metric | Opus Baseline | MedievalMind 23M |
|--------|--------------|------------------|
| Avg scholastic markers | 75.0% | 50.0% |
| Avg Thomistic markers | 12.8% | 7.7% |
| Anachronisms | 0 | 0 |
| Full quaestio | 3/3 | 1/3 |
| Thomistic verdicts | 3/3 | 3/3 |
| Doctrinal errors | 0/3 | 0/3 |

### Paper 2: Companion Evaluations

#### MCT (Morphological Composition Test)
Tests morphological knowledge blocked by BPE tokenization:
- **Test A — Suffixation: 95%** (19/20, four suffix types)
- **Test B — Prefixation: 80%** (8/10)
- **Test C — Composition: 20%** (2/10)
- **Test D — Character-level generation: 100%** (5/5)

#### CRT (Concept Recognition Test — Extended)
30 concepts across 5 categories, measuring Thomistic conceptual mapping:
- **Combined accuracy: 43% (13/30)** vs 12.5% random baseline
- **p = 0.000027** (binomial test)
- Best category: Scotist terms (3/5 = 60%)
- Key finding: univocatio entis → model chose analogia (Distincta Thomistica)
- **0% exotic (Greek/Arabic) terms chosen** — model always prefers Latin

#### Dream Test (BOS-only Generation)
10 generations from empty prompt, 200 tokens each:
- **Dominant attractor: esse (27.3%)** — visio = 0 hits
- Domain: 9/10 philosophy, 1/10 theology
- Herfindahl index: 0.1864 (moderate convergence)
- Two attractor types: esse (generative) vs visio (resolution)

#### Ego Analysis
- Top ego nodes: visio, incarnatio, intellectus, beatitudo, consecratio
- Resolution graph shows convergence on small set of core concepts
- Perturbation test: removing top attractors shifts resolution to next-tier Thomistic terms

### Key Finding
Two distinct modes of epistemic fidelity:
- **Reconstruction** (MedievalMind): corpus-constrained, zero anachronisms, structural learning from raw text
- **Simulation** (LLM baseline): knowledge-based, perfect structure, but operates from modern understanding projected backward

## Compute

| Setup | Time | Cost |
|-------|------|------|
| RTX 3050 Ti (4GB, local) | ~10 hours | $0 |
| A100 SXM 80GB (RunPod) | ~30 minutes | ~$1.50 |

## Citation

```bibtex
@article{medievalmind2026,
  title={Reconstruction vs. Simulation: Two Modes of Epistemic Authenticity in Corpus-Constrained Language Models},
  author={[INSERT]},
  year={2026},
  note={A case study in Thomistic scholasticism}
}
```

## License

Code: MIT
Corpus: See [AquinasOperaOmnia](https://github.com/Geremia/AquinasOperaOmnia)

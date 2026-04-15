"""
1) Split corpus_latin.txt into train.txt (90%) / val.txt (10%) by paragraph.
2) Train a SentencePiece BPE tokenizer (vocab_size=8000).
3) Test tokenization on sample Latin words.
"""

import random
import sentencepiece as spm
from pathlib import Path

ROOT = Path(__file__).parent
CORPUS = ROOT / "corpus_latin.txt"
TRAIN = ROOT / "train.txt"
VAL = ROOT / "val.txt"
MODEL_PREFIX = ROOT / "medieval_latin"

SEED = 42
VOCAB_SIZE = 8000

# ── Step 1: Split into train / val ──────────────────────────────────

print("=" * 50)
print("KROK 1: Podział na train / val")
print("=" * 50)

text = CORPUS.read_text(encoding="utf-8")

# Split on double newlines → paragraphs; drop empties and file headers
raw_paragraphs = text.split("\n\n")
paragraphs = []
for p in raw_paragraphs:
    p = p.strip()
    if not p:
        continue
    # Skip file header lines like "### AveMaria.htm ###"
    if p.startswith("###") and p.endswith("###"):
        continue
    paragraphs.append(p)

print(f"  Akapitów łącznie: {len(paragraphs)}")

random.seed(SEED)
random.shuffle(paragraphs)

split_idx = int(len(paragraphs) * 0.9)
train_paras = paragraphs[:split_idx]
val_paras = paragraphs[split_idx:]

TRAIN.write_text("\n\n".join(train_paras), encoding="utf-8")
VAL.write_text("\n\n".join(val_paras), encoding="utf-8")

train_words = sum(len(p.split()) for p in train_paras)
val_words = sum(len(p.split()) for p in val_paras)

print(f"  Train: {len(train_paras)} akapitów, {train_words:,} słów")
print(f"  Val:   {len(val_paras)} akapitów, {val_words:,} słów")
print(f"  Zapisano: train.txt, val.txt\n")

# ── Step 2: Train SentencePiece BPE ─────────────────────────────────

print("=" * 50)
print("KROK 2: Trening tokenizera SentencePiece BPE")
print("=" * 50)

spm.SentencePieceTrainer.train(
    input=str(TRAIN),
    model_prefix=str(MODEL_PREFIX),
    vocab_size=VOCAB_SIZE,
    model_type="bpe",
    character_coverage=0.9999,
    normalization_rule_name="identity",  # preserve Latin diacritics
    shuffle_input_sentence=True,
    num_threads=4,
    max_sentence_length=16384,
)

print(f"  Model zapisany: {MODEL_PREFIX.name}.model")
print(f"  Vocab zapisany: {MODEL_PREFIX.name}.vocab\n")

# ── Step 3: Test tokenization ────────────────────────────────────────

print("=" * 50)
print("KROK 3: Test tokenizacji")
print("=" * 50)

sp = spm.SentencePieceProcessor(model_file=str(MODEL_PREFIX) + ".model")

test_words = [
    "intellectus",
    "transubstantiatio",
    "respondeo",
    "dicendum",
    "quaestio",
    "causa finalis",
]

print(f"  {'Słowo':<25} {'Tokeny':>6}   Podział")
print("  " + "-" * 60)
for word in test_words:
    pieces = sp.encode(word, out_type=str)
    print(f"  {word:<25} {len(pieces):>6}   {' + '.join(pieces)}")

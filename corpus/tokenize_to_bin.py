"""Tokenize train.txt / val.txt with SentencePiece and save as uint16 .bin files."""

import numpy as np
import sentencepiece as spm
from pathlib import Path

ROOT = Path(__file__).parent
sp = spm.SentencePieceProcessor(model_file=str(ROOT / "medieval_latin.model"))

for split in ("train", "val"):
    text = (ROOT / f"{split}.txt").read_text(encoding="utf-8")
    ids = sp.encode(text, out_type=int)
    ids = np.array(ids, dtype=np.uint16)
    out_path = ROOT / f"{split}.bin"
    ids.tofile(out_path)
    print(f"{split}: {len(ids):,} tokens -> {out_path.name} ({out_path.stat().st_size / 1024 / 1024:.1f} MB)")

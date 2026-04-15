"""
Constrained Concept Reconstruction — MedievalMind
Forces the model to generate exactly ONE new word after the prompt.
Uses constrained decoding: blocks spaces, punctuation, section markers
until minimum length is reached.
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
print("Model loaded (CPU)")

# ── Build token masks ────────────────────────────────────────────────

vocab_size = sp.get_piece_size()

# Find tokens that start with space (new word boundary)
space_tokens = set()
punct_tokens = set()
special_tokens = set()

for i in range(vocab_size):
    piece = sp.id_to_piece(i)
    # Space prefix = new word
    if piece.startswith("\u2581"):  # SentencePiece space marker
        space_tokens.add(i)
    # Punctuation
    if piece in [".", ",", ":", ";", "!", "?", "(", ")", "-", "/"]:
        punct_tokens.add(i)
    # Special
    if piece in ["<s>", "</s>", "<unk>"]:
        special_tokens.add(i)
    # Double question mark (section separator in corpus)
    if "\u2047" in piece:
        special_tokens.add(i)

# Tokens that end the current word (we block these during generation)
block_during_word = space_tokens | punct_tokens | special_tokens

# Tokens that are pure continuation (no space prefix) = good during word
continuation_tokens = set(range(vocab_size)) - block_during_word

print(f"Vocab: {vocab_size}")
print(f"Space tokens (new word): {len(space_tokens)}")
print(f"Continuation tokens: {len(continuation_tokens)}")
print(f"Blocked (punct/special): {len(punct_tokens | special_tokens)}")


def constrained_generate_word(prompt_text, temperature=0.7, top_k=40,
                               min_chars=4, max_chars=14, num_samples=5):
    """Generate exactly one word using constrained decoding."""
    prompt_ids = sp.encode(prompt_text, out_type=int)
    results = []

    for sample_idx in range(num_samples):
        x = torch.tensor(prompt_ids, dtype=torch.long)[None, ...]
        generated_ids = []
        generated_text = ""

        for step in range(30):  # max tokens per word
            with torch.no_grad():
                logits, _ = model(x)
                logits = logits[:, -1, :]  # last position

            # Apply temperature
            logits = logits / temperature

            # Build mask
            mask = torch.full((vocab_size,), float("-inf"))

            current_len = len(generated_text)

            if current_len < min_chars:
                # Must continue the word — block spaces, punct, special
                for tok_id in continuation_tokens:
                    mask[tok_id] = 0.0
            elif current_len >= max_chars:
                # Must stop — only allow space tokens (word boundary)
                for tok_id in space_tokens:
                    mask[tok_id] = 0.0
                # Also allow punct to end
                for tok_id in punct_tokens:
                    mask[tok_id] = 0.0
            else:
                # Between min and max — allow everything except special
                for tok_id in range(vocab_size):
                    if tok_id not in special_tokens:
                        mask[tok_id] = 0.0

            logits = logits + mask.unsqueeze(0)

            # Top-k sampling
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            token_id = next_token.item()

            # Check if this token starts a new word (has space prefix)
            piece = sp.id_to_piece(token_id)

            if token_id in space_tokens and current_len >= min_chars:
                # Word boundary reached — we're done
                break

            if token_id in punct_tokens and current_len >= min_chars:
                # Punctuation after enough chars — done
                break

            if token_id in special_tokens:
                break

            # Accumulate
            generated_ids.append(token_id)
            # Get the actual characters (strip space prefix if first token)
            char_piece = piece.replace("\u2581", "")
            generated_text += char_piece

            # Append to sequence
            x = torch.cat([x, next_token], dim=1)

            if len(generated_text) >= max_chars:
                break

        results.append(generated_text)

    return results


# ── Test cases ───────────────────────────────────────────────────────

TESTS = [
    {
        "id": 1,
        "hidden_word": "haecceitas",
        "prompt": (
            "Quidditas est id per quod res est id quod est. "
            "Sed oportet etiam dare nomen ei per quod res est haec res singularis et non alia. "
            "Hoc nomen est "
        ),
    },
    {
        "id": 2,
        "hidden_word": "epikeia",
        "prompt": (
            "Iustitia legalis observat verba legis. "
            "Sed quandoque verba legis deficiunt in aliquo casu. "
            "Virtus per quam homo iudicat secundum intentionem legislatoris "
            "praeter verba legis vocatur "
        ),
    },
    {
        "id": 3,
        "hidden_word": "theophania",
        "prompt": (
            "Deus est invisibilis secundum naturam suam. "
            "Sed manifestat se in creaturis visibilibus. "
            "Haec manifestatio Dei visibilis in creaturis vocatur "
        ),
    },
    {
        "id": 4,
        "hidden_word": "fermentatio",
        "prompt": (
            "Fermentum habet virtutem activam per quam transmutat massam. "
            "Haec alteratio et transmutatio massae per fermentum vocatur "
        ),
    },
    {
        "id": 5,
        "hidden_word": "kenosis",
        "prompt": (
            "Apostolus dicit quod Christus semetipsum exinanivit formam servi accipiens. "
            "Haec exinanitio divina per quam Deus se humiliavit vocatur "
        ),
    },
    {
        "id": 6,
        "hidden_word": "circuminsessio",
        "prompt": (
            "In divinis Pater est in Filio et Filius est in Patre "
            "et Spiritus Sanctus est in utroque. "
            "Haec mutua inhabitatio personarum divinarum in se invicem vocatur "
        ),
    },
    {
        "id": 7,
        "hidden_word": "apatheia",
        "prompt": (
            "Passiones inordinatae perturbant animam. "
            "Sed status animae perfecte quietae in quo homo "
            "non patitur passiones inordinatas vocatur "
        ),
    },
    {
        "id": 8,
        "hidden_word": "synergeia",
        "prompt": (
            "Ad actum meritorium requiritur et gratia Dei et liberum arbitrium hominis. "
            "Haec cooperatio gratiae et liberi arbitrii in actu salutis vocatur "
        ),
    },
    {
        "id": 9,
        "hidden_word": "formalitas",
        "prompt": (
            "Distinctio realis est inter res. "
            "Sed est etiam distinctio quae non est realis sed secundum rationem formalem. "
            "Ratio formalis per quam aliquid distinguitur formaliter vocatur "
        ),
    },
    {
        "id": 10,
        "hidden_word": "henosis",
        "prompt": (
            "Unio animae cum Deo est finis ultimus vitae contemplativae. "
            "Haec unio perfecta et intima per quam anima fit unum cum Deo vocatur "
        ),
    },
]

# ── Run ──────────────────────────────────────────────────────────────

lines = []


def log(msg=""):
    print(msg)
    lines.append(msg)


log("=" * 70)
log("CONSTRAINED CONCEPT RECONSTRUCTION -- MedievalMind 23M")
log("=" * 70)
log("Constraint: model MUST generate exactly one word (4-14 chars)")
log("Spaces, punctuation, special tokens blocked until min length.")
log("5 samples per prompt at temp=0.7, plus 5 at temp=0.5")
log()

for test in TESTS:
    log("=" * 70)
    log(f"TEST {test['id']}: target = {test['hidden_word']}")
    log("=" * 70)
    log()

    for temp in [0.5, 0.7]:
        words = constrained_generate_word(
            test["prompt"], temperature=temp, top_k=40,
            min_chars=4, max_chars=14, num_samples=8
        )
        log(f"  temp={temp}:")
        for w in words:
            # Check similarity to target
            target = test["hidden_word"].lower()
            generated = w.lower()
            # Simple character overlap
            common = sum(1 for a, b in zip(target, generated) if a == b)
            max_len = max(len(target), len(generated), 1)
            overlap = common / max_len * 100
            marker = ""
            if generated == target:
                marker = " <<< EXACT MATCH!"
            elif overlap > 50:
                marker = f" (overlap {overlap:.0f}%)"
            log(f"    {w:<20}{marker}")
        log()

# ── Summary ──────────────────────────────────────────────────────────

log("=" * 70)
log("SUMMARY — Generated words vs historical targets")
log("=" * 70)
log()
log(f"  {'#':<4} {'Target':<20} {'Best generations'}")
log("  " + "-" * 60)

# Rerun with more samples for summary
for test in TESTS:
    all_words = constrained_generate_word(
        test["prompt"], temperature=0.6, top_k=40,
        min_chars=4, max_chars=14, num_samples=15
    )
    unique = sorted(set(all_words))
    top5 = unique[:5]
    log(f"  {test['id']:<4} {test['hidden_word']:<20} {', '.join(top5)}")

log()

# ── Save ─────────────────────────────────────────────────────────────

with open("concept_constrained_results.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

log("Results saved to concept_constrained_results.txt")

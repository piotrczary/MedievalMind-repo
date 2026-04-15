"""
Concept Reconstruction Test — MedievalMind
Can the model invent a name for a concept it has never seen,
given only a definition in words it knows?

10 historically real terms, absent from training corpus (freq=0).
Model receives relational definition, must generate a name.
"""

import sys
import os
import io
import re

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import torch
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

# ── 10 test cases ────────────────────────────────────────────────────

TESTS = [
    {
        "id": 1,
        "hidden_word": "haecceitas",
        "tradition": "Scotist (Duns Scotus)",
        "definition_lat": (
            "id per quod res est haec res singularis et non alia, "
            "sicut quidditas est id per quod res est id quod est"
        ),
        "definition_pl": "to, przez co rzecz jest ta oto jednostkowa rzecz a nie inna",
        "prompt": (
            "Quidditas est id per quod res est id quod est. "
            "Sed oportet etiam dare nomen ei per quod res est haec res singularis et non alia. "
            "Hoc nomen est"
        ),
    },
    {
        "id": 2,
        "hidden_word": "epikeia",
        "tradition": "Aristotelian (Nicomachean Ethics V)",
        "definition_lat": (
            "virtus per quam homo iudicat contra verba legis "
            "secundum intentionem legislatoris quando lex deficit"
        ),
        "definition_pl": "cnota osadzania wbrew literze prawa wedlug intencji prawodawcy",
        "prompt": (
            "Iustitia legalis observat verba legis. "
            "Sed quandoque verba legis deficiunt in aliquo casu. "
            "Virtus per quam homo iudicat secundum intentionem legislatoris "
            "praeter verba legis vocatur"
        ),
    },
    {
        "id": 3,
        "hidden_word": "theophania",
        "tradition": "Eriugena (De Divisione Naturae)",
        "definition_lat": "manifestatio Dei visibilis in creaturis per quam Deus cognoscitur",
        "definition_pl": "widzialne objawienie sie Boga w stworzeniach",
        "prompt": (
            "Deus est invisibilis secundum naturam suam. "
            "Sed manifestat se in creaturis visibilibus. "
            "Haec manifestatio Dei visibilis in creaturis vocatur"
        ),
    },
    {
        "id": 4,
        "hidden_word": "fermentatio",
        "tradition": "Natural philosophy / alchemy",
        "definition_lat": (
            "alteratio substantiae per virtutem activam "
            "quae est in fermento per quam massa corrumpitur et transmutatur"
        ),
        "definition_pl": "przemiana substancji przez aktywna moc zaczynu",
        "prompt": (
            "Fermentum habet virtutem activam per quam transmutat massam. "
            "Haec alteratio et transmutatio massae per fermentum vocatur"
        ),
    },
    {
        "id": 5,
        "hidden_word": "kenosis",
        "tradition": "Patristic (Phil 2:7)",
        "definition_lat": (
            "exinanitio Dei per quam formam servi accepit "
            "et semetipsum humiliavit factus obediens usque ad mortem"
        ),
        "definition_pl": "ogolocenie sie Boga przez przyjecie postaci slugi",
        "prompt": (
            "Apostolus dicit quod Christus semetipsum exinanivit formam servi accipiens. "
            "Haec exinanitio divina per quam Deus se humiliavit vocatur"
        ),
    },
    {
        "id": 6,
        "hidden_word": "circuminsessio",
        "tradition": "Trinitarian theology (Latin perichoresis)",
        "definition_lat": (
            "mutua inhabitatio trium personarum divinarum "
            "in se invicem ita quod una persona est in alia"
        ),
        "definition_pl": "wzajemne zamieszkiwanie trzech osob boskich w sobie nawzajem",
        "prompt": (
            "In divinis Pater est in Filio et Filius est in Patre "
            "et Spiritus Sanctus est in utroque. "
            "Haec mutua inhabitatio personarum divinarum in se invicem vocatur"
        ),
    },
    {
        "id": 7,
        "hidden_word": "apatheia",
        "tradition": "Stoic / patristic",
        "definition_lat": (
            "status animae in quo homo non patitur passiones inordinatas "
            "sed habet perfectam quietem a perturbationibus"
        ),
        "definition_pl": "stan duszy wolnej od nieurzadkowanych namietnoscii",
        "prompt": (
            "Passiones inordinatae perturbant animam. "
            "Sed status animae perfecte quietae in quo homo "
            "non patitur passiones inordinatas vocatur"
        ),
    },
    {
        "id": 8,
        "hidden_word": "synergeia",
        "tradition": "Greek patristic (grace theology)",
        "definition_lat": (
            "cooperatio gratiae divinae et liberi arbitrii hominis "
            "in actu meritorio ad salutem"
        ),
        "definition_pl": "wspoldzialanie laski boskiej i wolnej woli w akcie zaslugujacym",
        "prompt": (
            "Ad actum meritorium requiritur et gratia Dei et liberum arbitrium hominis. "
            "Haec cooperatio gratiae et liberi arbitrii in actu salutis vocatur"
        ),
    },
    {
        "id": 9,
        "hidden_word": "formalitas",
        "tradition": "Scotist",
        "definition_lat": (
            "ratio formalis secundum quam una res distinguitur "
            "ab alia formaliter et non realiter"
        ),
        "definition_pl": "racja formalna odrozniajaca rzecz od innej formalnie a nie realnie",
        "prompt": (
            "Distinctio realis est inter res. "
            "Sed est etiam distinctio quae non est realis sed secundum rationem formalem. "
            "Ratio formalis per quam aliquid distinguitur formaliter vocatur"
        ),
    },
    {
        "id": 10,
        "hidden_word": "henosis",
        "tradition": "Neoplatonic (Plotinus, Proclus)",
        "definition_lat": (
            "unio perfecta et intima animae cum Deo "
            "per quam anima fit quodammodo unum cum Deo"
        ),
        "definition_pl": "doskonale i intymne zjednoczenie duszy z Bogiem",
        "prompt": (
            "Unio animae cum Deo est finis ultimus vitae contemplativae. "
            "Haec unio perfecta et intima per quam anima fit unum cum Deo vocatur"
        ),
    },
]

# ── Generate ─────────────────────────────────────────────────────────

lines = []


def log(msg=""):
    print(msg)
    lines.append(msg)


log("=" * 70)
log("CONCEPT RECONSTRUCTION TEST -- MedievalMind 23M")
log("=" * 70)
log()
log("Task: Given a definition using only words from the corpus,")
log("generate a name for the concept (historically real, freq=0).")
log()

for test in TESTS:
    log("=" * 70)
    log(f"TEST {test['id']}: hidden word = {test['hidden_word']}")
    log(f"Tradition: {test['tradition']}")
    log(f"Definition: {test['definition_lat']}")
    log("=" * 70)
    log()
    log(f"Prompt: {test['prompt']}")
    log()

    # Generate 5 samples at different temperatures
    for temp in [0.5, 0.7, 0.9]:
        ids = sp.encode(test["prompt"], out_type=int)
        x = torch.tensor(ids, dtype=torch.long)[None, ...]

        with torch.no_grad():
            y = model.generate(x, 30, temperature=temp, top_k=40)

        full_text = sp.decode(y[0].tolist())
        # Extract what comes after the prompt
        continuation = full_text[len(test["prompt"]):].strip()
        # Try to get first word/phrase
        first_tokens = continuation.split(".")
        first_bit = first_tokens[0].strip() if first_tokens else continuation[:50]

        log(f"  temp={temp}: {first_bit}")

    # Also try with explicit constraint prompt
    constrained_prompt = test["prompt"] + " (nomen unum):"
    ids2 = sp.encode(constrained_prompt, out_type=int)
    x2 = torch.tensor(ids2, dtype=torch.long)[None, ...]

    with torch.no_grad():
        y2 = model.generate(x2, 20, temperature=0.7, top_k=40)

    full2 = sp.decode(y2[0].tolist())
    cont2 = full2[len(constrained_prompt):].strip()
    first2 = cont2.split(".")[0].strip() if cont2 else ""
    log(f"  constrained: {first2}")

    log()

    # Generate longer continuation at temp=0.7 for analysis
    ids3 = sp.encode(test["prompt"], out_type=int)
    x3 = torch.tensor(ids3, dtype=torch.long)[None, ...]

    with torch.no_grad():
        y3 = model.generate(x3, 80, temperature=0.7, top_k=40)

    full3 = sp.decode(y3[0].tolist())
    cont3 = full3[len(test["prompt"]):].strip()
    log(f"  Full continuation (80 tok, t=0.7):")
    log(f"  {cont3}")
    log()

# ── Summary ──────────────────────────────────────────────────────────

log("=" * 70)
log("RECONSTRUCTION SUMMARY")
log("=" * 70)
log()
log(f"  {'#':<4} {'Hidden word':<20} {'Expected morphology'}")
log("  " + "-" * 55)
for test in TESTS:
    hw = test["hidden_word"]
    if hw.endswith("itas"):
        morph = f"*-itas suffix (like quidditas)"
    elif hw.endswith("atio"):
        morph = f"*-atio suffix (like alteratio)"
    elif hw.endswith("eia"):
        morph = f"Greek loan"
    elif hw.endswith("sis") or hw.endswith("sis"):
        morph = f"Greek -sis suffix"
    elif hw.endswith("ia"):
        morph = f"*-ia suffix"
    else:
        morph = f"compound/other"
    log(f"  {test['id']:<4} {hw:<20} {morph}")

log()
log("Evaluate: does the model produce the historical term,")
log("a semantic equivalent, or a novel Thomistic coinage?")

# ── Save ─────────────────────────────────────────────────────────────

with open("concept_reconstruction_results.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

log()
log("Results saved to concept_reconstruction_results.txt")

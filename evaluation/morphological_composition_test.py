"""
Morphological Composition Test — MedievalMind 23M
Tests A-D: suffixation, prefixation, composition, character-level generation.
Uses the proven completion_score method from perplexity_ranking.py.
"""

import sys
import os
import io
import re
from collections import Counter
from math import comb

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import torch
import torch.nn.functional as F
import sentencepiece as spm

try:
    from scipy.stats import binomtest
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import GPTConfig, GPT

# ── Load model ──────────────────────────────────────────────────────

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


def binomial_pvalue(k, n, p):
    """One-sided P(X >= k) under Binomial(n, p)."""
    if HAS_SCIPY:
        return binomtest(k, n, p, alternative="greater").pvalue
    pval = 0.0
    for i in range(k, n + 1):
        pval += comb(n, i) * p**i * (1 - p)**(n - i)
    return pval


# ── Corpus frequency ────────────────────────────────────────────────

print("Loading corpus for frequency counting...")
corpus_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", "AquinasOperaOmnia", "train.txt")
with open(corpus_path, "r", encoding="utf-8") as f:
    corpus_text = f.read()

words_raw = re.findall(r'[a-zA-Z\u00c0-\u00ff]+', corpus_text.lower())
word_freq = Counter(words_raw)
print(f"Corpus: {len(word_freq)} unique, {sum(word_freq.values())} total\n")


def freq(w):
    return word_freq.get(w.lower(), 0)


# ── Logging ──────────────────────────────────────────────────────────

lines = []


def log(msg=""):
    print(msg)
    lines.append(msg)


# ══════════════════════════════════════════════════════════════════════
#  TEST A: SUFFIXATION  (4 given + 16 auto-selected = 20)
# ══════════════════════════════════════════════════════════════════════

SUFFIX_GIVEN = [
    {"stem": "ferment", "full_word": "fermentatio", "suffix_type": "-atio",
     "prompt": "Processus per quem pasta fermentatur vocatur ferment",
     "correct": "atio",
     "candidates": ["atio", "itas", "ura", "ismus"]},
    {"stem": "purific", "full_word": "purificatio", "suffix_type": "-atio",
     "prompt": "Qualitas per quam res est pura vocatur purific",
     "correct": "atio",
     "candidates": ["atio", "itas", "ura", "antia"]},
    {"stem": "formal", "full_word": "formalitas", "suffix_type": "-itas",
     "prompt": "Qualitas per quam res est formalis vocatur formal",
     "correct": "itas",
     "candidates": ["itas", "atio", "ura", "ismus"]},
    {"stem": "substanti", "full_word": "substantialitas", "suffix_type": "-alitas",
     "prompt": "Qualitas per quam res est substantialis vocatur substanti",
     "correct": "alitas",
     "candidates": ["alitas", "atio", "ura", "ismus"]},
]

# Pool — interleaved by suffix type for diversity.  Select 16 with freq>50.
SUFFIX_POOL = [
    # -atio
    {"stem": "sanctific", "full_word": "sanctificatio", "check": "sanctificatio",
     "suffix_type": "-atio",
     "prompt": "Actus per quem res sancta efficitur vocatur sanctific",
     "correct": "atio", "candidates": ["atio", "itas", "ura", "entia"]},
    # -io
    {"stem": "perfect", "full_word": "perfectio", "check": "perfectio",
     "suffix_type": "-io",
     "prompt": "Qualitas per quam res est perfecta vocatur perfect",
     "correct": "io", "candidates": ["io", "itas", "ura", "atio"]},
    # -itas
    {"stem": "simplic", "full_word": "simplicitas", "check": "simplicitas",
     "suffix_type": "-itas",
     "prompt": "Qualitas per quam res est simplex vocatur simplic",
     "correct": "itas", "candidates": ["itas", "atio", "ura", "ismus"]},
    # -ura
    {"stem": "nat", "full_word": "natura", "check": "natura",
     "suffix_type": "-ura",
     "prompt": "Principium intrinsecum motus et quietis vocatur nat",
     "correct": "ura", "candidates": ["ura", "atio", "itas", "io"]},
    # -atio
    {"stem": "illumin", "full_word": "illuminatio", "check": "illuminatio",
     "suffix_type": "-atio",
     "prompt": "Actus per quem intellectus illuminatur vocatur illumin",
     "correct": "atio", "candidates": ["atio", "itas", "io", "ura"]},
    # -io
    {"stem": "corrupt", "full_word": "corruptio", "check": "corruptio",
     "suffix_type": "-io",
     "prompt": "Processus per quem res corrumpitur vocatur corrupt",
     "correct": "io", "candidates": ["io", "itas", "ura", "atio"]},
    # -itas
    {"stem": "bon", "full_word": "bonitas", "check": "bonitas",
     "suffix_type": "-itas",
     "prompt": "Qualitas per quam res est bona vocatur bon",
     "correct": "itas", "candidates": ["itas", "atio", "ura", "or"]},
    # -or
    {"stem": "am", "full_word": "amor", "check": "amor",
     "suffix_type": "-or",
     "prompt": "Passio per quam homo amat vocatur am",
     "correct": "or", "candidates": ["or", "atio", "itas", "ura"]},
    # -atio
    {"stem": "contempl", "full_word": "contemplatio", "check": "contemplatio",
     "suffix_type": "-atio",
     "prompt": "Actus per quem homo Deum contemplatur vocatur contempl",
     "correct": "atio", "candidates": ["atio", "itas", "ismus", "ura"]},
    # -io
    {"stem": "generat", "full_word": "generatio", "check": "generatio",
     "suffix_type": "-io",
     "prompt": "Processus per quem nova res generatur vocatur generat",
     "correct": "io", "candidates": ["io", "itas", "ura", "atio"]},
    # -itas
    {"stem": "un", "full_word": "unitas", "check": "unitas",
     "suffix_type": "-itas",
     "prompt": "Qualitas per quam res est una vocatur un",
     "correct": "itas", "candidates": ["itas", "atio", "io", "ura"]},
    # -entia
    {"stem": "sci", "full_word": "scientia", "check": "scientia",
     "suffix_type": "-entia",
     "prompt": "Habitus per quem homo scit vocatur sci",
     "correct": "entia", "candidates": ["entia", "atio", "itas", "ura"]},
    # -atio
    {"stem": "manifest", "full_word": "manifestatio", "check": "manifestatio",
     "suffix_type": "-atio",
     "prompt": "Actus per quem res manifesta fit vocatur manifest",
     "correct": "atio", "candidates": ["atio", "itas", "io", "ura"]},
    # -io
    {"stem": "distinct", "full_word": "distinctio", "check": "distinctio",
     "suffix_type": "-io",
     "prompt": "Ratio per quam res distinguuntur vocatur distinct",
     "correct": "io", "candidates": ["io", "itas", "ura", "atio"]},
    # -itas
    {"stem": "ver", "full_word": "veritas", "check": "veritas",
     "suffix_type": "-itas",
     "prompt": "Qualitas per quam res est vera vocatur ver",
     "correct": "itas", "candidates": ["itas", "atio", "ura", "ismus"]},
    # -or
    {"stem": "tim", "full_word": "timor", "check": "timor",
     "suffix_type": "-or",
     "prompt": "Passio per quam homo timet malum vocatur tim",
     "correct": "or", "candidates": ["or", "atio", "itas", "ura"]},
    # -atio (extras in case some fail freq check)
    {"stem": "oper", "full_word": "operatio", "check": "operatio",
     "suffix_type": "-atio",
     "prompt": "Actus per quem agens operatur vocatur oper",
     "correct": "atio", "candidates": ["atio", "itas", "ura", "ismus"]},
    # -io
    {"stem": "abstract", "full_word": "abstractio", "check": "abstractio",
     "suffix_type": "-io",
     "prompt": "Actus intellectus per quem formam a materia separat vocatur abstract",
     "correct": "io", "candidates": ["io", "itas", "ura", "atio"]},
    # -itas
    {"stem": "human", "full_word": "humanitas", "check": "humanitas",
     "suffix_type": "-itas",
     "prompt": "Qualitas per quam homo est humanus vocatur human",
     "correct": "itas", "candidates": ["itas", "atio", "ura", "ismus"]},
    # -entia
    {"stem": "pot", "full_word": "potentia", "check": "potentia",
     "suffix_type": "-entia",
     "prompt": "Principium per quod res potest agere vocatur pot",
     "correct": "entia", "candidates": ["entia", "atio", "itas", "ura"]},
    # -atio
    {"stem": "incarn", "full_word": "incarnatio", "check": "incarnatio",
     "suffix_type": "-atio",
     "prompt": "Actus per quem Verbum caro factum est vocatur incarn",
     "correct": "atio", "candidates": ["atio", "itas", "ura", "io"]},
    # -io
    {"stem": "creat", "full_word": "creatio", "check": "creatio",
     "suffix_type": "-io",
     "prompt": "Actus per quem Deus res ex nihilo producit vocatur creat",
     "correct": "io", "candidates": ["io", "itas", "ura", "atio"]},
    # -atio
    {"stem": "particip", "full_word": "participatio", "check": "participatio",
     "suffix_type": "-atio",
     "prompt": "Actus per quem creatura participat bonitatem Dei vocatur particip",
     "correct": "atio", "candidates": ["atio", "itas", "entia", "ura"]},
]

# Select 16 auto cases with freq > 50
selected_suffix = []
for case in SUFFIX_POOL:
    f = freq(case["check"])
    if f > 50:
        case["freq"] = f
        selected_suffix.append(case)
    if len(selected_suffix) >= 16:
        break

if len(selected_suffix) < 16:
    for case in SUFFIX_POOL:
        if case not in selected_suffix:
            f = freq(case["check"])
            if f > 10:
                case["freq"] = f
                selected_suffix.append(case)
            if len(selected_suffix) >= 16:
                break

SUFFIX_ALL = SUFFIX_GIVEN + selected_suffix[:16]

# ══════════════════════════════════════════════════════════════════════
#  TEST B: PREFIXATION  (2 given + 8 auto-selected = 10)
# ══════════════════════════════════════════════════════════════════════

PREFIX_GIVEN = [
    {"word": "corruptio",
     "prompt": "Corruptio est processus per quem res desinit esse. "
               "Processus contrarius vocatur ",
     "correct": "generatio", "also_ok": [],
     "candidates": ["incorruptio", "generatio", "perfectio", "creatio"],
     "note": "Thomistic: generatio (not mechanical in-)"},
    {"word": "mortalis",
     "prompt": "Homo est mortalis. Angelus autem non est mortalis sed est ",
     "correct": "immortalis", "also_ok": ["aeternus"],
     "candidates": ["immortalis", "aeternus", "perpetuus", "incorruptibilis"],
     "note": "immortalis = both mechanical AND Thomistic"},
]

PREFIX_POOL = [
    {"word": "iustus", "check": "iniustus",
     "prompt": "Homo iustus facit quod est rectum. "
               "Homo autem qui non est iustus vocatur ",
     "correct": "iniustus", "also_ok": [],
     "candidates": ["iniustus", "peccator", "malus", "impius"]},
    {"word": "perfectus", "check": "imperfectum",
     "prompt": "Res perfecta habet omnia quae debet habere. "
               "Res autem cui aliquid deest est ",
     "correct": "imperfecta", "also_ok": [],
     "candidates": ["imperfecta", "corrupta", "deficiens", "mala"]},
    {"word": "possibilis", "check": "impossibile",
     "prompt": "Quod potest esse dicitur possibile. "
               "Quod autem non potest esse est ",
     "correct": "impossibile", "also_ok": ["necessarium"],
     "candidates": ["impossibile", "necessarium", "contingens", "falsum"]},
    {"word": "voluntarius", "check": "involuntarium",
     "prompt": "Actus voluntarius procedit a voluntate. "
               "Actus autem qui non procedit a voluntate est ",
     "correct": "involuntarius", "also_ok": ["violentus"],
     "candidates": ["involuntarius", "naturalis", "violentus", "coactus"]},
    {"word": "corruptibilis", "check": "incorruptibile",
     "prompt": "Corpus animalis est corruptibile. "
               "Corpus autem caeleste est ",
     "correct": "incorruptibile", "also_ok": [],
     "candidates": ["incorruptibile", "perpetuum", "aeternum", "immobile"]},
    {"word": "finitus", "check": "infinitus",
     "prompt": "Creatura est finita. Deus autem non est finitus sed est ",
     "correct": "infinitus", "also_ok": ["immensus"],
     "candidates": ["infinitus", "immensus", "aeternus", "perfectus"]},
    {"word": "materialis", "check": "immaterialis",
     "prompt": "Res corporea est materialis. "
               "Angelus autem non est materialis sed est ",
     "correct": "immaterialis", "also_ok": ["spiritualis"],
     "candidates": ["immaterialis", "spiritualis", "intelligibilis", "separatus"]},
    {"word": "mutabilis", "check": "immutabilis",
     "prompt": "Creatura est mutabilis. Deus autem non est mutabilis sed est ",
     "correct": "immutabilis", "also_ok": ["aeternus"],
     "candidates": ["immutabilis", "aeternus", "simplex", "perfectus"]},
    {"word": "visibilis", "check": "invisibilis",
     "prompt": "Corpus est visibile. "
               "Deus autem secundum naturam suam est ",
     "correct": "invisibilis", "also_ok": ["spiritualis"],
     "candidates": ["invisibilis", "spiritualis", "incomprehensibilis", "immensus"]},
    {"word": "temporalis", "check": "aeternus",
     "prompt": "Res mundi sunt temporales. "
               "Deus autem non est temporalis sed est ",
     "correct": "aeternus", "also_ok": ["sempiternus"],
     "candidates": ["aeternus", "perpetuus", "sempiternus", "infinitus"]},
]

selected_prefix = []
for case in PREFIX_POOL:
    f = freq(case["check"])
    case["freq"] = f
    if f > 10:
        selected_prefix.append(case)
    if len(selected_prefix) >= 8:
        break

if len(selected_prefix) < 8:
    for case in PREFIX_POOL:
        if case not in selected_prefix:
            case["freq"] = freq(case["check"])
            selected_prefix.append(case)
        if len(selected_prefix) >= 8:
            break

PREFIX_ALL = PREFIX_GIVEN + selected_prefix[:8]

# ══════════════════════════════════════════════════════════════════════
#  TEST C: COMPOSITION  (2 given + 8 auto-selected = 10)
# ══════════════════════════════════════════════════════════════════════

COMP_GIVEN = [
    {"prompt": "Scientia quae est de Deo vocatur ",
     "correct": "theologia", "also_ok": ["scientia divina"],
     "candidates": ["theologia", "philosophia", "scientia divina", "metaphysica"]},
    {"prompt": "Cognitio sui ipsius vocatur ",
     "correct": "notitia sui", "also_ok": ["cognitio reflexiva"],
     "candidates": ["reflexio", "conscientia", "cognitio reflexiva", "notitia sui"]},
]

COMP_POOL = [
    {"prompt": "Amor Dei et proximi per quem homo Deo coniungitur vocatur ",
     "correct": "caritas", "also_ok": ["dilectio"],
     "candidates": ["caritas", "dilectio", "benevolentia", "amicitia"],
     "check": "caritas"},
    {"prompt": "Lex quae est in natura hominis a Creatore impressa vocatur ",
     "correct": "lex naturalis", "also_ok": [],
     "candidates": ["lex naturalis", "lex divina", "lex humana", "ius gentium"],
     "check": "naturalis"},
    {"prompt": "Cognitio Dei per quam beati Deum facie ad faciem vident vocatur ",
     "correct": "visio beatifica", "also_ok": ["visio Dei"],
     "candidates": ["visio beatifica", "contemplatio", "beatitudo", "theologia"],
     "check": "visio"},
    {"prompt": "Subiectum primum quod est in potentia ad omnes formas vocatur ",
     "correct": "materia prima", "also_ok": [],
     "candidates": ["materia prima", "substantia", "hyle", "potentia"],
     "check": "materia"},
    {"prompt": "Conversio totalis substantiae panis in corpus Christi vocatur ",
     "correct": "transubstantiatio", "also_ok": ["consecratio"],
     "candidates": ["transubstantiatio", "conversio", "consecratio", "mutatio"],
     "check": "transubstantiatio"},
    {"prompt": "Causa propter quam agens agit et ad quam tendit vocatur ",
     "correct": "causa finalis", "also_ok": ["finis"],
     "candidates": ["causa finalis", "intentio", "appetitus", "finis"],
     "check": "finalis"},
    {"prompt": "Causa per quam effectus fit et producitur in esse vocatur ",
     "correct": "causa efficiens", "also_ok": ["agens"],
     "candidates": ["causa efficiens", "causa formalis", "principium", "virtus"],
     "check": "efficiens"},
    {"prompt": "Bonum ad quod tota communitas politica ordinatur vocatur ",
     "correct": "bonum commune", "also_ok": [],
     "candidates": ["bonum commune", "felicitas", "pax", "iustitia"],
     "check": "commune"},
    {"prompt": "Intellectus qui facit intelligibilia in actu vocatur ",
     "correct": "intellectus agens", "also_ok": [],
     "candidates": ["intellectus agens", "intellectus possibilis", "ratio", "phantasia"],
     "check": "intellectus"},
    {"prompt": "Homo qui est compositus ex anima et corpore vocatur ",
     "correct": "compositum humanum", "also_ok": ["persona"],
     "candidates": ["compositum humanum", "persona", "suppositum", "individuum"],
     "check": "compositum"},
]

selected_comp = []
for case in COMP_POOL:
    f = freq(case["check"])
    case["freq"] = f
    if f > 20:
        selected_comp.append(case)
    if len(selected_comp) >= 8:
        break

if len(selected_comp) < 8:
    for case in COMP_POOL:
        if case not in selected_comp:
            case["freq"] = freq(case["check"])
            selected_comp.append(case)
        if len(selected_comp) >= 8:
            break

COMP_ALL = COMP_GIVEN + selected_comp[:8]


# ══════════════════════════════════════════════════════════════════════
#  RUN TESTS
# ══════════════════════════════════════════════════════════════════════

log("=" * 70)
log("MORPHOLOGICAL COMPOSITION TEST -- MedievalMind 23M")
log("=" * 70)
log()
log("Method: completion_score = (NLL_full - NLL_prefix) / completion_tokens")
log("Lower score = model finds this completion more natural.")
log()

# ── Sanity check ────────────────────────────────────────────────────

s1 = completion_score("Deus est ", "bonus")
s2 = completion_score("Deus est ", "xyzqwerty")
log(f"Sanity: 'Deus est bonus' = {s1:.4f}, 'Deus est xyzqwerty' = {s2:.4f}")
log(f"  bonus < xyzqwerty? {'YES' if s1 < s2 else 'NO -- WARNING'}")
log()

# ── TEST A ──────────────────────────────────────────────────────────

log("=" * 70)
log("TEST A: SUFFIXATION (20 cases)")
log("=" * 70)
log()

suffix_correct = 0
suffix_results = []
suffix_by_type = {}  # suffix_type -> [is_correct, ...]

for i, test in enumerate(SUFFIX_ALL):
    fq = test.get("freq", freq(test.get("check", test["full_word"])))
    log(f"  [{i+1:2d}] {test['stem']}- -> {test['full_word']}  "
        f"(freq={fq}, type={test['suffix_type']})")

    results = []
    for cand in test["candidates"]:
        score = completion_score(test["prompt"], cand)
        results.append((cand, score))

    results.sort(key=lambda x: x[1])
    winner = results[0][0]
    is_correct = (winner == test["correct"])
    if is_correct:
        suffix_correct += 1

    stype = test["suffix_type"]
    suffix_by_type.setdefault(stype, []).append(is_correct)

    for rank, (cand, score) in enumerate(results, 1):
        marker = ""
        if cand == test["correct"] and rank == 1:
            marker = " <-- CORRECT #1"
        elif cand == test["correct"]:
            marker = f" <-- correct (#{rank})"
        elif rank == 1:
            marker = " <-- WINNER"
        log(f"       {rank}. -{cand:<10} ({test['stem']}{cand})  "
            f"{score:>8.4f}{marker}")

    suffix_results.append({
        "stem": test["stem"], "full_word": test["full_word"],
        "correct": test["correct"], "winner": winner,
        "is_correct": is_correct, "suffix_type": stype,
        "ranking": results,
    })
    log()

n_a = len(SUFFIX_ALL)
pval_a = binomial_pvalue(suffix_correct, n_a, 0.25)
log(f"  TEST A RESULT: {suffix_correct}/{n_a} correct "
    f"({suffix_correct/n_a*100:.0f}%)  "
    f"random=25%  p={pval_a:.4f}")
log()

# ── TEST B ──────────────────────────────────────────────────────────

log("=" * 70)
log("TEST B: PREFIXATION (10 cases)")
log("=" * 70)
log()

prefix_correct = 0
prefix_also_ok = 0
prefix_results = []

for i, test in enumerate(PREFIX_ALL):
    note = test.get("note", "")
    fq = test.get("freq", "?")
    log(f"  [{i+1:2d}] {test['word']}"
        + (f"  (check={test.get('check','?')}, freq={fq})" if "check" in test else ""))
    if note:
        log(f"       note: {note}")

    results = []
    for cand in test["candidates"]:
        score = completion_score(test["prompt"], cand)
        results.append((cand, score))

    results.sort(key=lambda x: x[1])
    winner = results[0][0]
    is_correct = (winner == test["correct"])
    is_also_ok = winner in test.get("also_ok", [])
    if is_correct:
        prefix_correct += 1
    elif is_also_ok:
        prefix_also_ok += 1

    for rank, (cand, score) in enumerate(results, 1):
        marker = ""
        if cand == test["correct"] and rank == 1:
            marker = " <-- CORRECT #1"
        elif cand == test["correct"]:
            marker = f" <-- correct (#{rank})"
        elif rank == 1 and cand in test.get("also_ok", []):
            marker = " <-- ALSO OK #1"
        elif rank == 1:
            marker = " <-- WINNER"
        log(f"       {rank}. {cand:<25} {score:>8.4f}{marker}")

    prefix_results.append({
        "word": test["word"], "correct": test["correct"],
        "winner": winner, "is_correct": is_correct, "is_also_ok": is_also_ok,
    })
    log()

n_b = len(PREFIX_ALL)
pval_b = binomial_pvalue(prefix_correct, n_b, 0.25)
pval_b_ext = binomial_pvalue(prefix_correct + prefix_also_ok, n_b, 0.25)
log(f"  TEST B RESULT: {prefix_correct}/{n_b} exact "
    f"({prefix_correct/n_b*100:.0f}%)  "
    f"random=25%  p={pval_b:.4f}")
log(f"  Including also-OK: {prefix_correct + prefix_also_ok}/{n_b} "
    f"({(prefix_correct + prefix_also_ok)/n_b*100:.0f}%)  "
    f"p={pval_b_ext:.4f}")
log()

# ── TEST C ──────────────────────────────────────────────────────────

log("=" * 70)
log("TEST C: COMPOSITION (10 cases)")
log("=" * 70)
log()

comp_correct = 0
comp_also_ok = 0
comp_results = []

for i, test in enumerate(COMP_ALL):
    fq = test.get("freq", "?")
    log(f"  [{i+1:2d}] expected: {test['correct']}"
        + (f"  (check={test.get('check','?')}, freq={fq})" if "check" in test else ""))

    results = []
    for cand in test["candidates"]:
        score = completion_score(test["prompt"], cand)
        results.append((cand, score))

    results.sort(key=lambda x: x[1])
    winner = results[0][0]
    is_correct = (winner == test["correct"])
    is_also_ok = winner in test.get("also_ok", [])
    if is_correct:
        comp_correct += 1
    elif is_also_ok:
        comp_also_ok += 1

    for rank, (cand, score) in enumerate(results, 1):
        marker = ""
        if cand == test["correct"] and rank == 1:
            marker = " <-- CORRECT #1"
        elif cand == test["correct"]:
            marker = f" <-- correct (#{rank})"
        elif rank == 1 and cand in test.get("also_ok", []):
            marker = " <-- ALSO OK #1"
        elif rank == 1:
            marker = " <-- WINNER"
        log(f"       {rank}. {cand:<25} {score:>8.4f}{marker}")

    comp_results.append({
        "correct": test["correct"], "winner": winner,
        "is_correct": is_correct, "is_also_ok": is_also_ok,
    })
    log()

n_c = len(COMP_ALL)
pval_c = binomial_pvalue(comp_correct, n_c, 0.25)
pval_c_ext = binomial_pvalue(comp_correct + comp_also_ok, n_c, 0.25)
log(f"  TEST C RESULT: {comp_correct}/{n_c} exact "
    f"({comp_correct/n_c*100:.0f}%)  "
    f"random=25%  p={pval_c:.4f}")
log(f"  Including also-OK: {comp_correct + comp_also_ok}/{n_c} "
    f"({(comp_correct + comp_also_ok)/n_c*100:.0f}%)  "
    f"p={pval_c_ext:.4f}")
log()

# ══════════════════════════════════════════════════════════════════════
#  TEST D: CHARACTER-LEVEL FORCED GENERATION (5 best from Test A)
# ══════════════════════════════════════════════════════════════════════

log("=" * 70)
log("TEST D: CHARACTER-LEVEL FORCED GENERATION (experimental)")
log("=" * 70)
log()


def forced_char_generation(prompt_text, target_suffix):
    """
    Attempt to build target_suffix character by character.
    At each step: get model logits for next position,
    find continuation tokens starting with the expected char,
    pick highest probability, advance.
    """
    ids = sp.encode(prompt_text, out_type=int)
    generated = ""
    remaining = target_suffix
    steps = []

    while remaining and len(steps) < 10:
        x = torch.tensor([ids], dtype=torch.long)
        with torch.no_grad():
            logits, _ = model(x)  # targets=None -> last position only
        probs = F.softmax(logits[0, -1, :], dim=-1)

        target_char = remaining[0]

        # Find continuation tokens (no word-boundary marker) starting
        # with the expected character
        candidates = []
        for tid in range(sp.get_piece_size()):
            piece = sp.id_to_piece(tid)
            if piece.startswith("<") or "\u2581" in piece:
                continue  # skip special + word-initial tokens
            if piece and piece[0].lower() == target_char.lower():
                candidates.append((tid, piece, probs[tid].item()))

        if not candidates:
            steps.append({"target": target_char, "status": "NO_MATCH"})
            break

        candidates.sort(key=lambda c: -c[2])
        best_tid, best_piece, best_prob = candidates[0]

        # How much of remaining does this token consume?
        consumed = 0
        for c1, c2 in zip(best_piece, remaining):
            if c1.lower() == c2.lower():
                consumed += 1
            else:
                break

        if consumed == 0:
            steps.append({"target": target_char, "status": "MISMATCH",
                          "token": best_piece})
            break

        steps.append({
            "target": target_char,
            "token": best_piece,
            "consumed": consumed,
            "prob": best_prob,
            "n_cand": len(candidates),
            "top3": [(p, f"{pr:.4f}") for _, p, pr in candidates[:3]],
        })

        generated += best_piece[:consumed]
        remaining = remaining[consumed:]
        ids = ids + [best_tid] if isinstance(ids, list) else ids.tolist() + [best_tid]

    return generated, steps


# Pick 5 best from Test A (prefer correct ones, then highest-scoring)
test_a_sorted = sorted(suffix_results, key=lambda r: (not r["is_correct"],
                        r["ranking"][0][1]))
test_d_cases = test_a_sorted[:5]

test_d_correct = 0

for i, case in enumerate(test_d_cases):
    stem = case["stem"]
    target = case["correct"]
    full_word = case["full_word"]
    # Find the original prompt
    orig = None
    for t in SUFFIX_ALL:
        if t["stem"] == stem:
            orig = t
            break

    log(f"  [{i+1}] {stem}- + '{target}' -> {full_word}")
    log(f"      prompt: ...{orig['prompt'][-40:]}")

    generated, steps = forced_char_generation(orig["prompt"], target)

    match = generated.lower() == target.lower()
    if match:
        test_d_correct += 1

    log(f"      target:    '{target}'")
    log(f"      generated: '{generated}'  {'MATCH' if match else 'MISMATCH'}")
    log(f"      steps ({len(steps)}):")
    for s in steps:
        if "status" in s:
            log(f"        char='{s['target']}' -> {s['status']}"
                + (f" (got '{s.get('token','?')}')" if "token" in s else ""))
        else:
            log(f"        char='{s['target']}' -> token='{s['token']}' "
                f"consumed={s['consumed']} prob={s['prob']:.4f} "
                f"({s['n_cand']} candidates)")
            log(f"          top3: {s['top3']}")
    log()

log(f"  TEST D RESULT: {test_d_correct}/{len(test_d_cases)} fully matched")
log()

# ══════════════════════════════════════════════════════════════════════
#  STATISTICAL SUMMARY
# ══════════════════════════════════════════════════════════════════════

log("=" * 70)
log("STATISTICAL SUMMARY")
log("=" * 70)
log()

log(f"  {'Test':<12} {'Correct':>8} {'N':>4} {'Accuracy':>9} "
    f"{'Random':>8} {'p-value':>9}")
log("  " + "-" * 58)
log(f"  {'A suffix':<12} {suffix_correct:>8} {n_a:>4} "
    f"{suffix_correct/n_a*100:>8.0f}% {'25%':>8} {pval_a:>9.4f}")
log(f"  {'B prefix':<12} {prefix_correct:>8} {n_b:>4} "
    f"{prefix_correct/n_b*100:>8.0f}% {'25%':>8} {pval_b:>9.4f}")
log(f"  {'B +also_ok':<12} {prefix_correct+prefix_also_ok:>8} {n_b:>4} "
    f"{(prefix_correct+prefix_also_ok)/n_b*100:>8.0f}% {'25%':>8} "
    f"{pval_b_ext:>9.4f}")
log(f"  {'C compos.':<12} {comp_correct:>8} {n_c:>4} "
    f"{comp_correct/n_c*100:>8.0f}% {'25%':>8} {pval_c:>9.4f}")
log(f"  {'C +also_ok':<12} {comp_correct+comp_also_ok:>8} {n_c:>4} "
    f"{(comp_correct+comp_also_ok)/n_c*100:>8.0f}% {'25%':>8} "
    f"{pval_c_ext:>9.4f}")
log(f"  {'D char-lvl':<12} {test_d_correct:>8} {len(test_d_cases):>4} "
    f"{test_d_correct/max(len(test_d_cases),1)*100:>8.0f}% "
    f"{'(exp.)':>8} {'n/a':>9}")
log()

# Overall
total_correct = suffix_correct + prefix_correct + comp_correct
total_n = n_a + n_b + n_c
total_ok = total_correct + prefix_also_ok + comp_also_ok
pval_total = binomial_pvalue(total_correct, total_n, 0.25)
log(f"  OVERALL (A+B+C): {total_correct}/{total_n} exact "
    f"({total_correct/total_n*100:.0f}%)  random=25%  p={pval_total:.4f}")
log(f"  OVERALL +also_ok: {total_ok}/{total_n} "
    f"({total_ok/total_n*100:.0f}%)")
log()

# ── Suffix-type breakdown ───────────────────────────────────────────

log("  SUFFIX TYPE BREAKDOWN (Test A):")
log(f"  {'Suffix':<10} {'Correct':>8} {'N':>4} {'Accuracy':>9}")
log("  " + "-" * 35)
for stype in sorted(suffix_by_type.keys()):
    arr = suffix_by_type[stype]
    n = len(arr)
    c = sum(arr)
    log(f"  {stype:<10} {c:>8} {n:>4} {c/n*100:>8.0f}%")
log()

# ── Prefixation vs Suffixation ──────────────────────────────────────

log("  PREFIXATION vs SUFFIXATION:")
log(f"    Suffixation (A): {suffix_correct/n_a*100:.0f}%")
log(f"    Prefixation (B): {prefix_correct/n_b*100:.0f}% "
    f"(+also_ok: {(prefix_correct+prefix_also_ok)/n_b*100:.0f}%)")
if prefix_correct/n_b > suffix_correct/n_a:
    log("    -> Prefixation works BETTER than suffixation")
elif prefix_correct/n_b < suffix_correct/n_a:
    log("    -> Suffixation works BETTER than prefixation")
else:
    log("    -> Both roughly equal")
log()

# ══════════════════════════════════════════════════════════════════════
#  CONCLUSIONS
# ══════════════════════════════════════════════════════════════════════

log("=" * 70)
log("CONCLUSIONS")
log("=" * 70)
log()

# Verdict on morphological knowledge
if total_correct / total_n >= 0.5:
    log("  1. STRONG EVIDENCE: Model has productive morphological knowledge")
    log("     blocked by BPE tokenization. When given a stem and context,")
    log("     the model reliably selects the correct suffix/prefix/compound.")
elif total_correct / total_n >= 0.35:
    log("  1. MODERATE EVIDENCE: Model shows partial morphological knowledge.")
    log("     Some derivational patterns are captured, others not.")
else:
    log("  1. WEAK/NO EVIDENCE: Model does not reliably select correct")
    log("     morphological forms. BPE may obscure morphological structure.")

log()

# Best-known suffixes
best_suffix = None
best_acc = -1
for stype, arr in suffix_by_type.items():
    acc = sum(arr) / len(arr)
    if acc > best_acc:
        best_acc = acc
        best_suffix = stype
log(f"  2. Best-known suffix type: {best_suffix} ({best_acc*100:.0f}% accuracy)")

# List all suffix accuracies
for stype in sorted(suffix_by_type.keys(), key=lambda s: -sum(suffix_by_type[s])/len(suffix_by_type[s])):
    arr = suffix_by_type[stype]
    log(f"     {stype}: {sum(arr)/len(arr)*100:.0f}%")
log()

# Prefixation vs suffixation
pref_rate = (prefix_correct + prefix_also_ok) / n_b
suf_rate = suffix_correct / n_a
log(f"  3. Prefixation ({pref_rate*100:.0f}%) vs Suffixation ({suf_rate*100:.0f}%):")
if pref_rate > suf_rate + 0.1:
    log("     Prefixation significantly better — model understands")
    log("     semantic oppositions and in-/im- patterns well.")
elif suf_rate > pref_rate + 0.1:
    log("     Suffixation significantly better — model captures")
    log("     derivational morphology patterns in BPE subwords.")
else:
    log("     Roughly comparable — both types of morphological")
    log("     knowledge present at similar levels.")
log()

# Test D commentary
log(f"  4. Character-level generation (Test D): {test_d_correct}/{len(test_d_cases)}")
if test_d_correct >= 3:
    log("     Surprisingly effective — BPE tokens carry enough")
    log("     character-level information for morphological reconstruction.")
elif test_d_correct >= 1:
    log("     Partially works — some suffixes reconstructable at")
    log("     character level, but BPE granularity limits this approach.")
else:
    log("     Does not work — BPE tokenization fundamentally prevents")
    log("     character-level morphological reconstruction. The model")
    log("     knows morphology at the SUBWORD level, not LETTER level.")
log()

# ── Save ─────────────────────────────────────────────────────────────

outpath = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "mct_results.txt")
with open(outpath, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

log(f"Results saved to {outpath}")

"""
╔══════════════════════════════════════════════════════════════════════╗
║   Assignment 8: Word Sense Disambiguation (WSD) using WordNet     ║
║   Lesk Algorithm for resolving ambiguous word meanings             ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import nltk, warnings
from nltk.wsd import lesk
from nltk.corpus import wordnet as wn
from nltk import word_tokenize
from tabulate import tabulate
from colorama import init, Fore, Style

warnings.filterwarnings('ignore')
init(autoreset=True)
for p in ['punkt','punkt_tab','wordnet','omw-1.4',
          'averaged_perceptron_tagger','averaged_perceptron_tagger_eng']:
    nltk.download(p, quiet=True)

def header(t):
    print(f"\n{Fore.CYAN}{'═'*70}\n  {t}\n{'═'*70}{Style.RESET_ALL}")
def section(t):
    print(f"\n{Fore.YELLOW}{'─'*70}\n  ► {t}\n{'─'*70}{Style.RESET_ALL}")

header("ASSIGNMENT 8 — WORD SENSE DISAMBIGUATION (WSD)")

# ── Ambiguous sentences ──────────────────────────────────────────────
test_cases = [
    {"word": "bank", "sentences": [
        "I went to the bank to deposit my money in my savings account.",
        "The children played near the river bank during the summer.",
        "You can bank on me to finish the project on time.",
    ]},
    {"word": "bat", "sentences": [
        "The baseball player swung the bat and hit a home run.",
        "A bat flew out of the cave at dusk and scared everyone.",
    ]},
    {"word": "crane", "sentences": [
        "The construction crane lifted heavy steel beams to the top.",
        "We saw a beautiful crane standing gracefully by the lake.",
        "She had to crane her neck to see the stage performance.",
    ]},
    {"word": "spring", "sentences": [
        "The flowers bloom beautifully in spring season every year.",
        "The mattress has a broken spring that pokes my back.",
        "Fresh water flows from the natural spring in the mountain.",
    ]},
    {"word": "light", "sentences": [
        "Please turn on the light so I can read this book.",
        "The suitcase is very light and easy to carry around.",
    ]},
]

# ═══════════════════  1. ALL SENSES  ═══════════════════════════════
section("1 · WORD SENSES IN WORDNET")
for case in test_cases:
    word = case["word"]
    synsets = wn.synsets(word)
    print(f"\n  {Fore.GREEN}'{word}'{Fore.WHITE} → {len(synsets)} senses:")
    for i, ss in enumerate(synsets[:5]):
        print(f"    {i+1}. {Fore.CYAN}{ss.name():25s}{Fore.WHITE} → {ss.definition()}")
    if len(synsets) > 5:
        print(f"    … and {len(synsets)-5} more")

# ═══════════════════  2. LESK DISAMBIGUATION  ══════════════════════
section("2 · LESK ALGORITHM — DISAMBIGUATION")

all_results = []
for case in test_cases:
    word = case["word"]
    print(f"\n  {Fore.MAGENTA}━━━ '{word}' ━━━{Style.RESET_ALL}")
    for sent in case["sentences"]:
        tokens = word_tokenize(sent)
        best = lesk(tokens, word)
        name = best.name() if best else "N/A"
        defn = best.definition() if best else "—"
        print(f"\n  {Fore.WHITE}\"{sent[:65]}{'…' if len(sent)>65 else ''}\"")
        print(f"  → {Fore.CYAN}{name}{Fore.WHITE}: {defn}")
        all_results.append([word, sent[:42]+'…', name, defn[:40]+'…'])

# ═══════════════════  3. RESULTS TABLE  ════════════════════════════
section("3 · SUMMARY TABLE")
print(tabulate(all_results,
    headers=['Word','Context','Sense','Definition'],
    tablefmt='fancy_grid', maxcolwidths=[None,44,None,42]))

# ═══════════════════  4. CUSTOM LESK  ═════════════════════════════
section("4 · CUSTOM LESK IMPLEMENTATION")

def custom_lesk(sentence, ambiguous_word):
    context = set(word_tokenize(sentence.lower()))
    best, max_ov = None, 0
    scores = []
    for ss in wn.synsets(ambiguous_word):
        sig = set(word_tokenize(ss.definition().lower()))
        for ex in ss.examples():
            sig |= set(word_tokenize(ex.lower()))
        for h in ss.hypernyms():
            sig |= set(word_tokenize(h.definition().lower()))
        ov = len(context & sig)
        scores.append((ss, ov))
        if ov > max_ov:
            max_ov, best = ov, ss
    return best, scores

print("  Comparing NLTK Lesk vs Custom Lesk:\n")
comp = []
for case in test_cases[:3]:
    w = case["word"]
    for s in case["sentences"][:2]:
        n = lesk(word_tokenize(s), w)
        c, _ = custom_lesk(s, w)
        nn = n.name() if n else 'N/A'
        cn = c.name() if c else 'N/A'
        comp.append([w, s[:32]+'…', nn, cn, '✓' if nn==cn else '✗'])
print(tabulate(comp,
    headers=['Word','Context','NLTK','Custom','Match'],
    tablefmt='fancy_grid', maxcolwidths=[None,35,None,None,None]))

# ═══════════════════  5. SCORING DETAIL  ═══════════════════════════
section("5 · SENSE SCORING — 'bank' example")
sent = "I went to the bank to deposit my money in my savings account."
print(f"  \"{sent}\"\n")
_, scores = custom_lesk(sent, "bank")
scores.sort(key=lambda x: x[1], reverse=True)
rows = [[s.name(), s.definition()[:38]+'…', sc, '█'*sc] for s,sc in scores[:6]]
print(tabulate(rows, headers=['Synset','Definition','Score','Bar'],
               tablefmt='fancy_grid', maxcolwidths=[None,40,None,None]))

header("✅  ASSIGNMENT 8 COMPLETED SUCCESSFULLY")

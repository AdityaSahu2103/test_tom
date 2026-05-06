"""
╔══════════════════════════════════════════════════════════════════════╗
║   Assignment 5: WordNet Semantic Relationships                    ║
║   Synonymy, Antonymy, Hypernymy + Similarity Measures             ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import nltk, warnings
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from tabulate import tabulate
from colorama import init, Fore, Style

warnings.filterwarnings('ignore')
init(autoreset=True)
for p in ['wordnet', 'omw-1.4']:
    nltk.download(p, quiet=True)

from nltk.corpus import wordnet as wn

def header(t):
    print(f"\n{Fore.CYAN}{'═'*70}\n  {t}\n{'═'*70}{Style.RESET_ALL}")
def section(t):
    print(f"\n{Fore.YELLOW}{'─'*70}\n  ► {t}\n{'─'*70}{Style.RESET_ALL}")

header("ASSIGNMENT 5 — WORDNET SEMANTIC RELATIONSHIPS")

# ── Words to explore ─────────────────────────────────────────────────
explore_words = ['good', 'dog', 'car', 'happy', 'bank', 'run', 'tree', 'fast']

# ═══════════════════  1. SYNSETS  ═══════════════════════════════════
section("1 · SYNSETS (Word Senses)")
for word in explore_words[:5]:
    synsets = wn.synsets(word)
    print(f"\n  {Fore.GREEN}'{word}'{Fore.WHITE} has {len(synsets)} synsets:")
    for ss in synsets[:4]:
        print(f"    • {ss.name():30s} → {ss.definition()}")
    if len(synsets) > 4:
        print(f"    … and {len(synsets)-4} more")

# ═══════════════════  2. SYNONYMY  ══════════════════════════════════
section("2 · SYNONYMY (Synonyms)")
rows = []
for word in explore_words:
    synonyms = set()
    for ss in wn.synsets(word):
        for lemma in ss.lemmas():
            if lemma.name().lower() != word.lower():
                synonyms.add(lemma.name().replace('_', ' '))
    rows.append([word, len(synonyms), ', '.join(list(synonyms)[:8])
                 + ('…' if len(synonyms) > 8 else '')])
print(tabulate(rows, headers=['Word','#Synonyms','Synonyms'],
               tablefmt='fancy_grid', maxcolwidths=[None,None,50]))

# ═══════════════════  3. ANTONYMY  ══════════════════════════════════
section("3 · ANTONYMY (Antonyms)")
antonym_words = ['good','happy','fast','big','hot','rich','love',
                 'beautiful','increase','strong']
rows = []
for word in antonym_words:
    antonyms = set()
    for ss in wn.synsets(word):
        for lemma in ss.lemmas():
            for ant in lemma.antonyms():
                antonyms.add(ant.name().replace('_', ' '))
    rows.append([word, ', '.join(antonyms) if antonyms else '(none found)'])
print(tabulate(rows, headers=['Word','Antonyms'], tablefmt='fancy_grid'))

# ═══════════════════  4. HYPERNYMY  ════════════════════════════════
section("4 · HYPERNYMY (Is-a / More General)")
hyper_words = ['dog', 'car', 'rose', 'python', 'laptop']
rows = []
for word in hyper_words:
    ss = wn.synsets(word)[0]
    hypernyms = ss.hypernyms()
    chain = [ss.name()]
    current = ss
    for _ in range(4):
        h = current.hypernyms()
        if not h: break
        current = h[0]
        chain.append(current.name())
    rows.append([word, ss.name(), ' → '.join(chain)])
print(tabulate(rows, headers=['Word','Synset','Hypernym Chain'],
               tablefmt='fancy_grid', maxcolwidths=[None,None,50]))

# ═══════════════════  5. HYPONYMY  ══════════════════════════════════
section("5 · HYPONYMY (Is-a / More Specific)")
for word in ['animal', 'vehicle', 'fruit']:
    ss = wn.synsets(word)[0]
    hypos = [h.name().split('.')[0].replace('_',' ') for h in ss.hyponyms()[:8]]
    print(f"  {Fore.GREEN}{word}{Fore.WHITE} ({ss.name()}) → {', '.join(hypos)}"
          f"{'…' if len(ss.hyponyms())>8 else ''}")

# ═══════════════════  6. MERONYMY & HOLONYMY  ══════════════════════
section("6 · MERONYMY (Part-of) & HOLONYMY (Has-part)")
mero_words = ['tree', 'car', 'body']
rows = []
for word in mero_words:
    ss = wn.synsets(word)[0]
    parts = [m.name().split('.')[0].replace('_',' ')
             for m in ss.part_meronyms()[:5]]
    wholes = [h.name().split('.')[0].replace('_',' ')
              for h in ss.part_holonyms()[:5]]
    rows.append([word, ', '.join(parts) or '—', ', '.join(wholes) or '—'])
print(tabulate(rows, headers=['Word','Part Meronyms (parts)','Part Holonyms (whole)'],
               tablefmt='fancy_grid'))

# ═══════════════════  7. SIMILARITY MEASURES  ══════════════════════
section("7 · SIMILARITY MEASURES")
word_pairs = [
    ('dog','cat'), ('car','automobile'), ('good','evil'),
    ('king','queen'), ('happy','sad'), ('computer','keyboard'),
    ('ship','boat'), ('tree','flower')
]
rows = []
for w1, w2 in word_pairs:
    s1 = wn.synsets(w1)[0] if wn.synsets(w1) else None
    s2 = wn.synsets(w2)[0] if wn.synsets(w2) else None
    if s1 and s2:
        path = s1.path_similarity(s2)
        wup  = s1.wup_similarity(s2)
        try:
            lch = s1.lch_similarity(s2)
        except Exception:
            lch = None
        rows.append([f"{w1} ↔ {w2}",
                     f"{path:.4f}" if path else '—',
                     f"{wup:.4f}" if wup else '—',
                     f"{lch:.4f}" if lch else '—'])
print(tabulate(rows,
    headers=['Word Pair','Path Sim','Wu-Palmer','LCH'],
    tablefmt='fancy_grid'))

# ═══════════════════  8. VISUALIZATION  ════════════════════════════
section("8 · SEMANTIC HIERARCHY VISUALIZATION")

def plot_hierarchy(word, depth=3):
    """Plot hypernym hierarchy tree."""
    ss = wn.synsets(word)[0]
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xlim(-1, 10); ax.set_ylim(-0.5, depth+0.5)
    ax.set_title(f"Hypernym Hierarchy: '{word}'", fontsize=14, fontweight='bold')
    ax.axis('off')

    # Build chain
    chain = [ss]
    current = ss
    for _ in range(depth):
        h = current.hypernyms()
        if not h: break
        current = h[0]
        chain.append(current)

    # Draw
    colors_list = ['#FF6B6B','#4ECDC4','#45B7D1','#96CEB4','#FFEAA7']
    for i, s in enumerate(chain):
        y = depth - i
        label = s.name().split('.')[0].replace('_', ' ')
        color = colors_list[i % len(colors_list)]
        rect = mpatches.FancyBboxPatch((3, y-0.15), 4, 0.3,
                    boxstyle="round,pad=0.1", facecolor=color,
                    edgecolor='white', linewidth=2)
        ax.add_patch(rect)
        ax.text(5, y, f"{label}\n({s.name()})", ha='center', va='center',
                fontsize=10, fontweight='bold')
        if i > 0:
            ax.annotate('', xy=(5, y+0.15), xytext=(5, y+0.7),
                        arrowprops=dict(arrowstyle='->', color='gray', lw=2))

    # Add hyponyms at bottom
    hypos = ss.hyponyms()[:4]
    for j, h in enumerate(hypos):
        x_pos = 1 + j * 2.2
        label = h.name().split('.')[0].replace('_', ' ')
        rect = mpatches.FancyBboxPatch((x_pos-0.8, -0.4), 1.8, 0.3,
                    boxstyle="round,pad=0.1", facecolor='#DDA0DD',
                    edgecolor='white', linewidth=2)
        ax.add_patch(rect)
        ax.text(x_pos+0.1, -0.25, label, ha='center', va='center', fontsize=8)
        ax.annotate('', xy=(x_pos+0.1, -0.1), xytext=(5, 0.7),
                    arrowprops=dict(arrowstyle='->', color='lightgray', lw=1.5))

    return fig

for word in ['dog', 'car']:
    fig = plot_hierarchy(word, depth=4)
    fname = f'assignment5_hierarchy_{word}.png'
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    print(f"  {Fore.GREEN}✅ Saved → {fname}")
    plt.show()

header("✅  ASSIGNMENT 5 COMPLETED SUCCESSFULLY")

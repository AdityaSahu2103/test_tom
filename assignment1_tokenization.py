"""
╔══════════════════════════════════════════════════════════════════════╗
║   Assignment 1: Tokenization, Stemming & Lemmatization             ║
║   Tokenizers: Whitespace, Punctuation, Treebank, Tweet, MWE       ║
║   Stemmers : Porter, Snowball  |  Lemmatizer: WordNet             ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import nltk, warnings, numpy as np, matplotlib.pyplot as plt
from tabulate import tabulate
from colorama import init, Fore, Style

warnings.filterwarnings('ignore')
init(autoreset=True)

# ── NLTK Downloads ───────────────────────────────────────────────────
for p in ['punkt','punkt_tab','wordnet','omw-1.4',
          'averaged_perceptron_tagger','averaged_perceptron_tagger_eng']:
    nltk.download(p, quiet=True)

from nltk.tokenize import (WhitespaceTokenizer, RegexpTokenizer,
    TreebankWordTokenizer, TweetTokenizer, MWETokenizer)
from nltk.stem import PorterStemmer, SnowballStemmer, WordNetLemmatizer
from nltk import pos_tag
from nltk.corpus import wordnet

# ── Helpers ──────────────────────────────────────────────────────────
def header(t):
    print(f"\n{Fore.CYAN}{'═'*70}\n  {t}\n{'═'*70}{Style.RESET_ALL}")

def section(t):
    print(f"\n{Fore.YELLOW}{'─'*70}\n  ► {t}\n{'─'*70}{Style.RESET_ALL}")

def wn_pos(tag):
    return {'J': wordnet.ADJ, 'V': wordnet.VERB,
            'N': wordnet.NOUN, 'R': wordnet.ADV}.get(tag[0], wordnet.NOUN)

# ── Sample Texts ─────────────────────────────────────────────────────
texts = [
    "Natural Language Processing (NLP) is a sub-field of AI. It's amazing! #NLP @OpenAI",
    "Dr. Smith earned $10.5M in 2023 — can't believe it's true! https://example.com",
    "The New York Stock Exchange is located in New York City. I'll be there!"
]

# ── Tokenizers ───────────────────────────────────────────────────────
ws   = WhitespaceTokenizer()
punc = RegexpTokenizer(r'\w+')
tb   = TreebankWordTokenizer()
tw   = TweetTokenizer(preserve_case=False, strip_handles=True, reduce_len=True)
mwe  = MWETokenizer([('New','York'),('Stock','Exchange'),
                      ('Natural','Language','Processing')])

tokenizers = {
    'Whitespace':  ws.tokenize,
    'Punctuation': punc.tokenize,
    'Treebank':    tb.tokenize,
    'Tweet':       tw.tokenize,
    'MWE':         lambda t: mwe.tokenize(t.split())
}

header("ASSIGNMENT 1 — TOKENIZATION, STEMMING & LEMMATIZATION")

# ═══════════════════  1. TOKENIZATION  ═══════════════════════════════
section("1 · TOKENIZATION TECHNIQUES")

all_counts = []
for i, text in enumerate(texts):
    print(f"\n{Fore.GREEN}📝 Text {i+1}:{Fore.WHITE} \"{text}\"")
    rows = []
    counts = []
    for name, fn in tokenizers.items():
        toks = fn(text)
        counts.append(len(toks))
        display = ' │ '.join(toks[:8]) + (' …' if len(toks) > 8 else '')
        rows.append([name, len(toks), display])
    all_counts.append(counts)
    print(tabulate(rows, headers=['Tokenizer','#Tokens','Tokens'],
                   tablefmt='fancy_grid', maxcolwidths=[None,None,50]))

# ── Chart ────────────────────────────────────────────────────────────
section("📊 Tokenization Comparison Chart")
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
colors = ['#FF6B6B','#4ECDC4','#45B7D1','#96CEB4','#FFEAA7']
for i in range(3):
    axes[i].bar(list(tokenizers.keys()), all_counts[i], color=colors)
    axes[i].set_title(f'Text {i+1}', fontweight='bold')
    axes[i].set_ylabel('Token Count')
    axes[i].tick_params(axis='x', rotation=45)
plt.suptitle('Token Count Comparison Across Tokenizers',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('assignment1_tokenization.png', dpi=150, bbox_inches='tight')
print(f"{Fore.GREEN}✅ Chart saved → assignment1_tokenization.png")
plt.show()

# ═══════════════════  2. STEMMING  ═══════════════════════════════════
section("2 · STEMMING — Porter vs Snowball")
porter = PorterStemmer()
snowball = SnowballStemmer('english')

words = ['running','flies','happily','better','studies','studying',
         'processing','connection','generalization','caresses','ponies']
rows = [[w, porter.stem(w), snowball.stem(w),
         '✓' if porter.stem(w)==snowball.stem(w) else '✗'] for w in words]
print(tabulate(rows, headers=['Original','Porter','Snowball','Match?'],
               tablefmt='fancy_grid'))

# ═══════════════════  3. LEMMATIZATION  ══════════════════════════════
section("3 · LEMMATIZATION — WordNet (POS-aware)")
lem = WordNetLemmatizer()

lem_words = ['running','flies','better','geese','was','mice',
             'children','happier','going','corpora','wolves','feet','women']
rows = []
for w in lem_words:
    tag = pos_tag([w])[0][1]
    rows.append([w, tag, lem.lemmatize(w), lem.lemmatize(w, wn_pos(tag))])
print(tabulate(rows,
    headers=['Original','POS','Lemma (default)','Lemma (POS-aware)'],
    tablefmt='fancy_grid'))

# ═══════════════════  4. COMPARISON  ════════════════════════════════
section("4 · STEMMING vs LEMMATIZATION COMPARISON")
cmp_words = ['running','flies','better','studies','geese',
             'happily','processing','wolves','children','corpora']
rows = []
for w in cmp_words:
    tag = pos_tag([w])[0][1]
    rows.append([w, porter.stem(w), snowball.stem(w),
                 lem.lemmatize(w, wn_pos(tag))])
print(tabulate(rows, headers=['Original','Porter','Snowball','Lemma'],
               tablefmt='fancy_grid'))

fig, ax = plt.subplots(figsize=(14, 6))
x = np.arange(len(cmp_words)); wd = 0.25
ax.bar(x-wd, [len(porter.stem(w)) for w in cmp_words], wd,
       label='Porter', color='#FF6B6B')
ax.bar(x,    [len(snowball.stem(w)) for w in cmp_words], wd,
       label='Snowball', color='#4ECDC4')
ax.bar(x+wd, [len(lem.lemmatize(w, wn_pos(pos_tag([w])[0][1])))
               for w in cmp_words], wd, label='Lemma', color='#45B7D1')
ax.set_xticks(x); ax.set_xticklabels(cmp_words, rotation=45, ha='right')
ax.set_ylabel('Output Length (chars)'); ax.legend()
ax.set_title('Stemming vs Lemmatization — Output Length', fontweight='bold')
plt.tight_layout()
plt.savefig('assignment1_stem_vs_lemma.png', dpi=150, bbox_inches='tight')
print(f"{Fore.GREEN}✅ Chart saved → assignment1_stem_vs_lemma.png")
plt.show()

header("✅  ASSIGNMENT 1 COMPLETED SUCCESSFULLY")

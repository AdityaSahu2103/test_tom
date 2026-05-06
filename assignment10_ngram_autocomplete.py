"""
╔══════════════════════════════════════════════════════════════════════╗
║   Assignment 10: N-gram Autocomplete Algorithm                    ║
║   Unigram, Bigram, Trigram models with Laplace Smoothing          ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import nltk, warnings, re, math
import numpy as np, matplotlib.pyplot as plt
from collections import defaultdict, Counter
from tabulate import tabulate
from colorama import init, Fore, Style

warnings.filterwarnings('ignore')
init(autoreset=True)
for p in ['punkt','punkt_tab','gutenberg','brown']:
    nltk.download(p, quiet=True)

from nltk.corpus import brown
from nltk import word_tokenize

def header(t):
    print(f"\n{Fore.CYAN}{'═'*70}\n  {t}\n{'═'*70}{Style.RESET_ALL}")
def section(t):
    print(f"\n{Fore.YELLOW}{'─'*70}\n  ► {t}\n{'─'*70}{Style.RESET_ALL}")

header("ASSIGNMENT 10 — N-GRAM AUTOCOMPLETE")

# ═══════════════════  1. CORPUS  ═══════════════════════════════════
section("1 · CORPUS PREPARATION (Brown Corpus — News)")

# Use a subset of Brown corpus (news category)
raw_sents = brown.sents(categories='news')[:500]
sentences = []
for sent in raw_sents:
    tokens = [w.lower() for w in sent if re.match(r'^[a-z]+$', w.lower())]
    if len(tokens) > 2:
        sentences.append(['<s>'] + tokens + ['</s>'])

all_tokens = [t for s in sentences for t in s if t not in ('<s>','</s>')]
vocab = set(all_tokens)

print(f"  Sentences: {len(sentences)}")
print(f"  Total tokens: {len(all_tokens)}")
print(f"  Vocabulary size: {len(vocab)}")
print(f"  Sample: {' '.join(sentences[0][1:-1][:12])}…")

# ═══════════════════  2. N-GRAM MODELS  ════════════════════════════
section("2 · BUILDING N-GRAM MODELS")

class NgramModel:
    def __init__(self, n, sentences, vocab):
        self.n = n
        self.vocab_size = len(vocab)
        self.counts = defaultdict(Counter)
        self.context_counts = Counter()
        self._build(sentences)

    def _build(self, sentences):
        for sent in sentences:
            for i in range(len(sent) - self.n + 1):
                ngram = tuple(sent[i:i+self.n])
                context = ngram[:-1]
                word = ngram[-1]
                self.counts[context][word] += 1
                self.context_counts[context] += 1

    def prob(self, word, context):
        """P(word | context) with Laplace smoothing."""
        context = tuple(context)
        count = self.counts[context][word]
        total = self.context_counts[context]
        return (count + 1) / (total + self.vocab_size)

    def predict(self, context, top_k=5):
        """Predict top-k next words given context."""
        context = tuple(context[-self.n+1:]) if self.n > 1 else ()
        candidates = {}
        # Score all words seen in this context + some common ones
        all_words = set(self.counts[context].keys()) | set(list(vocab)[:100])
        for word in all_words:
            if word not in ('<s>', '</s>'):
                candidates[word] = self.prob(word, context)
        ranked = sorted(candidates.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    def perplexity(self, test_sentences):
        """Calculate perplexity on test data."""
        log_prob = 0
        N = 0
        for sent in test_sentences:
            for i in range(self.n - 1, len(sent)):
                context = tuple(sent[max(0, i-self.n+1):i])
                word = sent[i]
                p = self.prob(word, context)
                log_prob += math.log2(p) if p > 0 else -100
                N += 1
        return 2 ** (-log_prob / N) if N > 0 else float('inf')

# Split data
train_sents = sentences[:400]
test_sents = sentences[400:]

# Build models
unigram = NgramModel(1, train_sents, vocab)
bigram  = NgramModel(2, train_sents, vocab)
trigram = NgramModel(3, train_sents, vocab)

models = {'Unigram': unigram, 'Bigram': bigram, 'Trigram': trigram}

for name, model in models.items():
    n_contexts = len(model.counts)
    print(f"  {Fore.GREEN}{name:8s}{Fore.WHITE}: {n_contexts:>6} unique contexts")

# ═══════════════════  3. TOP N-GRAMS  ═════════════════════════════
section("3 · MOST FREQUENT N-GRAMS")

for name, model in models.items():
    print(f"\n  {Fore.GREEN}▸ Top {name}s:{Style.RESET_ALL}")
    all_ngrams = []
    for ctx, words in model.counts.items():
        for word, count in words.items():
            ngram_str = ' '.join(list(ctx) + [word])
            ngram_str = ngram_str.replace('<s> ', '').replace(' </s>', '')
            if ngram_str.strip():
                all_ngrams.append((ngram_str, count))
    all_ngrams.sort(key=lambda x: x[1], reverse=True)
    rows = [[ng, c, '█'*min(c//2,25)] for ng, c in all_ngrams[:10]]
    print(tabulate(rows, headers=['N-gram','Count','Frequency'],
                   tablefmt='fancy_grid'))

# ═══════════════════  4. AUTOCOMPLETE  ═════════════════════════════
section("4 · AUTOCOMPLETE PREDICTIONS")

test_prefixes = [
    ["the"],
    ["the", "president"],
    ["united", "states"],
    ["he", "said"],
    ["new", "york"],
    ["last"],
    ["in", "the"],
    ["it", "was"],
]

for prefix in test_prefixes:
    print(f"\n  {Fore.GREEN}Prefix: \"{' '.join(prefix)}\"{Style.RESET_ALL}")
    rows = []
    for name, model in [('Bigram', bigram), ('Trigram', trigram)]:
        preds = model.predict(prefix, top_k=5)
        if preds:
            suggestions = ', '.join([f"{w}({p:.3f})" for w, p in preds[:5]])
        else:
            suggestions = '(no predictions)'
        rows.append([name, suggestions])
    print(tabulate(rows, headers=['Model','Top Predictions (probability)'],
                   tablefmt='fancy_grid', maxcolwidths=[None,55]))

# ═══════════════════  5. PERPLEXITY  ═══════════════════════════════
section("5 · PERPLEXITY EVALUATION")

perp_results = []
for name, model in models.items():
    pp = model.perplexity(test_sents)
    perp_results.append([name, f"{pp:.2f}",
                         '★'*max(1, 5-int(pp/500))])

print(tabulate(perp_results,
    headers=['Model','Perplexity','Quality'],
    tablefmt='fancy_grid'))
print(f"\n  {Fore.WHITE}(Lower perplexity = better prediction)")

# ═══════════════════  6. VISUALIZATION  ════════════════════════════
section("6 · VISUALIZATIONS")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
colors = ['#FF6B6B','#4ECDC4','#45B7D1','#96CEB4','#FFEAA7',
          '#DDA0DD','#F7DC6F','#82E0AA','#AED6F1','#F1948A']

for idx, (name, model) in enumerate(models.items()):
    all_ng = []
    for ctx, words in model.counts.items():
        for word, count in words.items():
            s = ' '.join(list(ctx)+[word]).replace('<s> ','').replace(' </s>','')
            if s.strip():
                all_ng.append((s, count))
    all_ng.sort(key=lambda x: x[1], reverse=True)
    top = all_ng[:10]
    if top:
        names_list, counts_list = zip(*top)
        names_list = [n[:15] for n in names_list]
        axes[idx].barh(list(reversed(names_list)),
                       list(reversed(counts_list)),
                       color=colors[:len(top)])
        axes[idx].set_title(f'Top {name}s', fontweight='bold')
        axes[idx].set_xlabel('Frequency')

plt.suptitle('N-gram Frequency Analysis', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('assignment10_ngram_analysis.png', dpi=150, bbox_inches='tight')
print(f"  {Fore.GREEN}✅ Saved → assignment10_ngram_analysis.png")
plt.show()

# ═══════════════════  7. INTERACTIVE DEMO  ═════════════════════════
section("7 · INTERACTIVE AUTOCOMPLETE DEMO")
print(f"  {Fore.WHITE}Type a word or phrase to get autocomplete suggestions.")
print(f"  Type 'quit' to exit.\n")

while True:
    try:
        user_input = input(f"  {Fore.GREEN}Enter prefix > {Fore.WHITE}").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if user_input.lower() in ('quit', 'exit', 'q'):
        break
    if not user_input:
        continue

    words = user_input.lower().split()
    print(f"\n  {Fore.CYAN}Suggestions:{Style.RESET_ALL}")
    for name, model in [('Bigram', bigram), ('Trigram', trigram)]:
        preds = model.predict(words, top_k=5)
        if preds:
            sugs = ' | '.join([f"{w} ({p:.3f})" for w, p in preds])
            print(f"    {name:8s}: {sugs}")
        else:
            print(f"    {name:8s}: (no suggestions)")
    print()

header("✅  ASSIGNMENT 10 COMPLETED SUCCESSFULLY")

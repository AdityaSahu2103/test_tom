"""
╔══════════════════════════════════════════════════════════════════════╗
║   Assignment 7: Text Preprocessing & POS Tagging with NLTK        ║
║   Tokenization, Cleaning, Stopwords, POS Tags, Frequency Dist    ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import nltk, re, warnings, string
import matplotlib.pyplot as plt
import pandas as pd
from collections import Counter
from wordcloud import WordCloud
from tabulate import tabulate
from colorama import init, Fore, Style

warnings.filterwarnings('ignore')
init(autoreset=True)
for p in ['punkt','punkt_tab','averaged_perceptron_tagger',
          'averaged_perceptron_tagger_eng','stopwords','wordnet','omw-1.4',
          'tagsets','universal_tagset']:
    nltk.download(p, quiet=True)

from nltk import word_tokenize, sent_tokenize, pos_tag
from nltk.corpus import stopwords
from nltk.probability import FreqDist

def header(t):
    print(f"\n{Fore.CYAN}{'═'*70}\n  {t}\n{'═'*70}{Style.RESET_ALL}")
def section(t):
    print(f"\n{Fore.YELLOW}{'─'*70}\n  ► {t}\n{'─'*70}{Style.RESET_ALL}")

# ── Sample Text ──────────────────────────────────────────────────────
raw_text = """
Natural Language Processing (NLP) is a fascinating field of Artificial
Intelligence that deals with the interaction between computers and human
language. NLP combines computational linguistics with statistical, machine
learning, and deep learning models. Applications of NLP include machine
translation, sentiment analysis, chatbots, speech recognition, and text
summarization. Companies like Google, Amazon, and Microsoft heavily invest
in NLP research. The field has seen remarkable progress with transformer
models like BERT, GPT, and T5. These models have revolutionized how machines
understand and generate human language, opening new possibilities in
healthcare, education, finance, and many other domains.
"""

header("ASSIGNMENT 7 — TEXT PREPROCESSING & POS TAGGING")

# ═══════════════════  1. RAW TEXT  ══════════════════════════════════
section("1 · RAW TEXT")
print(f"  {Fore.WHITE}{raw_text.strip()[:200]}…")
print(f"\n  Characters: {len(raw_text)} | Words: {len(raw_text.split())}")

# ═══════════════════  2. SENTENCE TOKENIZATION  ════════════════════
section("2 · SENTENCE TOKENIZATION")
sentences = sent_tokenize(raw_text.strip())
for i, sent in enumerate(sentences):
    print(f"  {Fore.GREEN}S{i+1}:{Fore.WHITE} {sent[:70]}{'…' if len(sent)>70 else ''}")
print(f"\n  Total sentences: {len(sentences)}")

# ═══════════════════  3. WORD TOKENIZATION  ════════════════════════
section("3 · WORD TOKENIZATION")
tokens = word_tokenize(raw_text.strip())
print(f"  Total tokens: {len(tokens)}")
print(f"  Sample: {' │ '.join(tokens[:20])} …")

# ═══════════════════  4. TEXT CLEANING  ═════════════════════════════
section("4 · TEXT CLEANING")

def clean_tokens(tokens):
    cleaned = [t.lower() for t in tokens]                # lowercase
    cleaned = [t for t in cleaned if t not in string.punctuation]  # remove punct
    cleaned = [t for t in cleaned if not t.isdigit()]     # remove numbers
    cleaned = [re.sub(r'[^a-z]', '', t) for t in cleaned] # keep only alpha
    cleaned = [t for t in cleaned if len(t) > 1]          # remove single chars
    return cleaned

cleaned_tokens = clean_tokens(tokens)
print(f"  Before cleaning: {len(tokens)} tokens")
print(f"  After cleaning:  {len(cleaned_tokens)} tokens")
print(f"  Removed: {len(tokens) - len(cleaned_tokens)} tokens")
print(f"  Sample: {' │ '.join(cleaned_tokens[:15])} …")

# ═══════════════════  5. STOP WORD REMOVAL  ════════════════════════
section("5 · STOP WORD REMOVAL")
stop_words = set(stopwords.words('english'))
filtered_tokens = [t for t in cleaned_tokens if t not in stop_words]
removed_stops = [t for t in cleaned_tokens if t in stop_words]

print(f"  Stop words used: {len(stop_words)}")
print(f"  Before removal: {len(cleaned_tokens)} tokens")
print(f"  After removal:  {len(filtered_tokens)} tokens")
print(f"  Removed words: {' │ '.join(sorted(set(removed_stops)))}")
print(f"  Remaining: {' │ '.join(filtered_tokens[:15])} …")

# ═══════════════════  6. POS TAGGING  ══════════════════════════════
section("6 · POS TAGGING (Penn Treebank Tagset)")

# POS tag the original (cleaned but with stop words for better tagging)
pos_tokens = word_tokenize(raw_text.strip())
pos_tokens = [t for t in pos_tokens if t not in string.punctuation and len(t)>1]
tagged = pos_tag(pos_tokens)

# POS tag legend
pos_legend = {
    'NN':'Noun (singular)', 'NNS':'Noun (plural)', 'NNP':'Proper Noun',
    'VB':'Verb (base)', 'VBZ':'Verb (3rd sg)', 'VBG':'Verb (gerund)',
    'VBD':'Verb (past)', 'VBN':'Verb (past part.)',
    'JJ':'Adjective', 'JJR':'Adj (comparative)', 'JJS':'Adj (superlative)',
    'RB':'Adverb', 'IN':'Preposition', 'DT':'Determiner',
    'CC':'Coord. Conjunction', 'PRP':'Pronoun', 'MD':'Modal',
}

# Show tagged tokens
rows = []
for word, tag in tagged[:25]:
    desc = pos_legend.get(tag, tag)
    rows.append([word, tag, desc])
print(tabulate(rows, headers=['Word','POS Tag','Description'],
               tablefmt='fancy_grid'))
if len(tagged) > 25:
    print(f"  … showing 25 of {len(tagged)} tagged tokens")

# ═══════════════════  7. POS TAG DISTRIBUTION  ═════════════════════
section("7 · POS TAG DISTRIBUTION")
tag_counts = Counter(tag for _, tag in tagged)
top_tags = tag_counts.most_common(12)

rows = [[tag, pos_legend.get(tag, '—'), count,
         '█' * min(count, 30)] for tag, count in top_tags]
print(tabulate(rows, headers=['Tag','Description','Count','Frequency'],
               tablefmt='fancy_grid'))

# ═══════════════════  8. FREQUENCY DISTRIBUTION  ═══════════════════
section("8 · WORD FREQUENCY DISTRIBUTION")
fdist = FreqDist(filtered_tokens)
top_words = fdist.most_common(15)

rows = [[word, count, '█' * min(count * 3, 30)] for word, count in top_words]
print(tabulate(rows, headers=['Word','Frequency','Bar'],
               tablefmt='fancy_grid'))

# ═══════════════════  9. VISUALIZATIONS  ═══════════════════════════
section("9 · VISUALIZATIONS")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 9a. Word frequency bar chart
words_f, counts_f = zip(*top_words)
axes[0,0].barh(list(reversed(words_f)), list(reversed(counts_f)),
               color=['#FF6B6B','#4ECDC4','#45B7D1','#96CEB4','#FFEAA7']*3)
axes[0,0].set_title('Top 15 Word Frequencies', fontweight='bold')
axes[0,0].set_xlabel('Frequency')

# 9b. POS distribution pie chart
tag_names, tag_cnts = zip(*top_tags[:8])
colors = ['#FF6B6B','#4ECDC4','#45B7D1','#96CEB4','#FFEAA7',
          '#DDA0DD','#98D8C8','#F7DC6F']
axes[0,1].pie(tag_cnts, labels=tag_names, colors=colors,
              autopct='%1.1f%%', startangle=140)
axes[0,1].set_title('POS Tag Distribution', fontweight='bold')

# 9c. POS bar chart
axes[1,0].bar([pos_legend.get(t,t)[:12] for t in tag_names], tag_cnts,
              color=colors)
axes[1,0].set_title('POS Tag Counts', fontweight='bold')
axes[1,0].tick_params(axis='x', rotation=45)
axes[1,0].set_ylabel('Count')

# 9d. Word cloud
wc = WordCloud(width=800, height=400, background_color='white',
               colormap='viridis', max_words=50).generate(' '.join(filtered_tokens))
axes[1,1].imshow(wc, interpolation='bilinear')
axes[1,1].axis('off')
axes[1,1].set_title('Word Cloud', fontweight='bold')

plt.suptitle('Text Preprocessing & POS Tagging Analysis',
             fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('assignment7_analysis.png', dpi=150, bbox_inches='tight')
print(f"  {Fore.GREEN}✅ All charts saved → assignment7_analysis.png")
plt.show()

header("✅  ASSIGNMENT 7 COMPLETED SUCCESSFULLY")

"""
╔══════════════════════════════════════════════════════════════════════╗
║   Assignment 2: Bag-of-Words, TF-IDF & Word2Vec Embeddings        ║
║   BoW (count + normalized), TF-IDF, Word2Vec with t-SNE           ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import nltk, warnings, numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize
from gensim.models import Word2Vec
from sklearn.manifold import TSNE
from tabulate import tabulate
from colorama import init, Fore, Style

warnings.filterwarnings('ignore')
init(autoreset=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

def header(t):
    print(f"\n{Fore.CYAN}{'═'*70}\n  {t}\n{'═'*70}{Style.RESET_ALL}")
def section(t):
    print(f"\n{Fore.YELLOW}{'─'*70}\n  ► {t}\n{'─'*70}{Style.RESET_ALL}")

# ── Corpus ───────────────────────────────────────────────────────────
documents = [
    "Natural language processing enables computers to understand human language",
    "Machine learning algorithms can learn patterns from large datasets",
    "Deep learning models use neural networks for language understanding",
    "Text mining extracts useful information from unstructured text data",
    "Word embeddings represent words as dense vectors in continuous space",
    "Sentiment analysis determines the emotional tone of text content",
    "Information retrieval systems help users find relevant documents quickly",
    "Speech recognition converts spoken language into written text format"
]
doc_labels = [f"Doc{i+1}" for i in range(len(documents))]

header("ASSIGNMENT 2 — BAG-OF-WORDS, TF-IDF & WORD2VEC")

# ═══════════════════  1. BAG OF WORDS (Count)  ═══════════════════════
section("1 · BAG OF WORDS — Raw Count")
cv = CountVectorizer()
bow_matrix = cv.fit_transform(documents)
bow_df = pd.DataFrame(bow_matrix.toarray(),
                       index=doc_labels, columns=cv.get_feature_names_out())
print(f"  Vocabulary size : {len(cv.get_feature_names_out())}")
print(f"  Matrix shape    : {bow_matrix.shape}")
print(f"\n{Fore.WHITE}Top 10 columns shown:")
print(tabulate(bow_df.iloc[:, :10], headers='keys', tablefmt='fancy_grid'))

# ═══════════════════  2. BAG OF WORDS (Normalized)  ══════════════════
section("2 · BAG OF WORDS — Normalized Count (L2)")
bow_norm = normalize(bow_matrix, norm='l2')
bow_norm_df = pd.DataFrame(np.round(bow_norm.toarray(), 3),
                            index=doc_labels,
                            columns=cv.get_feature_names_out())
print(tabulate(bow_norm_df.iloc[:, :10], headers='keys',
               tablefmt='fancy_grid', floatfmt='.3f'))

# ── Heatmap ──────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(18, 6))
sns.heatmap(bow_df.iloc[:, :15], annot=True, fmt='d', cmap='YlOrRd',
            ax=axes[0], cbar_kws={'label': 'Count'})
axes[0].set_title('BoW — Raw Counts', fontweight='bold')
sns.heatmap(bow_norm_df.iloc[:, :15], annot=True, fmt='.2f', cmap='YlGnBu',
            ax=axes[1], cbar_kws={'label': 'Normalized'})
axes[1].set_title('BoW — L2 Normalized', fontweight='bold')
plt.tight_layout()
plt.savefig('assignment2_bow_heatmap.png', dpi=150, bbox_inches='tight')
print(f"\n{Fore.GREEN}✅ Heatmap saved → assignment2_bow_heatmap.png")
plt.show()

# ═══════════════════  3. TF-IDF  ════════════════════════════════════
section("3 · TF-IDF REPRESENTATION")
tfidf = TfidfVectorizer()
tfidf_matrix = tfidf.fit_transform(documents)
tfidf_df = pd.DataFrame(np.round(tfidf_matrix.toarray(), 3),
                         index=doc_labels,
                         columns=tfidf.get_feature_names_out())
print(f"  Vocabulary size : {len(tfidf.get_feature_names_out())}")
print(f"  Matrix shape    : {tfidf_matrix.shape}")
print(tabulate(tfidf_df.iloc[:, :10], headers='keys',
               tablefmt='fancy_grid', floatfmt='.3f'))

fig, ax = plt.subplots(figsize=(14, 6))
sns.heatmap(tfidf_df.iloc[:, :20], annot=True, fmt='.2f',
            cmap='RdYlGn', ax=ax, cbar_kws={'label': 'TF-IDF Score'})
ax.set_title('TF-IDF Matrix Heatmap', fontweight='bold', fontsize=14)
plt.tight_layout()
plt.savefig('assignment2_tfidf_heatmap.png', dpi=150, bbox_inches='tight')
print(f"{Fore.GREEN}✅ Heatmap saved → assignment2_tfidf_heatmap.png")
plt.show()

# ═══════════════════  4. WORD2VEC  ══════════════════════════════════
section("4 · WORD2VEC EMBEDDINGS (Gensim)")
tokenized = [nltk.word_tokenize(doc.lower()) for doc in documents]
w2v_model = Word2Vec(sentences=tokenized, vector_size=50, window=5,
                     min_count=1, workers=4, epochs=100, seed=42)

print(f"  Vocabulary size : {len(w2v_model.wv)}")
print(f"  Vector dimension: {w2v_model.wv.vector_size}")

# Similar words
test_words = ['language', 'learning', 'text', 'data']
print(f"\n{Fore.WHITE}  Most similar words:")
for word in test_words:
    if word in w2v_model.wv:
        similar = w2v_model.wv.most_similar(word, topn=3)
        sims = ', '.join([f"{w}({s:.2f})" for w, s in similar])
        print(f"    {Fore.GREEN}{word:12s} → {Fore.WHITE}{sims}")

# t-SNE Visualization
words = list(w2v_model.wv.key_to_index.keys())
vecs  = np.array([w2v_model.wv[w] for w in words])
perp  = min(5, len(words) - 1)
tsne  = TSNE(n_components=2, random_state=42, perplexity=perp)
vecs_2d = tsne.fit_transform(vecs)

fig, ax = plt.subplots(figsize=(14, 10))
scatter = ax.scatter(vecs_2d[:, 0], vecs_2d[:, 1],
                     c=range(len(words)), cmap='viridis',
                     s=100, alpha=0.7, edgecolors='white', linewidth=0.5)
for i, word in enumerate(words):
    ax.annotate(word, (vecs_2d[i, 0]+0.5, vecs_2d[i, 1]+0.5),
                fontsize=9, fontweight='bold')
ax.set_title('Word2Vec Embeddings — t-SNE 2D Projection',
             fontsize=14, fontweight='bold')
ax.set_xlabel('t-SNE Dim 1'); ax.set_ylabel('t-SNE Dim 2')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('assignment2_word2vec_tsne.png', dpi=150, bbox_inches='tight')
print(f"\n{Fore.GREEN}✅ t-SNE plot saved → assignment2_word2vec_tsne.png")
plt.show()

# ═══════════════════  5. COMPARISON  ════════════════════════════════
section("5 · METHOD COMPARISON SUMMARY")
comp = [
    ['Bag-of-Words (Count)', 'Sparse', 'Word frequency', 'Simple, interpretable', 'No word order/semantics'],
    ['BoW (Normalized)', 'Sparse', 'Normalized freq', 'Comparable across docs', 'No word order/semantics'],
    ['TF-IDF', 'Sparse', 'Importance score', 'Handles common words', 'No word order/semantics'],
    ['Word2Vec', 'Dense (50-d)', 'Semantic embedding', 'Captures semantics', 'Needs training data'],
]
print(tabulate(comp, headers=['Method','Type','Represents','Strength','Weakness'],
               tablefmt='fancy_grid', maxcolwidths=[None,None,None,22,22]))

header("✅  ASSIGNMENT 2 COMPLETED SUCCESSFULLY")

"""
╔══════════════════════════════════════════════════════════════════════╗
║   Assignment 4: Named Entity Recognition (NER)                    ║
║   Extract entities from text, measure accuracy/precision/recall/F1║
╚══════════════════════════════════════════════════════════════════════╝
"""

import warnings, numpy as np, pandas as pd
import matplotlib.pyplot as plt
from tabulate import tabulate
from colorama import init, Fore, Style
from collections import Counter

warnings.filterwarnings('ignore')
init(autoreset=True)

# ── spaCy Setup ──────────────────────────────────────────────────────
import spacy
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print(f"{Fore.YELLOW}Downloading spaCy model (en_core_web_sm)...")
    from spacy.cli import download
    download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

def header(t):
    print(f"\n{Fore.CYAN}{'═'*70}\n  {t}\n{'═'*70}{Style.RESET_ALL}")
def section(t):
    print(f"\n{Fore.YELLOW}{'─'*70}\n  ► {t}\n{'─'*70}{Style.RESET_ALL}")

# ── Texts & Gold Standard Annotations ───────────────────────────────
texts_and_gold = [
    {
        "text": "Apple Inc. was founded by Steve Jobs in Cupertino, California in 1976. "
                "Tim Cook is the current CEO of Apple.",
        "entities": [
            ("Apple Inc.", "ORG"), ("Steve Jobs", "PERSON"),
            ("Cupertino", "GPE"), ("California", "GPE"),
            ("Tim Cook", "PERSON"), ("Apple", "ORG")
        ]
    },
    {
        "text": "Elon Musk announced that Tesla will build a new factory in Berlin, Germany. "
                "The European Union approved the $5 billion project in January 2024.",
        "entities": [
            ("Elon Musk", "PERSON"), ("Tesla", "ORG"),
            ("Berlin", "GPE"), ("Germany", "GPE"),
            ("European Union", "ORG"), ("January 2024", "DATE")
        ]
    },
    {
        "text": "Google DeepMind, based in London, developed AlphaFold which revolutionized "
                "protein structure prediction. Demis Hassabis leads the research team.",
        "entities": [
            ("Google DeepMind", "ORG"), ("London", "GPE"),
            ("AlphaFold", "PRODUCT"), ("Demis Hassabis", "PERSON")
        ]
    },
    {
        "text": "The Reserve Bank of India announced new monetary policies in Mumbai. "
                "Governor Shaktikanta Das addressed the press on Friday.",
        "entities": [
            ("Reserve Bank of India", "ORG"), ("India", "GPE"),
            ("Mumbai", "GPE"), ("Shaktikanta Das", "PERSON"),
            ("Friday", "DATE")
        ]
    },
]

header("ASSIGNMENT 4 — NAMED ENTITY RECOGNITION (NER)")

# ═══════════════════  1. NER EXTRACTION  ════════════════════════════
section("1 · NER EXTRACTION using spaCy")

all_pred_entities = []
all_gold_entities = []

for idx, item in enumerate(texts_and_gold):
    text = item["text"]
    gold = item["entities"]
    doc = nlp(text)

    print(f"\n{Fore.GREEN}📝 Text {idx+1}:{Fore.WHITE} \"{text[:80]}…\"\n")

    # Predicted entities
    pred = [(ent.text, ent.label_) for ent in doc.ents]
    all_pred_entities.extend(pred)
    all_gold_entities.extend(gold)

    rows = []
    for ent in doc.ents:
        in_gold = '✓' if any(ent.text in g[0] or g[0] in ent.text
                             for g in gold) else '✗'
        rows.append([ent.text, ent.label_, spacy.explain(ent.label_), in_gold])

    print(tabulate(rows,
        headers=['Entity','Label','Description','In Gold?'],
        tablefmt='fancy_grid'))

# ═══════════════════  2. EVALUATION METRICS  ════════════════════════
section("2 · EVALUATION METRICS (Precision / Recall / F1)")

# Normalize comparisons by text matching
def normalize(text):
    return text.lower().strip()

# Group by entity type
entity_types = set(t for _, t in all_gold_entities) | set(t for _, t in all_pred_entities)
# Map some spaCy labels
label_map = {'GPE': 'GPE', 'LOC': 'GPE', 'PERSON': 'PERSON',
             'ORG': 'ORG', 'DATE': 'DATE', 'PRODUCT': 'PRODUCT',
             'MONEY': 'MONEY', 'CARDINAL': 'CARDINAL'}

gold_set = set((normalize(t), label_map.get(l, l)) for t, l in all_gold_entities)
pred_set = set((normalize(t), label_map.get(l, l)) for t, l in all_pred_entities)

tp = len(gold_set & pred_set)
fp = len(pred_set - gold_set)
fn = len(gold_set - pred_set)

precision = tp / (tp + fp) if (tp + fp) > 0 else 0
recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
f1        = 2*precision*recall/(precision+recall) if (precision+recall) > 0 else 0
accuracy  = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0

metrics = [
    ['True Positives (TP)',  tp],
    ['False Positives (FP)', fp],
    ['False Negatives (FN)', fn],
    ['Precision',            f"{precision:.4f}"],
    ['Recall',               f"{recall:.4f}"],
    ['F1-Score',             f"{f1:.4f}"],
    ['Accuracy (Jaccard)',   f"{accuracy:.4f}"],
]
print(tabulate(metrics, headers=['Metric','Value'], tablefmt='fancy_grid'))

# ── Per-type metrics ─────────────────────────────────────────────────
section("3 · PER-ENTITY-TYPE METRICS")

per_type = []
for etype in sorted(entity_types):
    g = set(t for t, l in gold_set if l == etype)
    p = set(t for t, l in pred_set if l == etype)
    tp_t = len(g & p)
    fp_t = len(p - g)
    fn_t = len(g - p)
    pr = tp_t/(tp_t+fp_t) if (tp_t+fp_t) else 0
    re_ = tp_t/(tp_t+fn_t) if (tp_t+fn_t) else 0
    f1_ = 2*pr*re_/(pr+re_) if (pr+re_) else 0
    per_type.append([etype, tp_t, fp_t, fn_t, f"{pr:.3f}", f"{re_:.3f}", f"{f1_:.3f}"])

print(tabulate(per_type,
    headers=['Entity Type','TP','FP','FN','Precision','Recall','F1'],
    tablefmt='fancy_grid'))

# ═══════════════════  4. VISUALIZATION  ═════════════════════════════
section("4 · ENTITY DISTRIBUTION VISUALIZATION")

# Count by type
pred_counts = Counter(l for _, l in all_pred_entities)
gold_counts = Counter(l for _, l in all_gold_entities)
all_types = sorted(set(pred_counts) | set(gold_counts))

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
colors = ['#FF6B6B','#4ECDC4','#45B7D1','#96CEB4','#FFEAA7','#DDA0DD','#98D8C8']

# Predicted distribution
axes[0].bar(list(pred_counts.keys()), list(pred_counts.values()),
            color=colors[:len(pred_counts)])
axes[0].set_title('Predicted Entity Distribution', fontweight='bold')
axes[0].set_ylabel('Count')
axes[0].tick_params(axis='x', rotation=45)

# Comparison
x = np.arange(len(all_types)); w = 0.35
axes[1].bar(x-w/2, [gold_counts.get(t,0) for t in all_types], w,
            label='Gold', color='#4ECDC4')
axes[1].bar(x+w/2, [pred_counts.get(t,0) for t in all_types], w,
            label='Predicted', color='#FF6B6B')
axes[1].set_xticks(x); axes[1].set_xticklabels(all_types, rotation=45)
axes[1].set_title('Gold vs Predicted', fontweight='bold')
axes[1].legend(); axes[1].set_ylabel('Count')

plt.suptitle('Named Entity Recognition — Analysis', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('assignment4_ner_analysis.png', dpi=150, bbox_inches='tight')
print(f"{Fore.GREEN}✅ Chart saved → assignment4_ner_analysis.png")
plt.show()

header("✅  ASSIGNMENT 4 COMPLETED SUCCESSFULLY")

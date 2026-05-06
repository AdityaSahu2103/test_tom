"""
╔══════════════════════════════════════════════════════════════════════╗
║   Assignment 3: Text Cleaning, Lemmatization, Stopword Removal,   ║
║   Label Encoding, TF-IDF Representation & Save Outputs            ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import nltk, re, warnings, os, pickle
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet, stopwords
from nltk import pos_tag, word_tokenize
from tabulate import tabulate
from colorama import init, Fore, Style

warnings.filterwarnings('ignore')
init(autoreset=True)
for p in ['punkt','punkt_tab','wordnet','omw-1.4','stopwords',
          'averaged_perceptron_tagger','averaged_perceptron_tagger_eng']:
    nltk.download(p, quiet=True)

def header(t):
    print(f"\n{Fore.CYAN}{'═'*70}\n  {t}\n{'═'*70}{Style.RESET_ALL}")
def section(t):
    print(f"\n{Fore.YELLOW}{'─'*70}\n  ► {t}\n{'─'*70}{Style.RESET_ALL}")
def wn_pos(tag):
    return {'J':wordnet.ADJ,'V':wordnet.VERB,
            'N':wordnet.NOUN,'R':wordnet.ADV}.get(tag[0], wordnet.NOUN)

# ── Dataset ──────────────────────────────────────────────────────────
data = {
    'text': [
        "<p>Check out https://example.com for NLP!!! It's AMAZING 😊 #AI</p>",
        "BREAKING: 100+ scientists publish paper on deep-learning @ MIT 2024!!!",
        "I can't believe how BAD this movie was... terrible acting 😡 #worst",
        "The product is <b>GREAT</b>! Works perfectly, 5/5 stars ⭐⭐⭐",
        "Visit http://news.com — COVID-19 cases rise by 30% in 3 states...",
        "Just finished reading an AWESOME book on machine learning!! 📚",
        "This restaurant's food was absolutely DISGUSTING, never going back!",
        "The new smartphone features 128GB storage & 8GB RAM, priced at $999",
        "Climate change is the BIGGEST challenge facing humanity today 🌍",
        "Won the championship! INCREDIBLE performance by the whole team 🏆",
    ],
    'category': ['tech','science','entertainment','product','health',
                 'education','food','tech','environment','sports']
}
df = pd.DataFrame(data)

header("ASSIGNMENT 3 — TEXT CLEANING PIPELINE")

# ═══════════════════  1. TEXT CLEANING  ══════════════════════════════
section("1 · TEXT CLEANING")

def clean_text(text):
    text = re.sub(r'<[^>]+>', '', text)              # Remove HTML tags
    text = re.sub(r'https?://\S+|www\.\S+', '', text) # Remove URLs
    text = re.sub(r'@\w+', '', text)                  # Remove mentions
    text = re.sub(r'#\w+', '', text)                  # Remove hashtags
    text = re.sub(r'[^\w\s]', '', text)               # Remove special chars
    text = re.sub(r'\d+', '', text)                    # Remove numbers
    text = re.sub(r'\s+', ' ', text).strip()          # Remove extra spaces
    return text.lower()

df['cleaned'] = df['text'].apply(clean_text)

rows = [[f"Doc{i+1}", t[:45]+'…', c[:45]+'…']
        for i,(t,c) in enumerate(zip(df['text'], df['cleaned']))]
print(tabulate(rows, headers=['Doc','Original','Cleaned'],
               tablefmt='fancy_grid', maxcolwidths=[None,48,48]))

# ═══════════════════  2. LEMMATIZATION (POS-aware)  ═════════════════
section("2 · LEMMATIZATION (POS-aware WordNet)")

lemmatizer = WordNetLemmatizer()

def lemmatize_text(text):
    tokens = word_tokenize(text)
    tagged = pos_tag(tokens)
    return ' '.join(lemmatizer.lemmatize(w, wn_pos(t)) for w, t in tagged)

df['lemmatized'] = df['cleaned'].apply(lemmatize_text)

rows = [[f"Doc{i+1}", c[:40]+'…', l[:40]+'…']
        for i,(c,l) in enumerate(zip(df['cleaned'], df['lemmatized']))]
print(tabulate(rows, headers=['Doc','Cleaned','Lemmatized'],
               tablefmt='fancy_grid', maxcolwidths=[None,43,43]))

# ═══════════════════  3. STOP WORD REMOVAL  ═════════════════════════
section("3 · STOP WORD REMOVAL")

stop_words = set(stopwords.words('english'))
print(f"  Total NLTK stop words: {len(stop_words)}")
print(f"  Sample: {', '.join(list(stop_words)[:15])} …\n")

def remove_stopwords(text):
    return ' '.join(w for w in text.split() if w not in stop_words)

df['no_stopwords'] = df['lemmatized'].apply(remove_stopwords)

rows = [[f"Doc{i+1}",
         len(l.split()), len(n.split()),
         len(l.split())-len(n.split()),
         n[:45]+('…' if len(n)>45 else '')]
        for i,(l,n) in enumerate(zip(df['lemmatized'], df['no_stopwords']))]
print(tabulate(rows,
    headers=['Doc','Before','After','Removed','Final Text'],
    tablefmt='fancy_grid', maxcolwidths=[None,None,None,None,48]))

# ═══════════════════  4. LABEL ENCODING  ════════════════════════════
section("4 · LABEL ENCODING")

le = LabelEncoder()
df['label_encoded'] = le.fit_transform(df['category'])

rows = list(zip(df['category'], df['label_encoded'],
                le.inverse_transform(df['label_encoded'])))
print(tabulate(rows, headers=['Category','Encoded','Decoded'],
               tablefmt='fancy_grid'))
print(f"\n  Classes: {list(le.classes_)}")

# ═══════════════════  5. TF-IDF REPRESENTATION  ═════════════════════
section("5 · TF-IDF REPRESENTATION")

tfidf = TfidfVectorizer(max_features=20)
tfidf_matrix = tfidf.fit_transform(df['no_stopwords'])
tfidf_df = pd.DataFrame(np.round(tfidf_matrix.toarray(), 3),
                         index=[f"Doc{i+1}" for i in range(len(df))],
                         columns=tfidf.get_feature_names_out())

print(f"  Shape: {tfidf_matrix.shape}")
print(tabulate(tfidf_df, headers='keys', tablefmt='fancy_grid', floatfmt='.3f'))

# ═══════════════════  6. SAVE OUTPUTS  ══════════════════════════════
section("6 · SAVING OUTPUTS")

out_dir = 'assignment3_outputs'
os.makedirs(out_dir, exist_ok=True)

# Save CSV
df.to_csv(f'{out_dir}/processed_data.csv', index=False)
print(f"  {Fore.GREEN}✅ CSV  → {out_dir}/processed_data.csv")

# Save TF-IDF matrix
tfidf_df.to_csv(f'{out_dir}/tfidf_matrix.csv')
print(f"  {Fore.GREEN}✅ CSV  → {out_dir}/tfidf_matrix.csv")

# Save pickle
with open(f'{out_dir}/tfidf_vectorizer.pkl', 'wb') as f:
    pickle.dump(tfidf, f)
print(f"  {Fore.GREEN}✅ PKL  → {out_dir}/tfidf_vectorizer.pkl")

with open(f'{out_dir}/label_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)
print(f"  {Fore.GREEN}✅ PKL  → {out_dir}/label_encoder.pkl")

# ═══════════════════  7. PIPELINE SUMMARY  ══════════════════════════
section("7 · COMPLETE PIPELINE SUMMARY")

pipeline = [
    ['1. Raw Text',        df['text'].iloc[0][:50]+'…'],
    ['2. Cleaned',         df['cleaned'].iloc[0][:50]+'…'],
    ['3. Lemmatized',      df['lemmatized'].iloc[0][:50]+'…'],
    ['4. No Stopwords',    df['no_stopwords'].iloc[0][:50]+'…'],
    ['5. Label Encoded',   f"{df['category'].iloc[0]} → {df['label_encoded'].iloc[0]}"],
    ['6. TF-IDF Vector',   str(np.round(tfidf_matrix[0].toarray()[0][:5],3))+'…'],
]
print(tabulate(pipeline, headers=['Stage','Example (Doc 1)'],
               tablefmt='fancy_grid', maxcolwidths=[None, 55]))

header("✅  ASSIGNMENT 3 COMPLETED SUCCESSFULLY")

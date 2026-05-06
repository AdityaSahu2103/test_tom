"""
╔══════════════════════════════════════════════════════════════════════╗
║   Assignment 9: Sentiment Analysis using NLP                      ║
║   Naive Bayes + Logistic Regression on English text data          ║
║   (Applicable for any language including Indian languages)        ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import warnings, numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score)
from tabulate import tabulate
from colorama import init, Fore, Style

warnings.filterwarnings('ignore')
init(autoreset=True)

def header(t):
    print(f"\n{Fore.CYAN}{'='*70}\n  {t}\n{'='*70}{Style.RESET_ALL}")
def section(t):
    print(f"\n{Fore.YELLOW}{'-'*70}\n  > {t}\n{'-'*70}{Style.RESET_ALL}")

header("ASSIGNMENT 9 -- SENTIMENT ANALYSIS")

# ==================  1. DATASET  ==================================
section("1 - SENTIMENT DATASET (Movie & Product Reviews)")

data = [
    # Positive reviews
    ("This movie was absolutely wonderful, the acting was brilliant", "positive"),
    ("I loved every moment of this film, truly a masterpiece", "positive"),
    ("The food at this restaurant was delicious and well presented", "positive"),
    ("Amazing product quality, exceeded all my expectations", "positive"),
    ("Beautiful location, perfect for a family vacation trip", "positive"),
    ("The music in this album is soothing, I listen to it daily", "positive"),
    ("Great customer service, the staff was very helpful and polite", "positive"),
    ("The performance by every actor was outstanding and memorable", "positive"),
    ("A wonderful place for children, both fun and educational", "positive"),
    ("The hotel was very comfortable, clean rooms and great view", "positive"),
    ("The match was thrilling, our team played brilliantly today", "positive"),
    ("This app is very useful, I use it every single day", "positive"),
    ("The festival was celebrated with great joy and enthusiasm", "positive"),
    ("The teachers are excellent, their teaching method is simple", "positive"),
    ("The fabric quality is great and the color does not fade", "positive"),
    ("This phone is super fast and the camera quality is amazing", "positive"),
    ("The medicine worked quickly and I feel much better now", "positive"),
    ("The park is beautiful, perfect for a morning walk daily", "positive"),
    ("The students performed excellently, a matter of great pride", "positive"),
    ("This scheme is very beneficial for the poor and needy people", "positive"),
    ("I highly recommend this book, very inspiring and motivating", "positive"),
    ("The delivery was fast and the packaging was very secure", "positive"),
    ("Excellent value for money, best purchase I have ever made", "positive"),
    ("The scenery was breathtaking, nature at its absolute best", "positive"),
    ("Very impressed with the build quality and design of product", "positive"),
    # Negative reviews
    ("This movie was extremely boring, a complete waste of time", "negative"),
    ("The food was terrible, completely tasteless and served cold", "negative"),
    ("The customer service was awful, the staff was very rude", "negative"),
    ("The product arrived broken, total waste of my hard earned money", "negative"),
    ("Very dirty place, garbage was scattered all over the area", "negative"),
    ("The hotel was filthy, there were insects in the dirty room", "negative"),
    ("The storyline was very weak, nothing made any sense at all", "negative"),
    ("Way too expensive for what you get, absolutely no value", "negative"),
    ("Delivery was extremely delayed, it took over two full weeks", "negative"),
    ("The app keeps crashing repeatedly, very frustrating experience", "negative"),
    ("This shop is fraudulent, they sell fake and counterfeit goods", "negative"),
    ("The roads are in terrible condition, full of dangerous potholes", "negative"),
    ("Had to wait very long at the hospital, service was too slow", "negative"),
    ("The water shortage problem is very serious and getting worse", "negative"),
    ("The train arrived three hours late, journey was exhausting", "negative"),
    ("The battery drains very quickly, does not last even half day", "negative"),
    ("Customer care was no help at all, very disappointing support", "negative"),
    ("The noise was unbearable, gave me a terrible headache today", "negative"),
    ("Internet speed is extremely slow, not worth the monthly price", "negative"),
    ("The exam was very difficult, could not understand anything", "negative"),
    ("Worst experience ever, would never visit this place again", "negative"),
    ("The paint started peeling off within just one week of use", "negative"),
    ("Completely misleading advertisement, product looks nothing alike", "negative"),
    ("The seats were very uncomfortable and the legroom was tiny", "negative"),
    ("Poor quality material, started tearing after first wash only", "negative"),
]

texts  = [t for t, _ in data]
labels = [l for _, l in data]
df = pd.DataFrame({'text': texts, 'sentiment': labels})

print(f"  Total samples: {len(df)}")
print(f"  Positive: {sum(df.sentiment=='positive')} | "
      f"Negative: {sum(df.sentiment=='negative')}")
print(f"\n  Sample entries:")
rows = [[i+1, t[:50]+'...', s] for i,(t,s) in enumerate(zip(texts[:6], labels[:6]))]
print(tabulate(rows, headers=['#','Review Text','Sentiment'],
               tablefmt='fancy_grid', maxcolwidths=[None,53,None]))

# ==================  2. FEATURE EXTRACTION  ========================
section("2 - TF-IDF FEATURE EXTRACTION")

tfidf = TfidfVectorizer(max_features=500, ngram_range=(1, 2), stop_words='english')
X = tfidf.fit_transform(texts)
y = np.array([1 if l == 'positive' else 0 for l in labels])

print(f"  Vectorizer: TF-IDF with unigrams + bigrams")
print(f"  Feature matrix shape: {X.shape}")
print(f"  Top features: {list(tfidf.get_feature_names_out()[:10])}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)
print(f"  Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

# ==================  3. MODEL TRAINING  ============================
section("3 - MODEL TRAINING & EVALUATION")

models = {
    'Multinomial Naive Bayes': MultinomialNB(alpha=1.0),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cv_scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
    results[name] = {
        'model': model, 'y_pred': y_pred, 'acc': acc,
        'cv_mean': cv_scores.mean(), 'cv_std': cv_scores.std()
    }
    print(f"\n  {Fore.GREEN}> {name}{Style.RESET_ALL}")
    print(f"    Test Accuracy:  {acc:.4f}")
    print(f"    CV Accuracy:    {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")
    print(f"\n    Classification Report:")
    report = classification_report(y_test, y_pred,
                target_names=['Negative','Positive'])
    for line in report.split('\n'):
        print(f"    {line}")

# ==================  4. CONFUSION MATRIX  ==========================
section("4 - CONFUSION MATRICES")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for idx, (name, res) in enumerate(results.items()):
    cm = confusion_matrix(y_test, res['y_pred'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                xticklabels=['Negative','Positive'],
                yticklabels=['Negative','Positive'])
    axes[idx].set_title(f'{name}\nAccuracy: {res["acc"]:.2%}', fontweight='bold')
    axes[idx].set_ylabel('Actual'); axes[idx].set_xlabel('Predicted')

plt.suptitle('Sentiment Analysis -- Confusion Matrices',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('assignment9_confusion_matrix.png', dpi=150, bbox_inches='tight')
print(f"  Saved -> assignment9_confusion_matrix.png")
plt.show()

# ==================  5. FEATURE IMPORTANCE  ========================
section("5 - TOP FEATURES (Most Indicative Words)")

best_name = max(results, key=lambda k: results[k]['acc'])
best_model = results[best_name]['model']

if hasattr(best_model, 'coef_'):
    feature_names = tfidf.get_feature_names_out()
    coefs = best_model.coef_[0]
    top_pos_idx = np.argsort(coefs)[-10:][::-1]
    top_neg_idx = np.argsort(coefs)[:10]

    print(f"\n  Using: {best_name}\n")
    rows_feat = []
    for idx in top_pos_idx:
        rows_feat.append([feature_names[idx], f"{coefs[idx]:.3f}", "Positive"])
    for idx in top_neg_idx:
        rows_feat.append([feature_names[idx], f"{coefs[idx]:.3f}", "Negative"])
    print(tabulate(rows_feat, headers=['Feature','Weight','Indicates'],
                   tablefmt='fancy_grid'))

# ==================  6. LIVE DEMO  =================================
section("6 - LIVE PREDICTION DEMO")

print(f"  Using best model: {best_name}\n")

demo_sentences = [
    "This restaurant is amazing, the food was absolutely delicious",
    "Terrible experience, I will never go back to this place again",
    "The movie is worth watching, great music and storyline",
    "The road conditions are very bad, full of potholes everywhere",
    "Education quality is very high here, excellent teaching staff",
    "The product broke within a week, very poor build quality",
    "Wonderful atmosphere and friendly staff, highly recommended",
    "Worst purchase ever, complete waste of money and time",
]

rows = []
for sent in demo_sentences:
    vec = tfidf.transform([sent])
    pred = best_model.predict(vec)[0]
    prob = best_model.predict_proba(vec)[0] if hasattr(best_model,'predict_proba') else [0.5,0.5]
    label = 'Positive' if pred == 1 else 'Negative'
    conf = max(prob)*100
    rows.append([sent[:45]+'...', label, f"{conf:.1f}%"])

print(tabulate(rows, headers=['Review Text','Prediction','Confidence'],
               tablefmt='fancy_grid', maxcolwidths=[48,None,None]))

# ==================  7. MODEL COMPARISON  ==========================
section("7 - MODEL COMPARISON SUMMARY")
comp = [[name, f"{r['acc']:.4f}", f"{r['cv_mean']:.4f} +/- {r['cv_std']:.4f}"]
        for name, r in results.items()]
print(tabulate(comp, headers=['Model','Test Accuracy','CV Accuracy'],
               tablefmt='fancy_grid'))

header("ASSIGNMENT 9 COMPLETED SUCCESSFULLY")

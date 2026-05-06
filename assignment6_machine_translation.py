"""
╔══════════════════════════════════════════════════════════════════════╗
║   Assignment 6: Machine Translation (English ↔ Hindi)             ║
║   Using deep-translator (Google Translate) + BLEU Score           ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import warnings
from deep_translator import GoogleTranslator
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import nltk
from tabulate import tabulate
from colorama import init, Fore, Style

warnings.filterwarnings('ignore')
init(autoreset=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

def header(t):
    print(f"\n{Fore.CYAN}{'='*70}\n  {t}\n{'='*70}{Style.RESET_ALL}")
def section(t):
    print(f"\n{Fore.YELLOW}{'-'*70}\n  > {t}\n{'-'*70}{Style.RESET_ALL}")

header("ASSIGNMENT 6 -- MACHINE TRANSLATION (ENGLISH to HINDI)")

# -- Translators ---------------------------------------------------
en_to_hi = GoogleTranslator(source='en', target='hi')
hi_to_en = GoogleTranslator(source='hi', target='en')

# ==================  1. ENGLISH to HINDI  =========================
section("1 - ENGLISH to HINDI TRANSLATION")

english_sentences = [
    "The Government of India has launched a new digital literacy program.",
    "Please wear your seatbelt while driving on the highway.",
    "The weather forecast predicts heavy rainfall in Mumbai tomorrow.",
    "All citizens above 18 years of age are eligible to vote.",
    "The train from Delhi to Mumbai departs at 6 AM from platform 3.",
    "Education is the most powerful weapon to change the world.",
    "Water conservation is essential for sustainable development.",
    "The hospital provides free medical checkups every Sunday.",
    "India successfully launched its Mars Orbiter Mission in 2013.",
    "Please maintain social distancing and wear masks in public places."
]

for i, sent in enumerate(english_sentences):
    translated = en_to_hi.translate(sent)
    print(f"\n  {Fore.GREEN}[{i+1}] English:{Style.RESET_ALL}  {sent}")
    print(f"      {Fore.CYAN}Hindi:{Style.RESET_ALL}    {translated}")

# ==================  2. BACK-TRANSLATION (HINDI to ENGLISH)  ======
section("2 - BACK-TRANSLATION (Hindi output -> back to English)")

print("  Taking the Hindi translations from Step 1 and translating back:\n")
rows_back = []
for i, sent in enumerate(english_sentences[:6]):
    hindi = en_to_hi.translate(sent)
    back_en = hi_to_en.translate(hindi)
    rows_back.append([i+1, sent[:45]+('...' if len(sent)>45 else ''),
                      back_en[:45]+('...' if len(back_en)>45 else '')])

print(tabulate(rows_back, headers=['#','Original English','Back-Translated English'],
               tablefmt='fancy_grid', maxcolwidths=[None,48,48]))

# ==================  3. ROUND-TRIP BLEU EVALUATION  ================
section("3 - ROUND-TRIP BLEU SCORE EVALUATION")

print("  Measuring translation quality via BLEU score:\n")
smooth = SmoothingFunction().method1
bleu_scores = []

rows_rt = []
for sent in english_sentences:
    hindi = en_to_hi.translate(sent)
    back  = hi_to_en.translate(hindi)

    ref  = nltk.word_tokenize(sent.lower())
    hyp  = nltk.word_tokenize(back.lower())
    bleu = sentence_bleu([ref], hyp, smoothing_function=smooth)
    bleu_scores.append(bleu)

    rows_rt.append([
        sent[:38]+('...' if len(sent)>38 else ''),
        back[:38]+('...' if len(back)>38 else ''),
        f"{bleu:.4f}"
    ])

print(tabulate(rows_rt,
    headers=['Original (EN)','Round-Trip (EN)','BLEU'],
    tablefmt='fancy_grid', maxcolwidths=[41,41,None]))

avg_bleu = sum(bleu_scores) / len(bleu_scores)
print(f"\n  Average BLEU Score: {avg_bleu:.4f}")
print(f"  Interpretation: ", end="")
if avg_bleu > 0.6:
    print("Excellent translation quality")
elif avg_bleu > 0.4:
    print("Good translation quality")
elif avg_bleu > 0.2:
    print("Moderate -- meaning preserved, phrasing differs")
else:
    print("Low -- significant paraphrasing in round-trip")

# ==================  4. PUBLIC INFO TRANSLATION  ===================
section("4 - BATCH TRANSLATION -- Public Information Content")

public_info = {
    "Health Advisory":     "Wash your hands frequently and maintain hygiene.",
    "Traffic Rule":        "Always stop at red traffic signals.",
    "Emergency":           "In case of fire, call 101 immediately.",
    "Education":           "Free education is available for children aged 6 to 14.",
    "Environment":         "Plant trees and reduce plastic usage.",
    "Digital Services":    "Apply for your passport online at the government portal.",
}

for category, text in public_info.items():
    hindi_trans = en_to_hi.translate(text)
    print(f"\n  {Fore.GREEN}[{category}]")
    print(f"    {Fore.WHITE}EN: {text}")
    print(f"    {Fore.CYAN}HI: {hindi_trans}{Style.RESET_ALL}")

# ==================  5. MULTI-LANGUAGE DEMO  =======================
section("5 - TRANSLATING TO MULTIPLE INDIAN LANGUAGES")

sample = "Knowledge is power and education is the key to success."
languages = {'hi': 'Hindi', 'mr': 'Marathi', 'ta': 'Tamil',
             'te': 'Telugu', 'bn': 'Bengali', 'gu': 'Gujarati'}

print(f"  Source (English): \"{sample}\"\n")
for code, name in languages.items():
    try:
        translated = GoogleTranslator(source='en', target=code).translate(sample)
        print(f"  {Fore.GREEN}{name:10s}{Fore.WHITE} ({code}): {translated}")
    except Exception as e:
        print(f"  {Fore.GREEN}{name:10s}{Fore.RED} ({code}): Error - {str(e)[:40]}")

# ==================  6. SUMMARY  ==================================
section("6 - TRANSLATION SYSTEM SUMMARY")
summary = [
    ['Translation Engine', 'Google Translate (deep-translator)'],
    ['Primary Language Pair', 'English -> Hindi'],
    ['Sentences Translated',  str(len(english_sentences))],
    ['Round-trip BLEU',       f"{avg_bleu:.4f}"],
    ['Public Info Items',     str(len(public_info))],
    ['Languages Tested',      str(len(languages))],
]
print(tabulate(summary, headers=['Parameter','Value'], tablefmt='fancy_grid'))

header("ASSIGNMENT 6 COMPLETED SUCCESSFULLY")

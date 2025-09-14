import random

import pandas as pd
from hazm import Normalizer
from tqdm import tqdm

tqdm.pandas()  # enable progress_apply


def advanced_random_inverse_persian(text, prob_char=0.3, prob_zwj=0.3, prob_space_after_punct=0.5):
    """
    Advanced randomized Persian → Arabic/English inverse with random punctuation & ZWNJ handling.

    Args:
        text (str): Input Persian text.
        prob_char (float): Probability of replacing letters/digits.
        prob_zwj (float): Probability to replace zero-width non-joiner with space.
        prob_space_after_punct (float): Probability to remove space after punctuation.

    Returns:
        str: Randomly transformed text.
    """

    # Mapping Persian letters to possible Arabic replacements
    letter_map = {
        'ک': ['ك'],
        'ی': ['ي', 'ئ'],
        'ه': ['ة', 'ه'],
        'و': ['ؤ', 'و']
    }

    # Mapping Persian digits to Arabic and English digits
    number_map = {
        '۰': ['0', '٠'],
        '۱': ['1', '١'],
        '۲': ['2', '٢'],
        '۳': ['3', '٣'],
        '۴': ['4', '٤'],
        '۵': ['5', '٥'],
        '۶': ['6', '٦'],
        '۷': ['7', '٧'],
        '۸': ['8', '٨'],
        '۹': ['9', '٩'],
    }

    # Punctuation for which we may remove following space
    punctuations = '.,،:؛!?'

    result = []
    i = 0
    while i < len(text):
        ch = text[i]

        # Random letter/digit replacement
        if ch in letter_map and random.random() < prob_char:
            result.append(random.choice(letter_map[ch]))
        elif ch in number_map and random.random() < prob_char:
            result.append(random.choice(number_map[ch]))
        # Random ZWNJ → space
        elif ch == '‌' and random.random() < prob_zwj:
            result.append(' ')
        else:
            result.append(ch)

        # Randomly remove space after punctuation
        if ch in punctuations and i + 1 < len(text) and text[i + 1] == ' ':
            if random.random() < prob_space_after_punct:
                i += 1  # skip the space

        i += 1

    return ''.join(result)


def arabic_to_persian(text):
    """
    Convert all Arabic characters in text to Persian equivalents.
    English numbers and Persian numbers remain unchanged.
    """
    replacements = {
        'ك': 'ک',  # Arabic Kaf → Persian Kaf
        'ي': 'ی',  # Arabic Yeh → Persian Yeh
        'ة': 'ه',  # Ta Marbuta → Heh
        'ؤ': 'و',  # Hamza on Waw → Waw
        'ئ': 'ی',  # Hamza on Yeh → Yeh
        '٠': '۰',  # Arabic zero → Persian zero
        '١': '۱',  # Arabic one → Persian one
        '٢': '۲',
        '٣': '۳',
        '٤': '۴',
        '٥': '۵',
        '٦': '۶',
        '٧': '۷',
        '٨': '۸',
        '٩': '۹',
    }

    for arabic_char, persian_char in replacements.items():
        text = text.replace(arabic_char, persian_char)

    return text


df = pd.read_csv("./datasets/ensani/no_english_texts.csv")  # replace with your CSV file path
sf = df.sample(10, random_state=25)
normalizer = Normalizer(seperate_mi=False)


def normalize_text(s):
    if pd.isna(s):  # handle NaN
        return ""
    return normalizer.normalize(arabic_to_persian(s))

df["normalized"] = df["text"].progress_apply(normalize_text)
df["wrong"] = df["normalized"].progress_apply(lambda x: advanced_random_inverse_persian(x))
result = df[["text", "normalized", "wrong"]]
result.to_csv("./datasets/ensani/wrong.csv")

print("finished")





"""
Text Tokenizer, Normalizer, and Stemmer for Search Engine.
Handles case-folding, stopword removal, suffix-based stemming,
and positional token tracking.
"""

import re
from typing import List, Tuple

DEFAULT_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can't", "cannot", "could", "couldn't",
    "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during",
    "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't",
    "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here",
    "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i",
    "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's",
    "its", "itself", "let's", "me", "more", "most", "mustn't", "my", "myself",
    "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought",
    "our", "ours", "ourselves", "out", "over", "own", "same", "shan't", "she",
    "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such",
    "than", "that", "that's", "the", "their", "theirs", "them", "themselves",
    "then", "there", "there's", "these", "they", "they'd", "they'll", "they're",
    "they've", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were",
    "weren't", "what", "what's", "when", "when's", "where", "where's", "which",
    "while", "who", "who's", "whom", "why", "why's", "with", "won't", "would",
    "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours",
    "yourself", "yourselves"
}


def stem_word(word: str) -> str:
    """
    Applies rule-based suffix stemming to reduce morphological inflections.
    """
    word = word.lower()
    if len(word) <= 3:
        return word

    # Plurals and third person
    if word.endswith("sses"):
        word = word[:-2]
    elif word.endswith("ies") and len(word) > 4:
        word = word[:-3] + "i"
    elif word.endswith("ss"):
        pass
    elif word.endswith("s") and not word.endswith("us") and not word.endswith("is"):
        word = word[:-1]

    # Participle and past tense
    if word.endswith("eed") and len(word) > 4:
        word = word[:-1]
    elif word.endswith("ed") and len(word) > 4:
        word = word[:-2]
        if word.endswith("at") or word.endswith("bl") or word.endswith("iz"):
            word += "e"
        elif len(word) >= 2 and word[-1] == word[-2] and word[-1] not in "lsz":
            word = word[:-1]
    elif word.endswith("ing") and len(word) > 5:
        word = word[:-3]
        if word.endswith("at") or word.endswith("bl") or word.endswith("iz"):
            word += "e"
        elif len(word) >= 2 and word[-1] == word[-2] and word[-1] not in "lsz":
            word = word[:-1]

    # Adverb / Adjective suffixes
    if word.endswith("ly") and len(word) > 4:
        word = word[:-2]
    if word.endswith("ment") and len(word) > 6:
        word = word[:-4]
    if word.endswith("tion") and len(word) > 6:
        word = word[:-4] + "t"

    return word


def tokenize(text: str, remove_stopwords: bool = True, stem: bool = True) -> List[str]:
    """
    Tokenizes raw text into normalized, stemmed words.
    """
    raw_tokens = re.findall(r"\b[a-zA-Z0-9]+(?:'[a-zA-Z]+)?\b", text.lower())
    result = []
    for token in raw_tokens:
        clean_token = token.replace("'", "")
        if remove_stopwords and clean_token in DEFAULT_STOPWORDS:
            continue
        if stem:
            clean_token = stem_word(clean_token)
        if clean_token:
            result.append(clean_token)
    return result


def tokenize_with_positions(text: str, remove_stopwords: bool = False, stem: bool = True) -> List[Tuple[str, int]]:
    """
    Tokenizes text while tracking original word offset positions for phrase queries.
    """
    raw_tokens = re.finditer(r"\b[a-zA-Z0-9]+(?:'[a-zA-Z]+)?\b", text.lower())
    result = []
    position = 0
    for match in raw_tokens:
        token = match.group().replace("'", "")
        if remove_stopwords and token in DEFAULT_STOPWORDS:
            position += 1
            continue
        stemmed = stem_word(token) if stem else token
        if stemmed:
            result.append((stemmed, position))
        position += 1
    return result


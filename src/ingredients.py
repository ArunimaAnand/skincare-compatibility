"""
Ingredient parsing and TF-IDF features for the Sephora dissatisfaction project.

The raw `ingredients` column in product_info.csv looks like a Python list stored as text:
    "['Water, Glycerin, Niacinamide, ...']"
Kits and sets list several products, with a header before each one:
    "['Gel Essence:', 'Aqua (Water), Glycerin, ...', 'Water Cream Mask:', 'Aqua (Water), ...']"

Usage:
    from ingredients import parse_ingredients, fit_tfidf, transform_tfidf

    products["ingredient_list"] = products["ingredients"].apply(parse_ingredients)
    vec, X_train = fit_tfidf(train_products["ingredient_list"])   # TRAIN products only
    X_test = transform_tfidf(vec, test_products["ingredient_list"])
"""

import ast
import re

import numpy as np
import pandas as pd

# Different spellings of water collapse to one token
WATER_NAMES = {"water", "aqua", "eau", "aqua/water/eau", "water/aqua/eau", "aqua/water",
               "water/aqua", "water (aqua)", "aqua (water)", "water (aqua, eau)",
               "aqua (water, eau)", "water/eau", "eau/water", "purified water", "water/ eau/ aqua"}

# Fragments that are notes or disclaimers rather than ingredients
NOTE_PATTERNS = re.compile(
    r"^(may contain|peut contenir|\+/-|organic|certified|ingredient|contains|"
    r"step \d|please|\*|†)", re.IGNORECASE)


def _to_parts(raw):
    """Turn the stored text into a list of strings (one per list element)."""
    if not isinstance(raw, str) or not raw.strip():
        return []
    try:
        parts = ast.literal_eval(raw)
        if isinstance(parts, str):
            parts = [parts]
    except (ValueError, SyntaxError):
        parts = [raw]  # not list-like: treat the whole thing as one list
    return [p for p in parts if isinstance(p, str)]


def _drop_unmatched_brackets(text):
    """FIX 2: delete any '(' or '[' that is never closed, and any ')' or ']' that was never opened,
    so one stray bracket can't glue together (or split) the ingredients around it."""
    pairs = {")": "(", "]": "["}
    stack, drop = [], set()
    for i, ch in enumerate(text):
        if ch in "([":
            stack.append((ch, i))
        elif ch in ")]":
            if stack and stack[-1][0] == pairs[ch]:
                stack.pop()
            else:
                drop.add(i)
    drop.update(i for _, i in stack)
    return "".join(" " if i in drop else ch for i, ch in enumerate(text))


def _join_broken_parts(parts):
    """FIX 2: the raw list sometimes breaks in the MIDDLE of a bracket, e.g.
    ['..., CI 77492 (Iron', 'Oxides), Mica'] -> rejoin to '..., CI 77492 (Iron Oxides), Mica'.
    Kit headers ('Gel Essence:') always start a new piece."""
    pieces, buf = [], ""
    for part in parts:
        part = part.strip()
        if part.endswith(":"):               # kit header: close the current piece, skip header
            if buf:
                pieces.append(buf)
            buf = ""
            continue
        open_count = buf.count("(") + buf.count("[") - buf.count(")") - buf.count("]")
        if buf and open_count > 0:           # previous piece left a bracket open: glue this one on
            buf = buf + " " + part
        else:
            if buf:
                pieces.append(buf)
            buf = part
    if buf:
        pieces.append(buf)
    return pieces


def _split_commas(text):
    """Split on commas that are NOT inside (...) or [...],
    so 'Water (Aqua, Eau)' stays one ingredient."""
    out, depth, current = [], 0, []
    for i, ch in enumerate(text):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(depth - 1, 0)
        # a comma between two digits is part of a name, e.g. "1,2-hexanediol"
        digit_comma = (i > 0 and i + 1 < len(text)
                       and text[i - 1].isdigit() and text[i + 1].isdigit())
        if ch == "," and depth == 0 and not digit_comma:
            out.append("".join(current))
            current = []
        else:
            current.append(ch)
    out.append("".join(current))
    return out


def _strip_brackets(t):
    """FIX 3: remove bracketed notes, including nested ones:
    'rosa canina (rose hip) seed oil' -> 'rosa canina seed oil'
    'licorice root extract (glycyrrhiza glabra (licorice) root extract)' -> 'licorice root extract'"""
    prev = None
    while prev != t:
        prev = t
        t = re.sub(r"\([^()]*\)|\[[^\[\]]*\]|<[^<>]*>", " ", t)
    return t


def _clean_token(tok):
    t = tok.strip().lower()
    t = t.replace("\\", "/")                          # FIX 1: 'water\aqua\eau' -> 'water/aqua/eau'
    t = t.replace("’", "'").replace("´", "'")
    t = t.replace("*", "").replace("†", "").replace("‡", "").replace("°", "")
    t = _strip_brackets(t)                             # FIX 3: drop bracketed notes
    t = re.sub(r"\s+", " ", t)
    t = t.strip(" .;:-'\"")
    t = re.sub(r"^\d+(\.\d+)?\s*%\s*", "", t)          # leading "10% glycolic acid"
    t = re.sub(r"\s+\d+(\.\d+)?\s*%.*$", "", t)        # trailing "zinc oxide 4.08% sunscreen"
    # FIX 3: spelling variants of the same name
    t = re.sub(r"(\d,\d)[\s-]+(?=[a-z])", r"\1-", t)  # '1,2 hexanediol', '1,2- hexanediol' -> '1,2-hexanediol'
    t = re.sub(r"\s*/\s*", "/", t)                     # 'water / aqua' -> 'water/aqua'
    t = re.sub(r"\s+", " ", t).strip(" .;:-'\"")
    if t in {"parfum", "fragrance/parfum", "parfum/fragrance", "perfume"}:   # FIX 3: same thing
        return "fragrance"
    if t in WATER_NAMES or re.fullmatch(r"(water|aqua|eau)([\s/,()]+(water|aqua|eau))*\)?", t):
        return "water"
    return t


def parse_ingredients(raw):
    """
    Raw `ingredients` value -> sorted list of unique, cleaned ingredient names.
    Returns [] when ingredients are missing.
    """
    tokens = set()
    for part in _join_broken_parts(_to_parts(raw)):          # FIX 2: rejoin pieces split mid-bracket
        # cut off "may contain" colour lists, including the "[+/- ..." form
        part = re.split(r"may contain|peut contenir|\[?\s*\+/-", part, flags=re.IGNORECASE)[0]
        part = _drop_unmatched_brackets(part)                # FIX 2: remove stray brackets
        part = re.sub(r"\b(\d),\s+(\d-)", r"\1,\2", part)   # "1, 2-hexanediol" -> "1,2-hexanediol"
        for tok in _split_commas(part):
            t = _clean_token(tok)
            if not t or len(t) < 2 or len(t) > 80:   # empty or a whole sentence
                continue
            if NOTE_PATTERNS.match(t):
                continue
            tokens.add(t)
    return sorted(tokens)


# ---------- TF-IDF features ----------

def fit_tfidf(train_lists, min_df=20):
    """
    Fit TF-IDF on TRAINING products only. Each ingredient is one 'word'.
    min_df: drop ingredients found in fewer than this many training products.
    Returns (vectorizer, sparse matrix).
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(analyzer=lambda ingredients: ingredients, min_df=min_df)
    X = vec.fit_transform(list(train_lists))
    return vec, X


def transform_tfidf(vec, lists):
    """Apply an already-fitted vectorizer to validation/test products."""
    return vec.transform(list(lists))


def ingredient_feature_table(products, vec):
    """
    Build the hand-off table: product_id + ingredients_missing + one TF-IDF column per ingredient.
    `products` needs columns product_id and ingredient_list.
    """
    X = transform_tfidf(vec, products["ingredient_list"])
    cols = ["ingr_" + name for name in vec.get_feature_names_out()]
    table = pd.DataFrame(X.toarray(), columns=cols, index=products.index)
    table.insert(0, "ingredients_missing",
                 products["ingredient_list"].apply(len).eq(0).astype(int).values)
    table.insert(0, "product_id", products["product_id"].values)
    return table.reset_index(drop=True)
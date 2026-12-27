"""Učitavanje, čišćenje i karakteristike naslova (koriste ih sve skripte)."""
import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, MaxAbsScaler

# Ista kategorija zapisana na više načina
ISTE_KATEGORIJE = {"fridge": "Fridges", "Mobile Phone": "Mobile Phones", "CPU": "CPUs"}


def ucitaj(putanja):
    df = pd.read_csv(putanja)
    # " Category Label" ili "_Product Title" -> category_label, product_title
    df.columns = [c.strip(" _").lower().replace(" ", "_") for c in df.columns]
    return df


def ocisti(df):
    df = df.dropna(subset=["product_title", "category_label"]).copy()
    df["product_title"] = df["product_title"].astype(str).str.strip()
    df["category_label"] = (df["category_label"].astype(str).str.strip()
                            .replace(ISTE_KATEGORIJE))
    return df[df["product_title"] != ""]


def numericke(naslovi):
    """Dodatne karakteristike izračunate samo iz naslova."""
    redovi = []
    for naslov in naslovi:
        reci = naslov.split()
        redovi.append([
            len(naslov),                                      # broj karaktera
            len(reci),                                        # broj reči
            sum(z.isdigit() for z in naslov),                 # broj cifara
            len(re.findall(r"[^\w\s]", naslov)),              # specijalni znaci
            sum(r.isupper() and len(r) > 1 for r in reci),    # USB, LED...
            max((len(r) for r in reci), default=0),           # najduža reč
        ])
    return np.array(redovi, dtype=float)


def karakteristike(dodatne=True):
    """TF-IDF reči i delova reči (hvata šifre modela), plus brojevi."""
    delovi = [
        ("reci", TfidfVectorizer(ngram_range=(1, 2), min_df=2), "product_title"),
        ("znaci", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                  min_df=2), "product_title"),
    ]
    if dodatne:
        delovi.append(("broj", make_pipeline(FunctionTransformer(numericke),
                                             MaxAbsScaler()), "product_title"))
    return ColumnTransformer(delovi)

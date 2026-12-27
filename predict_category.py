"""Interaktivno testiranje modela.  Pokretanje: python predict_category.py"""
import pickle
from pathlib import Path

import pandas as pd


def main():
    putanja = Path(__file__).with_name("model.pkl")
    if not putanja.exists():
        print("Nema model.pkl. Prvo pokreni: python train_model.py")
        return
    with open(putanja, "rb") as f:  # učitavaj samo .pkl fajlove kojima veruješ
        model = pickle.load(f)

    print("Unesi naziv proizvoda (ili 'kraj' za izlaz).")
    while True:
        naslov = input("\nProizvod: ").strip()
        if naslov.lower() == "kraj":
            break
        if naslov:
            ulaz = pd.DataFrame({"product_title": [naslov]})
            print("Kategorija:", model.predict(ulaz)[0])


if __name__ == "__main__":
    main()

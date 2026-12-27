# Klasifikacija proizvoda po naslovu

Model predlaže kategoriju proizvoda na osnovu njegovog naziva.

## Pokretanje
```
python -m pip install -r requirements.txt
python train_model.py        # trenira i pravi model.pkl
python predict_category.py   # unos naziva, izlaz sa 'kraj'
```

## Struktura
| Fajl | Sadržaj |
|---|---|
| `products.csv` | podaci |
| `analiza.ipynb` | analiza, karakteristike, poređenje modela |
| `features.py` | čišćenje i karakteristike |
| `train_model.py` | trening i čuvanje modela |
| `predict_category.py` | interaktivno testiranje |

## Ključne odluke
- Koristi se samo naslov, jer je to ono što korisnik unosi. Pregledi i ocena prodavca se ne koriste.
- Ista kategorija zapisana na više načina spojena je u jednu.
- TF-IDF nad rečima i delovima reči, da se prepoznaju i šifre modela.
- Modeli se porede po macro F1, da male kategorije budu jednako važne.

## Ograničenja
Model uvek bira neku od poznatih kategorija, i za proizvod koji ne pripada nijednoj.

## Rezultati

### Podaci
Skup ima 35.311 redova i 8 kolona. Naslov nedostaje u 172 reda, a kategorija u 44. Ti redovi su uklonjeni. Spojeni su duplikati `fridge` → `Fridges`, `CPU` → `CPUs` i `Mobile Phone` → `Mobile Phones`, pa ostaje 10 kategorija.

### Poređenje modela (macro F1, unakrsna validacija na trening delu)
| Model | Samo tekst | Tekst + brojevi |
|---|---|---|
| Linear SVC | 0.9858 | **0.9859** |
| Logistic Regression | 0.9767 | 0.9764 |
| Decision Tree | 0.9652 | 0.9568 |
| Naive Bayes | 0.9492 | 0.9445 |

Izabran je **Linear SVC**. Dodatne numeričke karakteristike mu praktično ne pomažu (+0.0001), a ostalim modelima blago smanjuju rezultat. To pokazuje da najviše informacija nosi sam tekst naslova.

### Finalna evaluacija (test skup, 7.020 proizvoda)
Tačnost, preciznost, odziv i F1 (macro) su oko **0.99**. Najteže su kategorije `Freezers` i `Fridges` (F1 0.98).

### Test primeri iz zadatka
Tačno je 5 od 6. `smeg sbs8004po` je svrstan u `Dishwashers` umesto u `Fridge Freezers`. Mogući razlog je što naslov sadrži samo brend i šifru modela, bez reči koja opisuje proizvod.

### Moguća poboljšanja
- Dodati više primera sa šiframa modela.
- Upozoriti korisnika kada model nije siguran.
- Proveriti da li isti ili veoma slični naslovi postoje i u trening i u test skupu, jer to može ulepšati rezultat.

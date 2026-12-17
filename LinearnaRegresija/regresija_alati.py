import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

#Pomoćne funkcije za regresiju valence i arousala (Projekt R).

def trenirajModelRegresija(podaci, znacajke, ciljevi = ("valence_mean", "arousal_mean"), test_size = 0.2, random_state = 42, ispis = True):
    """
    Podijeli podatke 80/20, za svaki cilj nauči model i vrati tablicu rezultata, modele i predikcije.
    podaci        -- tablica sa značajkama i ocjenama (indeks = song_id)
    znacajke      -- popis stupaca koje model koristi
    ciljevi       -- stupci koje treba predvidjeti
    """

    X = podaci[znacajke].values
    X_train, X_test, idx_train, idx_test = train_test_split(
        X, podaci.index, test_size = test_size, random_state = random_state)

    modeli, predikcije, rezultati = {}, {}, []
    for cilj in ciljevi:
        y_train = podaci.loc[idx_train, cilj].values
        y_test = podaci.loc[idx_test, cilj].values

        model = make_pipeline(StandardScaler(), LinearRegression())
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        modeli[cilj] = model
        predikcije[cilj] = (y_test, y_pred)

        # Usporedba: "model" koji uvijek pogađa prosjek skupa za učenje
        y_prosjek = np.full_like(y_test, y_train.mean())
        rezultati.append({
            "dimenzija": cilj.replace("_mean", ""),
            "R² (test)": r2_score(y_test, y_pred),
            "RMSE (test)": np.sqrt(mean_squared_error(y_test, y_pred)),
            "R² (učenje)": model.score(X_train, y_train),
            "RMSE (samo prosjek)": np.sqrt(mean_squared_error(y_test, y_prosjek)),
        })

    if ispis:
        print(f"Pjesama: {len(podaci)} (učenje {len(idx_train)}, test {len(idx_test)}), značajki: {len(znacajke)}")
    rezultati = pd.DataFrame(rezultati).set_index("dimenzija").round(3)
    return rezultati, modeli, predikcije

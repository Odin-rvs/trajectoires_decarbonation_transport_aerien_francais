import numpy as np

"""Objectif : minimiser le MAE, le MSE et le RMSE, maximiser le R²."""

def validation_donnees(prediction, attendu):
    prediction = np.asarray(prediction)
    attendu = np.asarray(attendu)
    if prediction.size == 0 or attendu.size == 0:
        raise ValueError("Les listes ne peuvent pas être vides")
    if prediction.shape != attendu.shape:
        raise ValueError("Les listes doivent avoir les mêmes dimensions")
    if not np.issubdtype(attendu.dtype, np.number) or not np.issubdtype(prediction.dtype, np.number):
        raise TypeError("Les listes doivent contenir des nombres")
    if not np.all(np.isfinite(prediction)) or not np.all(np.isfinite(attendu)):
        raise ValueError("Les valeurs doivent être finies")
    return prediction, attendu

def calcul_mae(prediction, attendu):
    """
    Mesure la moyenne des écarts absolus entre les valeurs réelles
    et les valeurs prédites.
    Autrement dit, le MAE indique directement de combien ton modèle se trompe en moyenne.
    Plus le MAE est proche de 0, meilleur est le modèle.
    Contrairement au RMSE, il pénalise moins les grandes erreurs.
    """
    prediction, attendu = validation_donnees(prediction, attendu)
    return np.mean(np.abs(attendu - prediction))

def calcul_mse(prediction, attendu):
    """
    Mesure la moyenne des erreurs au carré entre les valeurs réelles et prédites.
    Pénalise fortement les grandes erreurs.
    Plus le MSE est proche de 0, meilleur est le modèle.
    """
    prediction, attendu = validation_donnees(prediction, attendu)
    prediction = prediction.astype(np.float64)
    attendu = attendu.astype(np.float64)
    mse = np.mean((attendu - prediction) ** 2)
    return mse

def calcul_rmse(mse: float):
    """
    Mesure l'ampleur des erreurs de prédiction en conservant la même
    unité que la variable prédite (euros, mètres, degrés..).
    Contrairement au MSE, il permet donc d'interpréter directement
    l'ordre de grandeur des erreurs.
    Plus le RMSE est proche de 0, meilleur est le modèle.
    Reste particulièrement sensible aux grandes erreurs.
    """
    if mse is None:
        raise ValueError("La variable mse est None")
    if mse < 0:
        raise ValueError("MSE ne peut être négative")
    return mse ** 0.5

def calcul_r2(prediction, attendu):
    """
    Mesure la capacité du modèle à prédire les valeurs réelles par rapport à une prédiction basée uniquement sur leur moyenne.
    R² = 1 : prédictions parfaites.
    R² = 0 : modèle aussi performant qu'une prédiction par la moyenne.
    R² < 0 : modèle moins performant qu'une prédiction par la moyenne.
    Plus le R² est proche de 1, meilleur est l'ajustement.
    Un R² élevé ne garantit pas une bonne généralisation.
    """
    prediction, attendu = validation_donnees(prediction, attendu)
    if prediction.size < 2 or attendu.size < 2:
        raise ValueError("Il faut au minimum deux observations")
    if prediction.ndim != 1 or attendu.ndim != 1:
        raise ValueError("Les tableaux doivent être unidimensionnels")
    prediction = prediction.astype(np.float64)
    attendu = attendu.astype(np.float64)
    numerateur = np.sum((attendu - prediction) ** 2)
    moyenne_attendu = np.mean(attendu)
    denominateur = np.sum((attendu - moyenne_attendu) ** 2)
    if denominateur == 0:
        raise ValueError("Le R² est indéfini pour des valeurs attendues constantes")
    r2 = 1 - (numerateur / denominateur)
    return r2

def calculer_metriques(prediction, attendu):
    mae = calcul_mae(prediction=prediction, attendu=attendu)
    mse = calcul_mse(prediction=prediction, attendu=attendu)
    rmse = calcul_rmse(mse=mse)
    r2 = calcul_r2(prediction=prediction, attendu=attendu)
    return mae, mse, rmse, r2

def walk_forward_validation():
    return None
"""
Métriques d'évaluation des performances d'un modèle de régression.

Objectif : minimiser le MAE, le MSE et le RMSE, maximiser le R².
"""

import numpy as np


def validation_donnees(prediction, attendu):
    """
    Convertit et valide les données nécessaires au calcul des métriques.

    Args:
        prediction (array_like): Valeurs prédites par le modèle.
        attendu (array_like): Valeurs réelles de référence.

    Returns:
        tuple[np.ndarray, np.ndarray]: Tableaux NumPy contenant
            respectivement les prédictions et les valeurs attendues.

    Raises:
        ValueError: Si les tableaux sont vides, de formes différentes
            ou contiennent des valeurs non finies.
        TypeError: Si les tableaux ne contiennent pas de données numériques.

    Notes:
        La conversion est réalisée avec numpy.asarray.
        Les tableaux peuvent être multidimensionnels, à condition
        qu'ils possèdent la même forme.
        Les nombres complexes sont acceptés par cette validation.
    """
    prediction = np.asarray(prediction)
    attendu = np.asarray(attendu)

    if prediction.size == 0 or attendu.size == 0:
        raise ValueError("Les listes ne peuvent pas être vides")

    if prediction.shape != attendu.shape:
        raise ValueError("Les listes doivent avoir les mêmes dimensions")

    if (
        not np.issubdtype(attendu.dtype, np.number)
        or not np.issubdtype(prediction.dtype, np.number)
    ):
        raise TypeError("Les listes doivent contenir des nombres")

    if (
        not np.all(np.isfinite(prediction))
        or not np.all(np.isfinite(attendu))
    ):
        raise ValueError("Les valeurs doivent être finies")

    return prediction, attendu


def calcul_mae(prediction, attendu):
    """
    Calcule l'erreur absolue moyenne (Mean Absolute Error).

    Args:
        prediction (array_like): Valeurs prédites par le modèle.
        attendu (array_like): Valeurs réelles de référence.

    Returns:
        np.float64: Moyenne des écarts absolus entre les valeurs
            attendues et les valeurs prédites.

    Raises:
        ValueError: Si les données sont vides, de formes différentes
            ou contiennent des valeurs non finies.
        TypeError: Si les données ne sont pas numériques.

    Notes:
        Les tableaux sont convertis en float64 avant les calculs
        afin de limiter les risques de dépassement de capacité
        liés aux opérations sur les entiers.
        Le MAE conserve la même unité que la variable prédite.
        Il est moins sensible aux grandes erreurs que le RMSE.
        Une valeur proche de zéro indique de faibles erreurs.
    """
    prediction, attendu = validation_donnees(prediction, attendu)

    prediction = prediction.astype(np.float64)
    attendu = attendu.astype(np.float64)

    return np.mean(np.abs(attendu - prediction))


def calcul_mse(prediction, attendu):
    """
    Calcule l'erreur quadratique moyenne (Mean Squared Error).

    Args:
        prediction (array_like): Valeurs prédites par le modèle.
        attendu (array_like): Valeurs réelles de référence.

    Returns:
        np.float64: Moyenne des carrés des écarts entre les valeurs
            attendues et les valeurs prédites.

    Raises:
        ValueError: Si les données sont vides, de formes différentes
            ou contiennent des valeurs non finies.
        TypeError: Si les données ne sont pas numériques.

    Notes:
        Les tableaux sont convertis en float64 avant les calculs
        afin de limiter les risques de dépassement de capacité
        liés aux opérations sur les entiers.
        Le MSE pénalise fortement les grandes erreurs.
        Son unité correspond au carré de celle de la variable prédite.
        Une valeur proche de zéro indique de faibles erreurs.
    """
    prediction, attendu = validation_donnees(prediction, attendu)

    prediction = prediction.astype(np.float64)
    attendu = attendu.astype(np.float64)

    mse = np.mean((attendu - prediction) ** 2)

    return mse


def calcul_rmse(mse: float):
    """
    Calcule la racine de l'erreur quadratique moyenne (RMSE).

    Args:
        mse (float): Erreur quadratique moyenne préalablement calculée.

    Returns:
        float: Racine carrée du MSE.

    Raises:
        ValueError: Si mse vaut None, est non fini ou strictement négatif.
        TypeError: Si le type de mse est incompatible avec les
            opérations numériques utilisées.

    Notes:
        Le RMSE conserve la même unité que la variable prédite,
        contrairement au MSE.
        Il permet d'interpréter directement l'ordre de grandeur
        des erreurs de prédiction.
        Il reste particulièrement sensible aux grandes erreurs.
        Une valeur proche de zéro indique de faibles erreurs.
    """
    if mse is None:
        raise ValueError("La variable mse est None")

    if not np.isfinite(mse):
        raise ValueError("Le MSE doit être fini")

    if mse < 0:
        raise ValueError("MSE ne peut être négative")

    return mse ** 0.5


def calcul_r2(prediction, attendu):
    """
    Calcule le coefficient de détermination R².

    Args:
        prediction (array_like): Valeurs prédites par le modèle.
        attendu (array_like): Valeurs réelles de référence.

    Returns:
        np.float64: Coefficient de détermination R², dont la valeur
            maximale théorique est 1 et qui peut être négatif.

    Raises:
        ValueError: Si les données sont vides, de formes différentes,
            contiennent des valeurs non finies, ne sont pas
            unidimensionnelles, contiennent moins de deux observations
            ou si les valeurs attendues sont constantes après conversion.
        TypeError: Si les données ne sont pas numériques.

    Notes:
        Les tableaux sont convertis en float64 avant les calculs
        afin de limiter les risques de dépassement de capacité
        liés aux opérations sur les entiers.

        Le R² compare les erreurs du modèle à celles d'une prédiction
        basée uniquement sur la moyenne des valeurs attendues.

        R² = 1 : prédictions parfaites.
        R² = 0 : performance équivalente à une prédiction par la moyenne.
        R² < 0 : performance inférieure à une prédiction par la moyenne.

        Un R² élevé ne garantit pas une bonne généralisation du modèle
        sur des données non utilisées pendant son entraînement.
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
        raise ValueError(
            "Le R² est indéfini pour des valeurs attendues constantes"
        )

    r2 = 1 - (numerateur / denominateur)

    return r2


def calculer_metriques(prediction, attendu):
    """
    Calcule l'ensemble des métriques d'évaluation du modèle.

    Args:
        prediction (array_like): Valeurs prédites par le modèle.
        attendu (array_like): Valeurs réelles de référence.

    Returns:
        tuple[float, float, float, float]: Métriques retournées
            dans l'ordre suivant : MAE, MSE, RMSE et R².

    Raises:
        ValueError: Si les données ne satisfont pas les conditions
            nécessaires au calcul des métriques.
        TypeError: Si les données ne sont pas numériques.

    Notes:
        Le RMSE est calculé à partir du MSE déjà obtenu,
        évitant ainsi de recalculer cette métrique.
        La validation des données est effectuée séparément
        par les fonctions calcul_mae, calcul_mse et calcul_r2.
        Les données doivent satisfaire les contraintes du R²,
        notamment être unidimensionnelles et contenir au moins
        deux observations.
    """
    mae = calcul_mae(prediction=prediction, attendu=attendu)
    mse = calcul_mse(prediction=prediction, attendu=attendu)
    rmse = calcul_rmse(mse=mse)
    r2 = calcul_r2(prediction=prediction, attendu=attendu)

    return mae, mse, rmse, r2


def walk_forward_validation():
    """
    Fonction destinée à la validation chronologique d'un modèle.

    Returns:
        None: Fonction non implémentée.

    Notes:
        La méthode Walk Forward Validation consiste à entraîner
        et évaluer successivement un modèle sur des fenêtres
        temporelles, en respectant l'ordre chronologique des données.
    """
    return None
import pandas as pd
import numpy as np


def calcul_linear_line_a_b(
    df: pd.DataFrame,
    colonne_ordonnee: str,
    colonne_abscisse: str,
    n: int = -1,
) -> tuple[float, float]:
    """
    Calcule les coefficients de la droite passant par deux observations.

    Args:
        df (pd.DataFrame): DataFrame contenant les observations.
        colonne_ordonnee (str): Nom de la colonne des ordonnées.
        colonne_abscisse (str): Nom de la colonne des abscisses.
        n (int, optional): Indice positionnel du deuxième point.
            Par défaut, -1 désigne la dernière observation.

    Returns:
        tuple[float, float]: Pente a et ordonnée à l'origine b.

    Raises:
        ValueError: Si le DataFrame est vide ou les abscisses identiques.
        IndexError: Si l'indice n est hors des limites autorisées.
        KeyError: Si une colonne demandée est absente.

    Notes:
        Le premier point correspond toujours à la première observation.
        Contrairement à une régression linéaire, cette méthode ignore
        toutes les observations intermédiaires.
    """
    if df.empty:
        raise ValueError("Le DataFrame est vide.")

    if n < -1 or n >= len(df):
        raise IndexError(
            "n doit être compris entre -1 et le nombre de lignes moins 1."
        )

    x1, y1 = df[colonne_abscisse].iloc[0], df[colonne_ordonnee].iloc[0]
    x2, y2 = df[colonne_abscisse].iloc[n], df[colonne_ordonnee].iloc[n]

    if x2 == x1:
        raise ValueError("Les deux abscisses doivent être différentes.")

    a = (y2 - y1) / (x2 - x1)
    b = y1 - a * x1

    return a, b


def coeff_linear_regression(
    df: pd.DataFrame,
    colonne_ordonnee: str,
    colonne_abscisse: str,
    first_index: int = 0,
    last_index: int | None = None,
    step: int = 1,
) -> tuple[float, float]:
    """
    Calcule les coefficients d'une régression linéaire par moindres carrés.

    Args:
        df (pd.DataFrame): DataFrame contenant les observations.
        colonne_ordonnee (str): Nom de la variable dépendante (y).
        colonne_abscisse (str): Nom de la variable indépendante (x).
        first_index (int, optional): Indice de début inclus. Par défaut, 0.
        last_index (int | None, optional): Indice de fin exclu.
            Si None, la sélection s'étend jusqu'à la dernière observation.
        step (int, optional): Pas de sélection des observations.
            Par défaut, 1.

    Returns:
        tuple[float, float]: Pente a et ordonnée à l'origine b
            de la droite de régression.

    Raises:
        ValueError: Si le pas est non positif, si moins de deux
            abscisses distinctes sont disponibles ou si les
            coefficients obtenus ne sont pas finis.
        KeyError: Si une colonne demandée est absente.

    Notes:
        Utilise numpy.polyfit avec un polynôme de degré 1.
        La méthode minimise la somme des carrés des résidus.
        La sélection repose sur les positions des lignes, et non
        sur les valeurs des abscisses.
    """
    if step <= 0:
        raise ValueError("Le pas doit être strictement positif.")

    abscisse = df[colonne_abscisse].iloc[first_index:last_index:step]

    if abscisse.nunique() < 2:
        raise ValueError(
            "Au moins deux abscisses distinctes sont nécessaires."
        )

    ordonnee = df[colonne_ordonnee].iloc[first_index:last_index:step]

    a, b = np.polyfit(abscisse, ordonnee, 1)

    if not np.isfinite(a) or not np.isfinite(b):
        raise ValueError("Les coefficients doivent être finis.")

    return a, b


def prediction_wth_linear_regression(
    df: pd.DataFrame,
    a: float,
    b: float,
    nom_colonne_abscisse: str,
    final_value: float,
    nb_valeurs: int,
    starting_index: int = -1,
    inclure_depart: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Génère des prédictions à partir d'une droite de régression linéaire.

    Args:
        df (pd.DataFrame): DataFrame contenant les abscisses de référence.
        a (float): Pente de la droite.
        b (float): Ordonnée à l'origine.
        nom_colonne_abscisse (str): Nom de la colonne des abscisses.
        final_value (float): Dernière abscisse à générer, toujours incluse.
        nb_valeurs (int): Nombre total de prédictions à générer.
        starting_index (int, optional): Indice positionnel de départ
            après tri croissant des abscisses. Par défaut, -1.
        inclure_depart (bool, optional): Inclut l'abscisse de départ
            dans les prédictions si True. Par défaut, False.

    Returns:
        tuple[np.ndarray, np.ndarray]: Tableau des abscisses générées
            et tableau des ordonnées prédites.

    Raises:
        TypeError: Si nb_valeurs n'est pas un entier ou si
            final_value n'est pas d'un type numérique accepté.
        ValueError: Si les coefficients ou la valeur finale ne sont
            pas finis, ou si le nombre de valeurs est insuffisant.
        IndexError: Si l'indice de départ est hors des limites.
        KeyError: Si la colonne demandée est absente.

    Notes:
        Les abscisses sont uniformément espacées grâce à numpy.linspace.
        Les prédictions sont calculées selon l'équation y = ax + b.
        La fonction ne recalcule pas les coefficients de régression.
        Les valeurs manquantes ne sont pas automatiquement traitées.
    """
    if not isinstance(nb_valeurs, int):
        raise TypeError("Le nombre de valeurs doit être un entier.")

    if nb_valeurs <= 0:
        raise ValueError("Le nombre de valeurs doit être strictement positif.")

    if inclure_depart and nb_valeurs < 2:
        raise ValueError(
            "Au moins deux valeurs sont nécessaires pour inclure "
            "le départ et l'arrivée."
        )

    if not np.isfinite(a):
        raise ValueError("Le coefficient a doit être fini.")

    if not np.isfinite(b):
        raise ValueError("Le coefficient b doit être fini.")

    if not isinstance(final_value, (int, float, np.int64, np.float64)):
        raise TypeError("final_value doit être un nombre.")

    if not np.isfinite(final_value):
        raise ValueError("final_value doit être finie.")

    serie = df[nom_colonne_abscisse].sort_values()

    if inclure_depart:
        abscisses_suivantes = np.linspace(
            serie.iloc[starting_index],
            final_value,
            nb_valeurs,
        )
    else:
        abscisses_suivantes = np.linspace(
            serie.iloc[starting_index],
            final_value,
            nb_valeurs + 1,
        )[1:]

    return abscisses_suivantes, a * abscisses_suivantes + b
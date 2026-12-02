"""
Calcul des émissions du transport aérien selon différents scénarios
de consommation énergétique et de décarbonation des carburants.

La méthodologie repose sur trois étapes :
    1. Estimation du trafic aérien à partir des projections de PIB.
    2. Estimation de la consommation énergétique à partir du trafic.
    3. Calcul des émissions en analyse du cycle de vie (ACV)
       selon le mix énergétique et les intensités carbone des carburants.

Ce module intervient dans la troisième étape.
"""

import pandas as pd


def calcul_emissions(
    df: pd.DataFrame,
    choix_user: dict,
    nom_colonne_energie,
):
    """
    Calcule les émissions en analyse du cycle de vie (ACV)
    à partir de la consommation énergétique et du mix de carburants.

    Args:
        df (pd.DataFrame): DataFrame contenant les consommations
            énergétiques historiques ou prédites.
        choix_user (dict): Dictionnaire des hypothèses du scénario.
            Clés disponibles :
                - proportion_saf : part énergétique des SAF,
                  exprimée entre 0 et 1. Par défaut, 0.3.
                - indice_carbone_kerosene : intensité carbone
                  du kérosène. Par défaut, 89.
                - indice_carbone_saf : intensité carbone
                  des SAF. Par défaut, 70.
        nom_colonne_energie (str): Nom de la colonne contenant
            la consommation énergétique.

    Returns:
        pd.DataFrame: copie du DataFrame original contenant la colonne "em_acv",
            correspondant aux émissions calculées en cycle de vie.

    Raises:
        KeyError: Si la colonne énergétique demandée est absente
            du DataFrame.

    Notes:
        Les émissions sont calculées en multipliant la consommation
        énergétique par l'intensité carbone moyenne pondérée
        des carburants.

        Les unités de consommation énergétique et d'intensité
        carbone doivent être compatibles.

        Le DataFrame original n'est pas modifié.
        La colonne "em_acv" est créée ou remplacée dans la copie.

        Les hypothèses du scénario ne sont pas explicitement validées.
        La proportion de SAF est considérée comme exogène.
        Le modèle ne tient pas compte de l'élasticité-prix des SAF
        ni des contraintes liées à leur disponibilité.
    """
    df = df.copy()
    energy = df[nom_colonne_energie]

    proportion_saf = choix_user.get("proportion_saf", 0.3)
    indice_carbone_kerosene = choix_user.get(
        "indice_carbone_kerosene", 89
    )
    indice_carbone_saf = choix_user.get("indice_carbone_saf", 70)

    df["em_acv"] = energy * (
        (1 - proportion_saf) * indice_carbone_kerosene
        + proportion_saf * indice_carbone_saf
    )

    return df
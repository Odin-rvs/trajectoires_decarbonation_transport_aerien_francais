import pandas as pd
import numpy as np
from typing import Literal


def overview_dataframe(df:pd.DataFrame) -> None:
    """Affiche un diagnostic exploratoire du DataFrame.

    Permet d'identifier les valeurs manquantes, les types de données
    et la structure du jeu de données avant son nettoyage.

    Args:
        df: DataFrame à examiner.
    """
    print(f"5 premières lignes :\n{df.head()}\n")
    print(f"Dimensions :\n{df.shape}\n")
    print(f"Types :\n{df.dtypes}\n")
    print(f"Valeurs manquantes :\n{df.isna().sum()}\n")
    print("Infos globales :\n")
    df.info()

def convertir_format_large_en_long(df: pd.DataFrame) -> pd.DataFrame:
    """Convertit un DataFrame annuel du format large au format long.
    
    Cette fonction est spécifique aux données annuelles, 
    pas à tous les DataFrames au format large.
    La première colonne doit contenir les noms des indicateurs,
    et les colonnes suivantes doivent représenter les années.
    Cette transformation facilite les analyses temporelles.

    Args:
        df: DataFrame au format large.

    Returns:
        DataFrame contenant une ligne par année et une colonne
        par indicateur, avec les années converties en entiers.

    Raises:
        ValueError: Si aucune colonne n'est présente, si les
            indicateurs sont dupliqués ou si les années ne
            peuvent pas être converties en entiers.
    """
    if len(df.columns) == 0:
        raise ValueError("Le DataFrame ne contient aucune colonne.")
    df = df.set_index(df.columns[0]).T
    if not df.columns.is_unique:
        raise ValueError("Les noms des colonnes doivent être uniques.")
    nom_colonne_annee = df.columns.name
    df = df.reset_index(names=nom_colonne_annee)
    df.columns.name = None
    df[nom_colonne_annee] = df[nom_colonne_annee].astype("int64")
    return df



def etendre_dataframe(df:pd.DataFrame, nom_colonne_abscisse:str, 
                    nom_colonne_ordonnee:str, liste_abscisse:list, 
                    liste_ordonnee:list ) -> pd.DataFrame:

    """Étend un DataFrame en ajoutant de nouvelles observations.

    Permet notamment de prolonger une série historique avec
    des valeurs prédites.

    Args:
        df: DataFrame initial.
        nom_colonne_abscisse: Colonne de la variable indépendante.
        nom_colonne_ordonnee: Colonne de la variable dépendante.
        liste_abscisse: Nouvelles valeurs de la variable indépendante.
        liste_ordonnee: Nouvelles valeurs de la variable dépendante.

    Returns:
        DataFrame étendu avec un index réinitialisé.

    Raises:
        TypeError: Si les noms des colonnes ne sont pas des chaînes.
        KeyError: Si une colonne demandée est absente.
        ValueError: Si les colonnes sont identiques ou si les
                    listes ont des longueurs différentes.

    Notes:
        Le DataFrame initial n'est pas modifié.
        Les autres colonnes reçoivent des valeurs manquantes
        pour les nouvelles observations.
    """
    if nom_colonne_abscisse == nom_colonne_ordonnee:
        raise ValueError("Les deux colonnes doivent être distinctes.")
    validate_columns(df, nom_colonne_abscisse, nom_colonne_ordonnee)
    extension = pd.DataFrame({
        nom_colonne_abscisse:liste_abscisse,
        nom_colonne_ordonnee:liste_ordonnee,
    })
   
    return pd.concat([df,extension], ignore_index=True)


def agreger_trafic_mensuel(df_traffic: pd.DataFrame, dico_nom_colonnes: dict[str, str]) -> pd.DataFrame:
    
    """Agrège les données de trafic aérien intérieur métropolitain par mois.

    Seules les liaisons radiales (MET_RAD) et transversales (MET_TRA)
    sont conservées afin de limiter l'analyse au périmètre métropolitain.

    Args:
        df_traffic: Données brutes de trafic aérien issues des fichiers LSN.
        dico_nom_colonnes: Correspondance entre les noms de colonnes
            d'origine et les noms utilisés dans le projet.

    Returns:
        DataFrame contenant les indicateurs de trafic cumulés par mois,
        avec la colonne ANMOIS au format datetime.

    Raises:
        ValueError: Si aucune liaison admissible n'est présente,
            si des données sont manquantes, si les noms de colonnes
            sont dupliqués ou si les dates sont invalides.
        TypeError: Si les indicateurs à agréger ne sont pas numériques
            ou si le dictionnaire de renommage est invalide.
        KeyError: Si une colonne requise est absente.
    """

    # Exclut les liaisons hors métropole pour conserver un périmètre
    # géographique cohérent avec les données d'émissions étudiées.
    df_trafic_filtre = df_traffic[df_traffic["LSN_FSC"].isin(["MET_RAD","MET_TRA"])]
    if df_trafic_filtre.empty:
        raise ValueError("Aucune liaison intérieure métropolitaine disponible.")
    df_trafic_filtre = df_trafic_filtre.drop(columns=["LSN_1","LSN_2","LSN_2_CONT","LSN_DRT","LSN_FRP","LSN_SEG"])
    df_trafic_filtre = renommer_colonnes(df_trafic_filtre,dico_nom_colonnes=dico_nom_colonnes)

    colonnes = ["ANMOIS", "PASSAGERS", "PASSAGERS_KM",
            "PASSAGERS_EQUIVALENTS", "PASSAGERS_EQUIVALENTS_KM",
            "MARCHANDISES_TONNES_KM"]

    if df_trafic_filtre[colonnes].isna().any().any():
        raise ValueError("Des données nécessaires à l'agrégation sont manquantes.")
    colonnes_numeriques = [c for c in colonnes if c!="ANMOIS"]
    if not df_trafic_filtre[colonnes_numeriques].dtypes.apply(pd.api.types.is_numeric_dtype).all():
        raise TypeError("Les colonnes doivent être de type numérique")
    df_trafic_mensuel = df_trafic_filtre.groupby("ANMOIS").agg(
        PASSAGERS_TOT = ("PASSAGERS","sum"),
        PASSAGERS_KM_TOT = ("PASSAGERS_KM","sum"),
        PASSAGERS_EQUIVALENTS_TOT = ("PASSAGERS_EQUIVALENTS","sum"),
        PASSAGERS_EQUIVALENTS_KM_TOT = ("PASSAGERS_EQUIVALENTS_KM","sum"),
        MARCHANDISES_TONNES_KM_TOT = ("MARCHANDISES_TONNES_KM","sum"),
    ).reset_index()
    df_trafic_mensuel["ANMOIS"] = pd.to_datetime(df_trafic_mensuel["ANMOIS"],format="%Y%m",errors="raise")
    return df_trafic_mensuel


        

def renommer_colonne(
    df: pd.DataFrame,
    nouveau_nom: str,
    ancien_nom: str | None = None,
    numero_colonne: int | None = None,
) -> pd.DataFrame:
    """Renomme une colonne identifiée par son nom ou sa position.

    Args:
        df: DataFrame à traiter.
        nouveau_nom: Nouveau nom de la colonne.
        ancien_nom: Nom actuel de la colonne.
        numero_colonne: Position de la colonne. Les indices négatifs
            sont acceptés.

    Returns:
        DataFrame contenant la colonne renommée.

    Raises:
        ValueError: Si aucun ou les deux modes de sélection sont
            renseignés, ou si le renommage crée un doublon.
        IndexError: Si la position est hors limites.
        KeyError: Si la colonne demandée est absente.
        TypeError: Si les noms de colonnes ne sont pas des chaînes.

    Notes:
        Le DataFrame initial n'est pas modifié.
    """
    if (ancien_nom is None) == (numero_colonne is None):
        raise ValueError("Renseigner uniquement un nom ou une position.")

    if numero_colonne is not None:
        if not -len(df.columns) <= numero_colonne < len(df.columns):
            raise IndexError("Position de colonne hors limites.")

        ancien_nom = df.columns[numero_colonne]

    return renommer_colonnes(df, {ancien_nom: nouveau_nom})

def renommer_colonnes(
    df: pd.DataFrame,
    dico_nom_colonnes: dict[str, str],
) -> pd.DataFrame:
    """Renomme plusieurs colonnes en garantissant l'unicité de leurs noms.

    Args:
        df: DataFrame à traiter.
        dico_nom_colonnes: Correspondance entre les anciens
            et les nouveaux noms des colonnes.

    Returns:
        DataFrame contenant les colonnes renommées.

    Raises:
        TypeError: Si le dictionnaire est invalide ou si ses clés
            ou ses valeurs ne sont pas des chaînes de caractères.
        KeyError: Si une colonne à renommer est absente.
        ValueError: Si le DataFrame obtenu contient des noms dupliqués.

    Notes:
        Le DataFrame initial n'est pas modifié.
    """
    if not isinstance(dico_nom_colonnes, dict):
        raise TypeError("Un dictionnaire de renommage est attendu.")

    for ancien_nom, nouveau_nom in dico_nom_colonnes.items():
        if not isinstance(ancien_nom, str):
            raise TypeError(f"Nom d'origine invalide : {ancien_nom!r}")

        if not isinstance(nouveau_nom, str):
            raise TypeError(f"Nouveau nom invalide : {nouveau_nom!r}")

        if ancien_nom not in df.columns:
            raise KeyError(f"Colonne absente : {ancien_nom!r}")

    df = df.rename(columns=dico_nom_colonnes)

    if not df.columns.is_unique:
        raise ValueError("Les noms des colonnes doivent être uniques.")

    return df

def enrichir_df_avec_trafic_annuel(dic_df_traffic:dict,dic_nom_colonnes:dict,nom_colonne_sum:str,
                                        nom_colonne_annee_df_ref:str,df_ref:pd.DataFrame,annee_depart:int,annee_finale:int,
                                        operation:Literal["sum","mean"]="sum"):
    """
    Fusionne un DataFrame de référence avec des données de trafic aérien
    agrégées par année sur un intervalle donné.

    Args:
        dic_df_traffic (dict[int, pd.DataFrame]): DataFrames de trafic
            associés à leurs années respectives.
        dic_nom_colonnes (dict[str, str]): Correspondance entre les anciens
            et les nouveaux noms des colonnes.
        nom_colonne_sum (str): Nom de la colonne à agréger.
        nom_colonne_annee_df_ref. (str): Nom de la colonne contenant les années dans le df_ref.
        df_ref (pd.DataFrame): DataFrame de référence.
        annee_depart (int): Première année incluse dans l'analyse.
        annee_finale (int): Dernière année incluse dans l'analyse.
        operation (Literal["sum", "mean"], optional): Opération
            d'agrégation annuelle. Par défaut, "sum".

    Returns:
        pd.DataFrame: DataFrame de référence filtré sur la période demandée,
            enrichi des données de trafic agrégées par année.

    Raises:
        TypeError: Si l'opération n'est pas une chaîne de caractères
            ou si la colonne à agréger n'est pas numérique.
        ValueError: Si l'intervalle est invalide, l'opération non autorisée,
            ou des valeurs manquantes détectées.
        KeyError: Si une colonne requise ou une année du dictionnaire est absente.

    Notes:
        Les DataFrames de trafic situés hors de l'intervalle sont ignorés.
        Le DataFrame de référence original n'est pas modifié.
        L'index du DataFrame retourné est réinitialisé.
    """
    if annee_depart>annee_finale:
        raise ValueError("L'année finale doit être supérieure ou égale à l'année de départ")
    if operation not in ("sum","mean"):
        raise ValueError("operation doit être 'sum' ou 'mean'")
    
    dico_sum = {}
    for k,v in dic_df_traffic.items():
        if not isinstance(k,(int,np.integer)):
            raise TypeError("Les clés de dic_df_traffic doivent être des années entières.")
        if not annee_depart<=k<=annee_finale:
            continue
        temp=agreger_trafic_mensuel(df_traffic=v,dico_nom_colonnes=dic_nom_colonnes)
        dico_sum[k]=temp[nom_colonne_sum].agg(operation,skipna=False)

    
    df_mix = df_ref[df_ref[nom_colonne_annee_df_ref].between(annee_depart,annee_finale)].copy().reset_index(drop=True)
    if df_mix.empty:
        raise ValueError("Le dataframe df_mix ne peut être vide. Aucune donnée sur cette période.")
    annees_manquantes = set(df_mix[nom_colonne_annee_df_ref]) - dico_sum.keys()
    if annees_manquantes:
        raise KeyError(f"Années absentes de dico_sum : {annees_manquantes}")
    df_mix[nom_colonne_sum] = df_mix[nom_colonne_annee_df_ref].map(dico_sum)
    if df_mix.isna().any().any():
        raise ValueError("Il ne doit pas y avoir de valeurs manquantes ou invalides dans df_mix")

    return df_mix

def conversion_base_100(df:pd.DataFrame,nom_colonne_annee:str,
                        nom_colonne:str,annee_reference:int,
                        annee_finale:int) -> pd.DataFrame:
    """
    Convertit les valeurs d'une colonne en indices base 100 sur une
    période donnée, à partir d'une année de référence.

    Args:
        df (pd.DataFrame): DataFrame contenant les données à convertir.
        nom_colonne_annee (str): Nom de la colonne contenant les années.
        nom_colonne (str): Nom de la colonne numérique à convertir.
        annee_reference (int): Année de référence correspondant à l'indice 100.
        annee_finale (int): Dernière année de la période étudiée.

    Returns:
        pd.DataFrame: DataFrame filtré sur la période demandée, trié
            par année et contenant les valeurs converties en base 100.

    Raises:
        ValueError: Si la période est invalide ou ne contient aucune donnée.
        ValueError: Si l'année de référence est absente.
        ValueError: Si la colonne à convertir contient des valeurs manquantes.
        ValueError: Si la valeur de référence est nulle.
        TypeError: Si la colonne à convertir n'est pas numérique.
        KeyError: Si une colonne demandée est absente du DataFrame.

    Notes:
        La conversion repose sur la formule :
            indice = (valeur / valeur_reference) * 100.

        Les bornes de la période sont inclusives.
        Le DataFrame d'origine n'est pas modifié.
    """
    if annee_finale < annee_reference:
        raise ValueError("La dernière année doit être supérieure ou égale à la première.")
    df_tp = df[df[nom_colonne_annee].between(annee_reference,annee_finale)].copy()
    if df_tp.empty:
        raise ValueError("Aucune donnée sur cette période.")
    df_tp = df_tp.sort_values(nom_colonne_annee)
    if df_tp[nom_colonne_annee].iloc[0] != annee_reference: # Au cas où between prend celle d'après si l'année initiale est absente.
        raise ValueError("Année de référence absente.")
    if not pd.api.types.is_numeric_dtype(df_tp[nom_colonne]):
        raise TypeError("La colonne doit contenir des valeurs numériques")
    if df_tp[nom_colonne].isna().any():
            raise ValueError("Il ne doit pas y avoir de valeurs manquantes dans la colonne convertie")
    valeur_reference=df_tp[nom_colonne].iloc[0]
    if valeur_reference == 0:
        raise ValueError("La valeur initiale ne peut être nulle")
    df_tp[nom_colonne]=df_tp[nom_colonne]*100/valeur_reference 
    return df_tp
        

def preparer_df_energy_ocde(df:pd.DataFrame,domestic_aviation:bool=False)->pd.DataFrame:
    
    """
    Prépare les données énergétiques de l'OCDE en sélectionnant
    les colonnes utiles et, éventuellement, en agrégeant les données
    relatives à l'aviation domestique.

    Args:
        df (pd.DataFrame): DataFrame source des données énergétiques.
        domestic_aviation (bool, optional): Si True, filtre les
            classifications A et C et agrège les observations par
            période. Sinon, conserve uniquement les colonnes utiles.
            Par défaut, False.

    Returns:
        pd.DataFrame: DataFrame contenant les colonnes sélectionnées
            ou les observations agrégées par période (OBS_TOT_AN).

    Raises:
        ValueError: Si aucune donnée ne correspond au filtrage.
        ValueError: Si les unités sont différentes ou manquantes.
        ValueError: Si des observations sont manquantes.
        TypeError: Si la colonne OBS_VALUE n'est pas numérique.
        KeyError: Si une colonne requise est absente.

    Notes:
        Les vérifications de validité des observations et des unités
        sont uniquement effectuées lorsque domestic_aviation vaut True.

        L'agrégation est réalisée par somme des observations.

        Le DataFrame d'origine n'est pas modifié.
    """
    
    if not domestic_aviation:
        df = df[["UNIT_MEASURE","ENERGY_USE","TIME_PERIOD","OBS_VALUE","CLASSIFICATION"]]
        
        return df
    
    df = df.loc[df["CLASSIFICATION"].isin(["A","C"]),["TIME_PERIOD","OBS_VALUE","UNIT_MEASURE"]]

    if df.empty:
        raise ValueError("Le DataFrame est vide.")
    
    if df["UNIT_MEASURE"].nunique(dropna=False)!=1 or df["UNIT_MEASURE"].isna().any():
        raise ValueError("Les unités doivent être identiques et renseignées.")
    if not pd.api.types.is_numeric_dtype(df["OBS_VALUE"]):
        raise TypeError("La colonne OBS_VALUE doit contenir des nombres.")
    if df["OBS_VALUE"].isna().any():
            raise ValueError("Toutes les valeurs de OBS_VALUE doivent être renseignées")
    
    return df.groupby("TIME_PERIOD", as_index=False).agg(OBS_TOT_AN = ("OBS_VALUE","sum"))

def validate_columns(df,*colonnes):
    """
    Vérifie l'existence des colonnes demandées dans un DataFrame.

    Args:
        df (pd.DataFrame): DataFrame à vérifier.
        *colonnes (str): Noms des colonnes à valider.

    Returns:
        None: Si toutes les colonnes sont valides.

    Raises:
        TypeError: Si un nom de colonne n'est pas une chaîne de caractères.
        KeyError: Si une colonne demandée est absente du DataFrame.

    Notes:
        Le DataFrame n'est pas modifié.
        Si aucune colonne n'est fournie, aucune vérification n'est effectuée.
    """
    for colonne in colonnes:
        if not isinstance(colonne,str):
            raise TypeError("Le nom doit être une string")
        if colonne not in df.columns:
            raise KeyError(f"Colonne absente : {colonne}")
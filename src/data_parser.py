import pandas as pd
import numpy as np
from typing import Literal


def overview_dataframe(df:pd.DataFrame):
    print(f"5 premières lignes :\n{df.head()}\n")
    print(f"Dimensions :\n{df.shape}\n")
    print(f"Types :\n{df.dtypes}\n")
    print(f"Valeurs manquantes :\n{df.isna()}\n")
    print("Infos globales :\n")
    print(f"{df.info()}\n")

def arranger_dataframe_format_large(df) -> pd.DataFrame:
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


def calcul_linear_line_a_b(df:pd.DataFrame, colonne_ordonnee:str, colonne_abcisse:str, n:int=-1):
    """Calcule la droite passant exactement par deux points, mais ignore toutes les autres observations."""
    if df.empty:
        raise ValueError("Le DataFrame est vide.")
    if n<-1 or n>=len(df):
        raise IndexError("n doit être supérieur ou égal à -1 et strictement inférieur au nombre de lignes de df.")
    x1,y1 = df[colonne_abcisse].iloc[0], df[colonne_ordonnee].iloc[0]
    x2,y2 = df[colonne_abcisse].iloc[n], df[colonne_ordonnee].iloc[n]
    if x2==x1:
        raise ValueError("x2 et x1 ne peuvent être égaux")
    else:
        a = (y2-y1)/(x2-x1)
        b= y1 - a*x1
        return a,b


def coeff_linear_regression(df:pd.DataFrame, colonne_ordonnee:str, colonne_abcisse:str, 
                            first_index:int=0, last_index:int | None=None, step:int=1):
    if step<=0:
        raise ValueError("Le step doit être strictement positif")
    abcisse = df[colonne_abcisse].iloc[first_index:last_index:step]
    if abcisse.nunique()<2:
        raise ValueError("Il doit y avoir au moins deux abcisses différentes pour établir la pente de de la droite ")
    ordonnee =  df[colonne_ordonnee].iloc[first_index:last_index:step]

    a,b = np.polyfit(abcisse,ordonnee,1)

    if not np.isfinite(a) or not np.isfinite(b):
        raise ValueError("Les coefficients doivent être finis.")
    return a,b


def prediction_wth_linear_regression(df:pd.DataFrame, a:float,b:float, nom_colonne_abcisse:str, final_value:float, nb_valeurs:int,starting_index:int=-1,inclure_depart:bool = False):
    
    if not isinstance(nb_valeurs,int):
        raise TypeError("Le nombre de valeurs doit être un entier")
    if inclure_depart and nb_valeurs < 2:
        raise ValueError("Il faut au moins deux valeurs pour inclure le départ et l'arrivée.")
    if not np.isfinite(a) :
        raise ValueError("Coefficient a invalide car non fini")
    if not np.isfinite(b):
        raise ValueError("Coefficient b invalide car non fini")
    if nb_valeurs<=0:
        raise ValueError("Le nombre de valeurs doit être un entier strictement positif")
    if not isinstance(final_value,(int,float,np.int64,np.float64)):
        raise TypeError("final_value doit être un nombre")
    if not np.isfinite(final_value):
        raise ValueError("Final value doit être finie")
        
    serie = df[nom_colonne_abcisse].sort_values()
    
    if inclure_depart:
        abcisses_suivantes = np.linspace(serie.iloc[starting_index],final_value,nb_valeurs)
    else:
        abcisses_suivantes = np.linspace(serie.iloc[starting_index],final_value,nb_valeurs+1)[1:]
    return abcisses_suivantes,(a*abcisses_suivantes+b)


def rallongement_df(df:pd.DataFrame, nom_colonne_abscisse:str, nom_colonne_ordonnee:str, liste_abcisse:list, liste_ordonnee:list ):
    validate_columns(df, nom_colonne_abscisse, nom_colonne_ordonnee)
    extension = pd.DataFrame({
        nom_colonne_abscisse:liste_abcisse,
        nom_colonne_ordonnee:liste_ordonnee,
    })
    df_rallonge = pd.concat([df,extension], ignore_index=True)
    return df_rallonge


def preparer_df_LSN(df_traffic:pd.DataFrame,dico_nom_colonnes:dict):
    df_traffic_1 = df_traffic[df_traffic["LSN_FSC"].isin(["MET_RAD","MET_TRA"])].reset_index(drop=True)
    if df_traffic_1.empty:
        raise ValueError("df_traffic_1 est vide.")
    df_traffic_1 = df_traffic_1.drop(columns=["LSN_1","LSN_2","LSN_2_CONT","LSN_DRT","LSN_FRP","LSN_SEG"])
    df_traffic_1 = rename_colonne_wth_dico(df_traffic_1,dico_nom_colonnes=dico_nom_colonnes)

    colonnes = ["ANMOIS", "PASSAGERS", "PASSAGERS_KM",
            "PASSAGERS_EQUIVALENTS", "PASSAGERS_EQUIVALENTS_KM",
            "MARCHANDISES_TONNES_KM"]

    if df_traffic_1[colonnes].isna().any().any():
        raise ValueError("Des données nécessaires à l'agrégation sont manquantes.")
    colonnes_numeriques = [c for c in colonnes if c!="ANMOIS"]
    if not df_traffic_1[colonnes_numeriques].dtypes.apply(pd.api.types.is_numeric_dtype).all():
        raise TypeError("Les colonnes doivent être de type numérique")
    df_traffic_2 = df_traffic_1.groupby("ANMOIS").agg(
        PASSAGERS_TOT = ("PASSAGERS","sum"),
        PASSAGERS_KM_TOT = ("PASSAGERS_KM","sum"),
        PASSAGERS_EQUIVALENTS_TOT = ("PASSAGERS_EQUIVALENTS","sum"),
        PASSAGERS_EQUIVALENTS_KM_TOT = ("PASSAGERS_EQUIVALENTS_KM","sum"),
        MARCHANDISES_TONNES_KM_TOT = ("MARCHANDISES_TONNES_KM","sum"),
    ).reset_index()
    df_traffic_2["ANMOIS"] = pd.to_datetime(df_traffic_2["ANMOIS"],format="%Y%m",errors="raise")
    return df_traffic_2


        

def rename_colonne(df,nouveau_nom:str,ancien_nom:str|None=None,numero_colonne:int|None=None):
    if numero_colonne is None and ancien_nom is None:
        raise ValueError("numero_colonne et ancien_nom ne peuvent être None en même temps")
    if ancien_nom is not None and ancien_nom not in df:
        raise KeyError("La colonne n'existe pas")
    if numero_colonne is not None and not -len(df.columns) <= numero_colonne < len(df.columns):
        raise IndexError("Le numéro de la colonne doit être compris entre -len(df.columns) et len(df.columns)-1")
    elif numero_colonne is None and ancien_nom is not None:
        dico={ancien_nom:nouveau_nom}
        df = rename_colonne_wth_dico(df,dico_nom_colonnes=dico) 
    elif numero_colonne is not None and ancien_nom is None:
        dico={df.columns[numero_colonne]:nouveau_nom}
        df = rename_colonne_wth_dico(df, dico_nom_colonnes=dico)
    else : 
        dico={ancien_nom:nouveau_nom}
        df = rename_colonne_wth_dico(df,dico_nom_colonnes=dico) 
    return df

def rename_colonne_wth_dico(df,dico_nom_colonnes:dict):
    if not isinstance(dico_nom_colonnes,dict):
        raise TypeError("Veuillez rentrer un dictionnaire avec les anciens et nouveaux noms des colonnes.")
    for i, (key, value) in enumerate(dico_nom_colonnes.items()):
        if not isinstance(key,str):
            raise TypeError(f"La clé d'indice {i} doit être une string")
        if not isinstance(value,str):
            raise TypeError(f"La valeur d'indice {i} doit être une string")
        if key not in df.columns:
            raise KeyError(f"La clé d'indice {i} doit être une colonne de df")
    df = df.rename(columns=dico_nom_colonnes)
    if not df.columns.is_unique:
        raise ValueError("Il ne doit pas y avoir de doublons dans les noms de colonne")
    return df

def creation_df_mix_passagers_emissions(dic_df_traffic:dict,dic_nom_colonnes:dict,nom_colonne_sum:str,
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
        nom_colonne_annee (str): Nom de la colonne contenant les années dans le df_ref.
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
        temp=preparer_df_LSN(df_traffic=v,dico_nom_colonnes=dic_nom_colonnes)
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

def conversion_base_100(df:pd.DataFrame,nom_colonne_annee:str,nom_colonne:str,init_value_annee:int,last_value_annee:int):
    
    if last_value_annee < init_value_annee:
        raise ValueError("La dernière année doit être supérieure ou égale à la première.")
    df_tp = df[df[nom_colonne_annee].between(init_value_annee,last_value_annee)].copy()
    if df_tp.empty:
        raise ValueError("Aucune donnée sur cette période.")
    df_tp = df_tp.sort_values(nom_colonne_annee)
    if df_tp[nom_colonne_annee].iloc[0] != init_value_annee: # Au cas où between prend celle d'après si l'année initiale est absente.
        raise ValueError("Année de référence absente.")
    if not pd.api.types.is_numeric_dtype(df_tp[nom_colonne]):
        raise TypeError("La colonne doit contenir des valeurs numériques")
    if df_tp[nom_colonne].isna().any():
            raise ValueError("Il ne doit pas y avoir de valeurs manquantes dans la colonne convertie")
    init=df_tp[nom_colonne].iloc[0]
    if init == 0:
        raise ValueError("La valeur initiale ne peut être nulle")
    df_tp[nom_colonne]=df_tp[nom_colonne]*100/init 
    return df_tp
        

def preparer_df_energy_ocde(df:pd.DataFrame,domestic_aviation:bool=False)->pd.DataFrame:
    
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
    for colonne in colonnes:
        if not isinstance(colonne,str):
            raise TypeError("Le nom doit être une string")
        if colonne not in df.columns:
            raise KeyError(f"Colonne absente : {colonne}")
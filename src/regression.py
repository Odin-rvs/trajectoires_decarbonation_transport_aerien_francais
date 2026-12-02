import pandas as pd
import numpy as np

def calcul_linear_line_a_b(df:pd.DataFrame, colonne_ordonnee:str, colonne_abscisse:str, n:int=-1):
    """Calcule la droite passant exactement par deux points, mais ignore toutes les autres observations."""
    if df.empty:
        raise ValueError("Le DataFrame est vide.")
    if n<-1 or n>=len(df):
        raise IndexError("n doit être supérieur ou égal à -1 et strictement inférieur au nombre de lignes de df.")
    x1,y1 = df[colonne_abscisse].iloc[0], df[colonne_ordonnee].iloc[0]
    x2,y2 = df[colonne_abscisse].iloc[n], df[colonne_ordonnee].iloc[n]
    if x2==x1:
        raise ValueError("x2 et x1 ne peuvent être égaux")
    else:
        a = (y2-y1)/(x2-x1)
        b= y1 - a*x1
        return a,b



def coeff_linear_regression(df:pd.DataFrame, colonne_ordonnee:str, colonne_abscisse:str, 
                            first_index:int=0, last_index:int | None=None, step:int=1):
    if step<=0:
        raise ValueError("Le step doit être strictement positif")
    abscisse = df[colonne_abscisse].iloc[first_index:last_index:step]
    if abscisse.nunique()<2:
        raise ValueError("Il doit y avoir au moins deux abscisses différentes pour établir la pente de de la droite ")
    ordonnee =  df[colonne_ordonnee].iloc[first_index:last_index:step]

    a,b = np.polyfit(abscisse,ordonnee,1)

    if not np.isfinite(a) or not np.isfinite(b):
        raise ValueError("Les coefficients doivent être finis.")
    return a,b


def prediction_wth_linear_regression(df:pd.DataFrame, a:float,b:float, nom_colonne_abscisse:str, final_value:float, nb_valeurs:int,starting_index:int=-1,inclure_depart:bool = False):
    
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
        
    serie = df[nom_colonne_abscisse].sort_values()
    
    if inclure_depart:
        abscisses_suivantes = np.linspace(serie.iloc[starting_index],final_value,nb_valeurs)
    else:
        abscisses_suivantes = np.linspace(serie.iloc[starting_index],final_value,nb_valeurs+1)[1:]
    return abscisses_suivantes,(a*abscisses_suivantes+b)


from pathlib import Path
import os
import pandas as pd
from dotenv import load_dotenv
load_dotenv()

BASE_DIR = Path(__file__).resolve(strict=False).parent.parent

OUTPUT_FILE = BASE_DIR / os.getenv("OUTPUT_FILE")

Path(OUTPUT_FILE).parent.mkdir(parents=True,exist_ok=True)

def charger_fichier(path:str, sep:str=";",decimal:str=",") -> pd.DataFrame :
    df = pd.read_csv(path, sep=sep,decimal=decimal, encoding="utf-8")
    if df.empty:
        raise ValueError("Le DataFrame est vide.")
    return df

def load_pile_of_traffic_files(start:int,finish:int):
    """
    Cette fonction charge une quantité définie de csv contenant des informations sur le traffic aérien pour l'année x.

    Args :
     - start : défini l'année minimale parmi tous les csv.
     - finish : défini l'année maximale parmi tous les csv.
    
    Return : 
    - Cette fonction renvoie un dictionnaire contenant les années en keys et les dataframe correspondant en values.

    Position in workflow :
    - load_pile_of_files → dictionnaire → creation_df_mix_passagers_emissions

    Raises:

    Notes:
    """
    dic = {}
    for i in range(start,finish+1):
        fichier = f"TRAFFIC_{i}"
        dic[i] = charger_fichier(BASE_DIR / os.getenv(fichier))
    return dic
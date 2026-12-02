from pathlib import Path
import os
import pandas as pd
from dotenv import load_dotenv
load_dotenv()

BASE_DIR = Path(__file__).resolve(strict=False).parent.parent

OUTPUT_FILE = BASE_DIR / os.getenv("OUTPUT_FILE")

Path(OUTPUT_FILE).parent.mkdir(parents=True,exist_ok=True)

def charger_fichier(path:str | Path, sep:str=";",decimal:str=",") -> pd.DataFrame :
    
    """Charge un fichier CSV encodé en UTF-8.

    Args:
        path: Chemin du fichier CSV.
        sep: Séparateur des colonnes.
        decimal: Séparateur décimal.

    Returns:
        DataFrame contenant les données du fichier.

    Raises:
        FileNotFoundError: Si le fichier est introuvable.
        ValueError: Si le DataFrame est vide.
        pd.errors.EmptyDataError: Si le fichier ne contient aucune donnée lisible.
        pd.errors.ParserError: Si le format CSV est invalide.
        UnicodeDecodeError: Si l'encodage est incompatible.
    """
    df = pd.read_csv(path, sep=sep,decimal=decimal, encoding="utf-8")
    if df.empty:
        raise ValueError("Le DataFrame est vide.")
    return df

def charger_fichiers_trafic(start:int,finish:int) -> dict[int,pd.DataFrame]:

    """Charge les fichiers CSV de trafic aérien sur une période donnée.

    Args:
        annee_depart: Première année à charger (incluse).
        annee_finale: Dernière année à charger (incluse).

    Returns:
        Dictionnaire associant chaque année à son DataFrame de trafic aérien.

    Raises:
        ValueError: Si l'intervalle est invalide ou un DataFrame est vide.
        KeyError: Si une variable d'environnement requise est absente.
        FileNotFoundError: Si un fichier est introuvable.
        pd.errors.ParserError: Si un fichier CSV est mal formaté.
        pd.errors.EmptyDataError: Si un fichier CSV est vide.
        UnicodeDecodeError: Si l'encodage est incompatible.

    Notes:
        Les chemins des fichiers sont définis par les variables
        d'environnement TRAFFIC_<année>.
    """
    dic = {}
    for i in range(start,finish+1):
        fichier = f"TRAFFIC_{i}"
        dic[i] = charger_fichier(BASE_DIR / os.environ[fichier])
    return dic
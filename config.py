"""Configuration générale du projet de décarbonation du transport aérien."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


# Chemins des fichiers

BASE_DIR = Path(__file__).resolve(strict=False).parent

EMISSIONS_TOT = BASE_DIR / os.getenv("EMISSIONS_TOT")
ENERGY = BASE_DIR / os.getenv("ENERGY")


# Périodes d'analyse

ANNEE_CHARGEMENT_TRAFIC = 2000
ANNEE_DEPART_TRAFIC = 2001
ANNEE_DEPART_ENERGIE = 2019
ANNEE_FINALE = 2024


# Correspondance des colonnes DGAC

DIC_NOM_COLONNES = {
    "LSN_FSC": "GEO",
    "LSN_PEQ": "PASSAGERS_EQUIVALENTS",
    "LSN_PEQKT": "PASSAGERS_EQUIVALENTS_KM",
    "LSN_PAX": "PASSAGERS",
    "LSN_PKT": "PASSAGERS_KM",
    "LSN_TKT": "MARCHANDISES_TONNES_KM",
}


# Configuration graphique

FIG_SIZE = (14, 8)
NB_LIGNES = 2
NB_COLONNES = 2

LS_CONFIG_AXES = [
    {
        "label_x": "Années",
        "label_y": "Indice base 100",
        "title_ax": (
            "Évolution des émissions de CO2, du nombre de passagers "
            "et de la consommation énergétique "
            f"entre {ANNEE_DEPART_TRAFIC} et {ANNEE_FINALE}"
        ),
    },
    {
        "label_x": "Nombre de passagers (millions)",
        "label_y": "Émissions de CO2 (Mt)",
        "title_ax": (
            "Émissions de CO2 du trafic aérien intérieur "
            "en fonction du nombre de passagers"
        ),
    },
    {
        "label_x": "Consommation énergétique (TJ)",
        "label_y": "Émissions de CO2 (Mt)",
        "title_ax": (
            "Émissions de CO2 du trafic aérien intérieur "
            "en fonction de la consommation énergétique"
        ),
    },
    {
        "label_x": "Années",
        "label_y": "Consommation énergétique (TJ)",
        "title_ax": (
            "Évolution de la consommation énergétique "
            "du trafic aérien intérieur "
            f"entre {ANNEE_DEPART_ENERGIE} et {ANNEE_FINALE}"
        ),
    },
]
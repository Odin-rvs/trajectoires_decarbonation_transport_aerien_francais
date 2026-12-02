"""Point d'entrée principal du projet de décarbonation du transport aérien."""

import matplotlib.pyplot as plt
import pandas as pd

from config import (
    ANNEE_CHARGEMENT_TRAFIC,
    ANNEE_DEPART_ENERGIE,
    ANNEE_DEPART_TRAFIC,
    ANNEE_FINALE,
    DIC_NOM_COLONNES,
    EMISSIONS_TOT,
    ENERGY,
    FIG_SIZE,
    LS_CONFIG_AXES,
    NB_COLONNES,
    NB_LIGNES,
)

from src import (
    charger_fichier,
    charger_fichiers_trafic,
    coeff_linear_regression,
    conversion_base_100,
    convertir_format_large_en_long,
    enrichir_df_avec_trafic_annuel,
    graph_creation,
    prediction_wth_linear_regression,
    preparer_df_energy_ocde,
)


def main():
    """Exécute le chargement, la préparation et l'analyse des données."""

    try:
        df_emissions = charger_fichier(EMISSIONS_TOT)

        dic_df_traffic = charger_fichiers_trafic(
            ANNEE_CHARGEMENT_TRAFIC,
            ANNEE_FINALE,
        )

        df_energy = charger_fichier(ENERGY, ",", ".")

    except FileNotFoundError:
        print("\n Le chemin fourni est invalide.\n")
        return

    except pd.errors.ParserError:
        print("\n Problème dans le format du CSV.\n")
        return

    except UnicodeDecodeError:
        print("\n Encodage demandé : utf-8.\n")
        return

    df_emissions = convertir_format_large_en_long(df_emissions)

    df_energy_domestic_aviation = preparer_df_energy_ocde(
        df_energy,
        True,
    )

    df_em = df_emissions[
        df_emissions["AN"].between(
            ANNEE_DEPART_ENERGIE,
            ANNEE_FINALE,
        )
    ].reset_index(drop=True)

    df_em = df_em.merge(
        df_energy_domestic_aviation.rename(
            columns={"TIME_PERIOD": "AN"}
        ),
        on="AN",
        how="left",
        validate="one_to_one",
    )

    df_energy_b100 = conversion_base_100(
        df_energy_domestic_aviation,
        "TIME_PERIOD",
        "OBS_TOT_AN",
        ANNEE_DEPART_ENERGIE,
        ANNEE_FINALE,
    )

    df_mix = enrichir_df_avec_trafic_annuel(
        nom_colonne_sum="PASSAGERS_TOT",
        dic_df_traffic=dic_df_traffic,
        dic_nom_colonnes=DIC_NOM_COLONNES,
        nom_colonne_annee_df_ref="AN",
        df_ref=df_emissions,
        annee_depart=ANNEE_DEPART_TRAFIC,
        annee_finale=ANNEE_FINALE,
    )

    df_tp = conversion_base_100(
        df_mix,
        "AN",
        "PASSAGERS_TOT",
        ANNEE_DEPART_TRAFIC,
        ANNEE_FINALE,
    )

    df_tp = conversion_base_100(
        df_tp,
        "AN",
        "MET_INTERIEUR",
        ANNEE_DEPART_TRAFIC,
        ANNEE_FINALE,
    )

    df_mix["PASSAGERS_TOT"] = df_mix["PASSAGERS_TOT"] * 1e-6

    df_mod = df_mix.copy()

    a, b = coeff_linear_regression(
        df_mod,
        "MET_INTERIEUR",
        "PASSAGERS_TOT",
        0,
        23,
        1,
    )

    x, y = prediction_wth_linear_regression(
        df_mod,
        a,
        b,
        "PASSAGERS_TOT",
        df_mod["PASSAGERS_TOT"].max(),
        starting_index=0,
        nb_valeurs=len(df_mod["PASSAGERS_TOT"]),
    )

    df_mod["PASSAGERS_TOT"] = x
    df_mod["MET_INTERIEUR"] = y

    ls_dic_plt = [
        {
            "ligne": 0,
            "colonne": 0,
            "df": df_tp,
            "nom_colonne_x": "AN",
            "nom_colonne_y": "MET_INTERIEUR",
            "label_trace": "Émissions (base 100 en 2001)",
            "mode": "plot",
        },
        {
            "ligne": 0,
            "colonne": 0,
            "df": df_tp,
            "nom_colonne_x": "AN",
            "nom_colonne_y": "PASSAGERS_TOT",
            "label_trace": "Passagers (base 100 en 2001)",
            "mode": "plot",
        },
        {
            "ligne": 0,
            "colonne": 1,
            "df": df_mix,
            "nom_colonne_x": "PASSAGERS_TOT",
            "nom_colonne_y": "MET_INTERIEUR",
            "mode": "scatter",
        },
        {
            "ligne": 0,
            "colonne": 1,
            "df": df_mod,
            "nom_colonne_x": "PASSAGERS_TOT",
            "nom_colonne_y": "MET_INTERIEUR",
            "mode": "plot",
        },
        {
            "ligne": 1,
            "colonne": 1,
            "df": df_em,
            "nom_colonne_x": "AN",
            "nom_colonne_y": "OBS_TOT_AN",
            "mode": "plot",
        },
        {
            "ligne": 1,
            "colonne": 0,
            "df": df_em,
            "nom_colonne_x": "OBS_TOT_AN",
            "nom_colonne_y": "MET_INTERIEUR",
            "mode": "scatter",
        },
        {
            "ligne": 0,
            "colonne": 0,
            "df": df_energy_b100,
            "nom_colonne_x": "TIME_PERIOD",
            "nom_colonne_y": "OBS_TOT_AN",
            "label_trace": "Énergie (base 100 en 2019)",
            "mode": "plot",
        },
    ]

    fig, ax = graph_creation(
        ls_config_axes=LS_CONFIG_AXES,
        ls_dic_plt=ls_dic_plt,
        nb_lignes=NB_LIGNES,
        nb_colonnes=NB_COLONNES,
        fig_size=FIG_SIZE,
    )

    plt.show()


if __name__ == "__main__":
    main()
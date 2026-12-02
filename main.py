from src import (charger_fichier, overview_dataframe, graph_creation, arranger_dataframe_format_large, 
                 calcul_linear_line_a_b, coeff_linear_regression, prediction_wth_linear_regression, 
                 rallongement_df, calcul_mae,calcul_mse,calcul_rmse,
                 calcul_r2,calculer_metriques,rename_colonne,rename_colonne_wth_dico,preparer_df_LSN,
                 creation_df_mix_passagers_emissions,load_pile_of_traffic_files,conversion_base_100,
                 preparer_df_energy_ocde)
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from dotenv import load_dotenv
import os
load_dotenv()
from pathlib import Path

BASE_DIR = Path(__file__).resolve(strict=False).parent

EMISSIONS_TOT = BASE_DIR / os.getenv("EMISSIONS_TOT")
ENERGY = BASE_DIR / os.getenv("ENERGY")



def main():

    try:
        df_emissions = charger_fichier(EMISSIONS_TOT)
        dic_df_traffic = load_pile_of_traffic_files(2000,2024)
        df_energy = charger_fichier(ENERGY,",",".")
    except FileNotFoundError:
            print(f"\n Le chemin fourni est invalide.\n")
            return
    except pd.errors.ParserError:
        print(f"\n Problème dans le format du CSV.\n")
        return
    except UnicodeDecodeError as e:
        print(f"\n Encodage demandé : utf-8.\n")
        return
    
    df_emissions = arranger_dataframe_format_large(df_emissions)
    df_energy_domestic_aviation = preparer_df_energy_ocde(df_energy,True)
    df_em = df_emissions[df_emissions["AN"].between(2019,2024)].reset_index(drop=True)
    df_em = df_em.merge(df_energy_domestic_aviation.rename(columns={"TIME_PERIOD":"AN"}),on="AN",how="left",validate="one_to_one")  
    df_energy_b100 = conversion_base_100(df_energy_domestic_aviation,"TIME_PERIOD","OBS_TOT_AN",2019,2024)


########## Test affichage 4 graphiques émissions - nb de passagers - années - énergie

    dic_nom_colonnes = dict([("LSN_FSC","GEO"),("LSN_PEQ","PASSAGERS_EQUIVALENTS"),
                             ("LSN_PEQKT","PASSAGERS_EQUIVALENTS_KM"),
                            ("LSN_PAX","PASSAGERS"),("LSN_PKT","PASSAGERS_KM"),
                            ("LSN_TKT","MARCHANDISES_TONNES_KM")])

    df_mix = creation_df_mix_passagers_emissions(nom_colonne_sum="PASSAGERS_TOT",dic_df_traffic=dic_df_traffic,
                                                 dic_nom_colonnes=dic_nom_colonnes,
                                                nom_colonne_annee_df_ref="AN",df_ref=df_emissions,
                                                annee_depart=2001,annee_finale=2024)

    df_tp = conversion_base_100(df_mix,"AN","PASSAGERS_TOT",2001,2024)
    df_tp = conversion_base_100(df_tp,"AN","MET_INTERIEUR",2001,2024)
    df_mix["PASSAGERS_TOT"] = df_mix["PASSAGERS_TOT"]*1e-6
    df_mod = df_mix.copy()

    a,b = coeff_linear_regression(df_mod,"MET_INTERIEUR","PASSAGERS_TOT",0,23,1)
    x,y = prediction_wth_linear_regression(df_mod,a,b,"PASSAGERS_TOT",df_mod["PASSAGERS_TOT"].max(),starting_index=0,nb_valeurs=len(df_mod["PASSAGERS_TOT"]))
    
    df_mod["PASSAGERS_TOT"] = x
    df_mod["MET_INTERIEUR"] = y
    print(f"df_mod\n{df_mod.head()}\n")
    print(f"df_mix\n{df_mix.head()}\n")
    print(f"df_em\n{df_em.head()}\n")
    print(f"df_energy_av\n{df_energy_domestic_aviation.head()}\n")
    ls_config_axes = [
          {
             "label_x":"Années",
             "label_y":"Émissions de CO2 et nombre de passagers et énergie en base 100",
             "title_ax":"Évolution des émissions de CO2 et du nombre de passagers et énergie du traffic aérien français entre 2000 et 2024",   
          },
          {
            "label_x":"Nombre de passagers en millions.",
            "label_y":"Émissions de CO2 en Mt",
            "title_ax":"Évolution des émissions du traffic aérien français en fonction du nombre de passagers",  
          },
          {
            "label_x":"Énergie en TJ",
            "label_y":"Émissions de CO2 en Mt",
            "title_ax":"Évolution des émissions du traffic aérien français en fonction de l'énergie dégagée",  
          },
          {
            "label_x":"Années",
            "label_y":"Énergie en TJ",
            "title_ax":"Évolution de l'énergie du traffic aérien français entre 2019 et 2024",  
          },
    ]
   
    ls_dic_plt = [
          {
                "ligne":0,
                "colonne":0,
                "df":df_tp,
                "nom_colonne_x":"AN",
                "nom_colonne_y":"MET_INTERIEUR",
                "label_trace":"Émissions",
                "mode":"plot",   
          },
          {
                "ligne":0,
                "colonne":0,
                "df":df_tp,
                "nom_colonne_x":"AN",
                "nom_colonne_y":"PASSAGERS_TOT",
                "label_trace":"Passagers",
                "mode":"plot",   
          },
          {
                "ligne":0,
                "colonne":1,
                "df":df_mix,
                "nom_colonne_x":"PASSAGERS_TOT",
                "nom_colonne_y":"MET_INTERIEUR",
                "mode":"scatter",
          },
          {
                "ligne":0,
                "colonne":1,
                "df":df_mod,
                "nom_colonne_x":"PASSAGERS_TOT",
                "nom_colonne_y":"MET_INTERIEUR",
                "mode":"plot",
          },
          {
                "ligne":1,
                "colonne":1,
                "df":df_em,
                "nom_colonne_x":"AN",
                "nom_colonne_y":"OBS_TOT_AN",
                "mode":"plot",
          },
          {
                "ligne":1,
                "colonne":0,
                "df":df_em,
                "nom_colonne_x":"OBS_TOT_AN",
                "nom_colonne_y":"MET_INTERIEUR",
                "mode":"scatter",
          },
          {
                "ligne":0,
                "colonne":0,
                "df":df_energy_b100,
                "nom_colonne_x":"TIME_PERIOD",
                "nom_colonne_y":"OBS_TOT_AN",
                "label_trace":"Énergie en TJ",
                "mode":"plot",
          },
    ]
  

    fig,ax = graph_creation(ls_config_axes=ls_config_axes,ls_dic_plt=ls_dic_plt,nb_lignes=2,nb_colonnes=2,fig_size=(7,3))
    plt.show()


####### Test comparaison régression linéaire sur l'intervalle [2000:2024]


    # mae,mse,rmse,r2=calculer_metriques(y,Y)
    # print(f"mae : \n{mae:.4f}")
    # print(f"mse : \n{mse:.4f}")
    # print(f"rmse : \n{rmse:.4f}")
    # print(f"r2 : \n{r2:.4f}")


if __name__ == "__main__":
    main()

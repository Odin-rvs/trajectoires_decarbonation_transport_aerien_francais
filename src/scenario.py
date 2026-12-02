"""
Fonctions définissant les hypothèses et les équations permettant de prédire les futures émissions du traffic aérien,
et plus concrètement de modifier les colonnes émissions des dataframes du projet.

Tu as des dataframes qui sont établis par rapport à des mesures du passé.

Pour l'instant tu ne les as pas modifiés.
Il faudra créé une copie qui sera manipulée.

Donc tu entraînes un algo statistique à parti des données actuelles.
Puis tu fais une prédiction du traffic et tu utilises l'algo à partir de ça pour prédire les émissions.

 """
import pandas as pd

def calcul_emissions(df:pd.DataFrame,choix_user:dict,nom_colonne_energie):
   """
   L'énergie a été prédite à partir des évolutions du traffic aérien ,elles mêmes préditent par les prédictions de PIB.

   PIB → Traffic → Énergie 

   Pq pas prédire les émissions directement à partir du traffic aérien futur ? 

   On se base sur les énergies au lieu de juste transposer avec le traffic pour pouvoir intégrer les SAF dans l'équation.

   Étape principale : Choisir/trouver les algorithmes statistiques pour faire les prédictions.

   On va tester avec la régression linéaire. Mais on ne peut toujours pas le faire tant qu'on a pas eu le retour PIB→Traffic.

   Limite : On ne prend toujours pas en compte l'élasticité des prix des SAFs.
   """
   energy = df[nom_colonne_energie]
   proportion_saf = choix_user.get("proportion_saf",0.3)
   indice_carbone_kerosene = choix_user.get("indice_carbone_kerosene",89)
   indice_carbone_saf = choix_user.get("indice_carbone_saf",70)
   df["em_acv"] = energy*((1-proportion_saf)*indice_carbone_kerosene + proportion_saf*indice_carbone_saf)
   return df


import pandas as pd
import matplotlib.pyplot as plt
from typing import Literal
from textwrap import fill


def graph_creation(
    ls_config_axes: list[dict],
    ls_dic_plt: list[dict],
    title_fig: str | None = None,
    fig_size: tuple[float, float] = (10, 5),
    dpi: int = 120,
    nb_lignes: int = 1,
    nb_colonnes: int = 1,):
     """
     Crée une figure Matplotlib, réalise les tracés et configure les sous-figures.

     Args:
          ls_config_axes (list[dict]): Liste des dictionnaires de configuration
               des sous-figures. Chaque dictionnaire contient les arguments
               attendus par config_ax.
          ls_dic_plt (list[dict]): Liste des dictionnaires décrivant les tracés
               à réaliser et leurs sous-figures de destination.
          title_fig (str | None, optional): Titre général de la figure.
          fig_size (tuple[float, float], optional): Dimensions de la figure
               en pouces. Par défaut, (10, 5).
          dpi (int, optional): Résolution de la figure. Par défaut, 120.
          nb_lignes (int, optional): Nombre de lignes de sous-figures.
               Par défaut, 1.
          nb_colonnes (int, optional): Nombre de colonnes de sous-figures.
               Par défaut, 1.

     Returns:
          tuple: Figure Matplotlib et tableau NumPy bidimensionnel
               contenant les objets Axes associés.

     Raises:
          TypeError: Si ls_config_axes n'est pas une liste de dictionnaires.
          ValueError: Si le nombre de configurations ne correspond pas
               au nombre de sous-figures.
          TypeError, ValueError, KeyError: Si les paramètres transmis
               aux fonctions de création, de tracé ou de configuration
               sont invalides.

     Notes:
          Les configurations sont appliquées ligne par ligne, de gauche
          à droite, grâce à axes.flat.
          Plusieurs tracés peuvent être réalisés sur une même sous-figure.
          La figure n'est ni affichée ni enregistrée automatiquement.
    """
     
     if not isinstance(ls_config_axes,list):
          raise TypeError("ls_config_axes doit être une liste.")
     if not all(isinstance(x,dict) for x in ls_config_axes):
          raise TypeError("ls_config_axes doit contenir des dictionnaires")
     
     fig,axes = create_figure(title_fig,fig_size,dpi,nb_lignes,nb_colonnes)

     if len(ls_config_axes) != nb_colonnes*nb_lignes:
                    raise ValueError("Il doit y a voir autant de dictionnaires que de sous-figures à tracer.")
     
     plot_many_ax(axes,ls_dic_plots=ls_dic_plt)

     for ax, config in zip(axes.flat,ls_config_axes):
          config_ax(ax,**config)

     return fig,axes

def create_figure(
    title_fig: str | None = None,
    fig_size: tuple[float, float] = (10, 5),
    dpi: int = 120,
    nb_lignes: int = 1,
    nb_colonnes: int = 1,):
     """
     Crée une figure Matplotlib contenant une grille de sous-figures.

     Args:
          title_fig (str | None, optional): Titre général de la figure.
          fig_size (tuple[float, float], optional): Largeur et hauteur
               de la figure en pouces. Par défaut, (10, 5).
          dpi (int, optional): Résolution en points par pouce.
               Par défaut, 120.
          nb_lignes (int, optional): Nombre de lignes de sous-figures.
               Par défaut, 1.
          nb_colonnes (int, optional): Nombre de colonnes de sous-figures.
               Par défaut, 1.

     Returns:
          tuple: Objet Figure et tableau NumPy bidimensionnel
               contenant les objets Axes.

     Raises:
          TypeError: Si nb_lignes ou nb_colonnes ne sont pas des entiers.
          ValueError: Si nb_lignes ou nb_colonnes ne sont pas
               strictement positifs.

     Notes:
          Le paramètre squeeze=False garantit que axes reste un tableau
          bidimensionnel, même lorsque la figure contient un seul Axes.
          Le moteur constrained layout ajuste automatiquement
          la disposition des éléments de la figure.
     """
     if type(nb_lignes) is not int or type(nb_colonnes) is not int:
          raise TypeError("Les dimensions doivent être des entiers.")
     if not(nb_lignes>0 and nb_colonnes>0):
          raise ValueError("nb_lignes et nb_colonnes doivent être strictement positif")
     fig,axes = plt.subplots(figsize=fig_size, dpi=dpi,nrows=nb_lignes,ncols=nb_colonnes, layout="constrained", squeeze=False)
     fig.get_layout_engine().set(w_pad=0.5, h_pad=0.2, wspace=0.1)
     if title_fig is not None:
          fig.suptitle(title_fig)
     return fig,axes
          

def plot_on_ax(
    ax,
    df: pd.DataFrame,
    nom_colonne_x: str,
    nom_colonne_y: str,
    label_trace: str | None = None,
    mode: Literal["scatter", "plot"] = "scatter",):
     """
     Trace les données de deux colonnes sur un objet Axes Matplotlib.

     Args:
          ax (matplotlib.axes.Axes): Sous-figure sur laquelle réaliser
               le tracé.
          df (pd.DataFrame): DataFrame contenant les données à tracer.
          nom_colonne_x (str): Nom de la colonne des abscisses.
          nom_colonne_y (str): Nom de la colonne des ordonnées.
          label_trace (str | None, optional): Nom du tracé utilisé
               dans la légende.
          mode (Literal["scatter", "plot"], optional): Type de tracé.
               "scatter" produit un nuage de points et "plot" une courbe.
               Par défaut, "scatter".

     Returns:
          None: Modifie directement l'objet Axes fourni.

     Raises:
          TypeError: Si le DataFrame, les noms de colonnes ou les types
               des données sont invalides.
          KeyError: Si une colonne demandée est absente du DataFrame.
          ValueError: Si le mode de tracé n'est pas reconnu.

     Notes:
          Les données sont vérifiées par validate_data_graph avant le tracé.
          Plusieurs appels sur le même Axes permettent de superposer
          différents tracés.
          Les titres et labels des axes sont configurés séparément
          par config_ax.
     """
     
     validate_data_graph(df,nom_colonne_x,nom_colonne_y)
     
     x = df[nom_colonne_x]
     y = df[nom_colonne_y]
     if mode =="scatter":
          ax.scatter(x,y,label=label_trace)
     elif mode =="plot":
          ax.plot(x,y,label=label_trace)
     else:
          raise ValueError("mode doit être 'scatter' ou 'plot'")

def plot_many_ax(axes, ls_dic_plots: list[dict]):
     """
     Répartit plusieurs tracés sur les sous-figures d'une figure Matplotlib.

     Args:
          axes (np.ndarray): Tableau bidimensionnel contenant les objets
               Axes de la figure.
          ls_dic_plots (list[dict]): Liste des dictionnaires décrivant
               les tracés à réaliser. Chaque dictionnaire contient les clés
               "ligne" et "colonne", ainsi que les arguments attendus
               par plot_on_ax, à l'exception de ax.

     Returns:
          None: Modifie directement les objets Axes concernés.

     Raises:
          TypeError: Si ls_dic_plots n'est pas une liste de dictionnaires,
               si les coordonnées ne sont pas des entiers ou si les
               arguments transmis à plot_on_ax sont invalides.
          KeyError: Si les clés "ligne" ou "colonne" sont absentes,
               ou si une colonne de données demandée n'existe pas.
          ValueError: Si les coordonnées sont hors limites ou si
               le mode de tracé est invalide.

     Notes:
          Les coordonnées commencent à zéro.
          Plusieurs dictionnaires peuvent cibler la même sous-figure
          afin de superposer plusieurs tracés.
          Chaque dictionnaire est copié avant la suppression des clés
          "ligne" et "colonne", afin de préserver les données originales.
     """
     if not isinstance(ls_dic_plots,list):
          raise TypeError("ls_dic_plots doit être une liste.")
     if not all(isinstance(x,dict) for x in ls_dic_plots):
          raise TypeError("ls_dic_plots doit contenir des dictionnaires")
     for config_plot in ls_dic_plots:
          if "ligne" not in config_plot or "colonne" not in config_plot:
               raise KeyError("Les clés ligne et colonne sont obligatoires.")
          config_plot_copy = config_plot.copy()
          ligne = config_plot_copy.pop("ligne")
          colonne = config_plot_copy.pop("colonne")
          if type(ligne) is not int or type(colonne) is not int:
               raise TypeError("Les coordonnées doivent être des entiers.")
          if not(0<=ligne<axes.shape[0] and 0<=colonne<axes.shape[1]):
               raise ValueError("Coordonnées hors limites.")
          ax = axes[ligne,colonne]
          plot_on_ax(ax,**config_plot_copy)

def config_ax(
    ax,
    label_x: str,
    label_y: str,
    title_ax: str | None = None,):
     """
     Configure les labels, le titre et la légende d'une sous-figure.

     Args:
          ax (matplotlib.axes.Axes): Sous-figure à configurer.
          label_x (str): Label de l'axe des abscisses.
          label_y (str): Label de l'axe des ordonnées.
          title_ax (str | None, optional): Titre de la sous-figure.

     Returns:
          None: Modifie directement l'objet Axes fourni.

     Raises:
          TypeError: Si label_x, label_y ou title_ax ne sont pas
               des chaînes de caractères, sauf si title_ax vaut None.

     Notes:
          La fonction textwrap.fill répartit les textes longs sur
          plusieurs lignes afin d'améliorer leur lisibilité.
          Les largeurs utilisées sont de 40 caractères pour label_x,
          30 pour label_y et 50 pour title_ax.
          La légende est affichée uniquement si des labels de tracés
          admissibles sont présents.
     """
     if not isinstance(label_x, str):
          raise TypeError("label_x doit être une chaîne de caractères.")
     if not isinstance(label_y, str):
          raise TypeError("label_y doit être une chaîne de caractères.")
     if title_ax is not None and not isinstance(title_ax, str):
          raise TypeError("title_ax doit être une chaîne de caractères")
     
     ax.set(
          xlabel=fill(label_x,width=40),
          ylabel = fill(label_y, width=30)
     )
     if title_ax is not None:
          ax.set_title(
               fill(title_ax, width=50),
               fontsize = 11,
               pad = 5
               )

     _,labels = ax.get_legend_handles_labels()
     if labels:
          ax.legend()


def validate_data_graph(
    df: pd.DataFrame,
    nom_colonne_x: str,
    nom_colonne_y: str,):
     """
     Vérifie la validité des données nécessaires à la création d'un tracé.

     Args:
          df (pd.DataFrame): DataFrame contenant les données à vérifier.
          nom_colonne_x (str): Nom de la colonne des abscisses.
          nom_colonne_y (str): Nom de la colonne des ordonnées.

     Returns:
          None: Aucune valeur n'est retournée si les vérifications
               sont satisfaites.

     Raises:
          TypeError: Si df n'est pas un DataFrame, si les noms de colonnes
               ne sont pas des chaînes de caractères, si la colonne X
               n'est ni numérique ni de type datetime64, ou si la colonne Y
               n'est pas numérique.
          KeyError: Si l'une des colonnes demandées est absente du DataFrame.

     Notes:
          La colonne X accepte les données numériques et les dates
          reconnues par is_datetime64_any_dtype.
          La colonne Y accepte uniquement les types reconnus comme
          numériques par Pandas.
          Cette fonction ne modifie pas le DataFrame et ne vérifie
          ni les valeurs manquantes ni les valeurs infinies.
     """
     if not isinstance(df, pd.DataFrame):
          raise TypeError("df doit être un DataFrame.")
     if not isinstance(nom_colonne_x, str):
          raise TypeError(f"{nom_colonne_x} doit être une chaîne.")
     if not isinstance(nom_colonne_y, str):
          raise TypeError(f"{nom_colonne_y} doit être une chaîne.")
     if nom_colonne_x not in df.columns:
          raise KeyError(f"La colonne '{nom_colonne_x}' n'existe pas.")
     if nom_colonne_y not in df.columns:
          raise KeyError(f"La colonne '{nom_colonne_y}' n'existe pas.")
     if not (pd.api.types.is_numeric_dtype(df[nom_colonne_x]) or pd.api.types.is_datetime64_any_dtype(df[nom_colonne_x])):
          raise TypeError("La colonne X doit contenir des nombres ou des dates") 
     if not pd.api.types.is_numeric_dtype(df[nom_colonne_y]):
          raise TypeError("La colonne Y doit contenir des nombres") 
     






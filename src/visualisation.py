import pandas as pd
import matplotlib.pyplot as plt
from typing import Literal
from textwrap import fill


def graph_creation(ls_config_axes:list[dict],ls_dic_plt:list[dict],title_fig:str|None=None,fig_size:tuple[float,float]=(10,5),
                   dpi:int=120,nb_lignes:int=1,nb_colonnes:int=1):
     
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

def create_figure(title_fig:str|None=None,fig_size:tuple[float,float]=(10,5),dpi:int=120,nb_lignes:int=1
                  ,nb_colonnes:int=1):
     """
     Créer une figure matplotlib.

     Returns : 
     - fig : objet représentant la figure.
     - axes : objet Axes de matplotlib associés aux sous figures.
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
          

def plot_on_ax(ax,df:pd.DataFrame,nom_colonne_x:str,nom_colonne_y:str,
               label_trace:str | None=None, mode:Literal["scatter","plot"]="scatter"):
     """Trace et nomme les axes x et y sur une sous figure matplotlib"""
     
     validate_data_graph(df,nom_colonne_x,nom_colonne_y)
     
     X = df[nom_colonne_x]
     Y = df[nom_colonne_y]
     if mode =="scatter":
          ax.scatter(X,Y,label=label_trace)
     elif mode =="plot":
          ax.plot(X,Y,label=label_trace)
     else:
          raise ValueError("mode doit être 'scatter' ou 'plot'")

def plot_many_ax(axes,ls_dic_plots:list[dict]):
     """
     On rajoute dans des dictionnaires les coordonnées de la sous-figure sur laquelle on souhaite faire notre tracé. 
     Comme ça on peut faire deux dictionnaires différents avec le même 'ax' et continuer en faisant les autres après.

     Args:
     - ls_dic_plots : Liste de dictionnaires contenant tous les arguments admissibles par la fonction plot_on_ax.

     """
     if not isinstance(ls_dic_plots,list):
          raise TypeError("ls_dic_plots doit être une liste.")
     if not all(isinstance(x,dict) for x in ls_dic_plots):
          raise TypeError("ls_dic_plots doit contenir des dictionnaires")
     for n in ls_dic_plots:
          if "ligne" not in n or "colonne" not in n:
               raise KeyError("Les clés ligne et colonne sont obligatoires.")
          n_cp = n.copy()
          l = n_cp.pop("ligne")
          c = n_cp.pop("colonne")
          if type(l) is not int or type(c) is not int:
               raise TypeError("Les coordonnées doivent être des entiers.")
          if not(0<=l<axes.shape[0] and 0<=c<axes.shape[1]):
               raise ValueError("Coordonnées hors limites.")
          ax = axes[l,c]
          plot_on_ax(ax,**n_cp)

def config_ax(ax,label_x:str,label_y:str,title_ax:str|None=None):
     """
     Configure les titres, labels, légende et graduations d'une sous-figure.
     Ici on impose que les labels soient des chaînes de caractères car fill l'exige.
     En temps normal dans un titre on peut mettre des eniters aussi.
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


def validate_data_graph(df:pd.DataFrame,nom_colonne_x:str,nom_colonne_y:str):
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
     






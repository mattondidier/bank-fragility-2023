"""Figures du projet : thème graphique commun et fonctions de tracé."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import statsmodels.formula.api as smf
from matplotlib.colors import TwoSlopeNorm
from scipy import stats
from statsmodels.nonparametric.smoothers_lowess import lowess

from fragility.config import DOSSIER_FIGURES

COULEUR_POINTS = "#2563EB"
COULEUR_COURBE = "#DC2626"
GRIS = "#6B7280"
CMAP_CORR = sns.diverging_palette(10, 240, s=80, l=55, as_cmap=True)
NORM_CORR = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
LIBELLES = {
    "car": "CAR (9-31 mars)", "non_assures": "Dépôts non assurés", "perte_latente": "Perte latente / FP",
    "capital": "Capital / actif", "taille": "Taille (log actif)", "liquidite": "Liquidité / actif",
    "immo_commercial": "Immobilier commercial",
    "perte_latente_rc": "Perte latente (racine cubique)", "liquidite_log": "Liquidité (log)",
}


def configurer_style() -> None:
    """Thème épuré : fond blanc, axes discrets, police lisible."""
    sns.set_theme(style="white", context="notebook")
    plt.rcParams.update({
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#9CA3AF", "axes.labelcolor": "#111827",
        "axes.labelsize": 10, "axes.labelweight": "bold",
        "xtick.color": GRIS, "ytick.color": GRIS, "xtick.labelsize": 8, "ytick.labelsize": 8,
    })


def sauvegarder(figure, nom: str, dossier: Path = DOSSIER_FIGURES) -> Path:
    """Enregistre une figure en PNG (haute résolution, marges ajustées) et renvoie son chemin."""
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    chemin = dossier / f"{nom}.png"
    figure.savefig(chemin, dpi=150, bbox_inches="tight", facecolor="white")
    return chemin


def etoiles(p: float) -> str:
    """p-value → étoiles de significativité."""
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else "n.s."


def _titrer(fig, titre: str, sous_titre: str = "") -> None:
    """Titre et sous-titre alignés à gauche, au-dessus des axes."""
    fig.suptitle(titre, fontsize=15, fontweight="bold", x=0.02, ha="left", y=0.99)
    fig.text(0.02, 0.935, sous_titre, fontsize=10, color=GRIS, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))


# ---------------------------------------------------------------------------
# Analyse préalable
# ---------------------------------------------------------------------------


def _tuile_correlation(x, y, **kwargs):
    """Triangle supérieur : tuile colorée selon ρ, valeur et significativité."""
    ax = plt.gca()
    rho, p = stats.pearsonr(x, y)
    ax.set_facecolor(CMAP_CORR(NORM_CORR(rho)))
    couleur = "white" if abs(rho) > 0.5 else "#111827"
    ax.text(0.5, 0.56, f"ρ = {rho:.2f}".replace(".", ","), transform=ax.transAxes,
            ha="center", va="center", fontsize=13, fontweight="bold", color=couleur)
    ax.text(0.5, 0.32, etoiles(p), transform=ax.transAxes, ha="center", va="center", fontsize=10, color=couleur)
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    for cote in ax.spines.values():
        cote.set_visible(False)


def _nuage_lowess(x, y, **kwargs):
    """Triangle inférieur : nuage de points et courbe LOWESS."""
    ax = plt.gca()
    sns.regplot(x=x, y=y, ax=ax, lowess=True,
                scatter_kws={"s": 14, "alpha": 0.55, "color": COULEUR_POINTS, "edgecolor": "white",
                             "linewidths": 0.4},
                line_kws={"color": COULEUR_COURBE, "linewidth": 2})
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)


def _distribution(x, **kwargs):
    """Diagonale : histogramme et densité."""
    sns.histplot(x=x, ax=plt.gca(), bins=25, kde=True, stat="density",
                 color=COULEUR_POINTS, alpha=0.35, edgecolor="white", line_kws={"linewidth": 2})


def tracer_pairplot(donnees, variables, titre, sous_titre=""):
    """Matrice : nuages + LOWESS en bas, distributions en diagonale, corrélations en haut."""
    grille = sns.PairGrid(donnees[variables], height=2.1, diag_sharey=False)
    grille.map_lower(_nuage_lowess)
    grille.map_diag(_distribution)
    grille.map_upper(_tuile_correlation)
    for ax in grille.diag_axes:
        ax.tick_params(left=False, labelleft=False)
    for i, v in enumerate(variables):
        grille.axes[-1, i].set_xlabel(LIBELLES.get(v, v))
        grille.axes[i, 0].set_ylabel(LIBELLES.get(v, v))
    grille.figure.suptitle(titre, fontsize=16, fontweight="bold", x=0.02, ha="left", y=1.04)
    grille.figure.text(0.02, 1.005, sous_titre, fontsize=10, color=GRIS, ha="left")
    grille.figure.text(0.02, -0.015, "Haut : corrélation de Pearson (*** p<0,01  ** p<0,05  * p<0,10  "
                       "n.s. non significatif)   |   Bas : nuage de points et courbe LOWESS",
                       fontsize=8.5, color=GRIS, ha="left")
    return grille


def tracer_heatmap(donnees, variables, titre, sous_titre=""):
    """Matrice de corrélation : palette divergente centrée sur 0, triangle inférieur."""
    corr = donnees[variables].corr().rename(index=LIBELLES, columns=LIBELLES)
    masque = np.triu(np.ones_like(corr, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(corr, mask=masque, ax=ax, cmap=CMAP_CORR, vmin=-1, vmax=1, center=0, square=True,
                annot=True, fmt=".2f", annot_kws={"size": 10}, linewidths=1.5, linecolor="white",
                cbar_kws={"shrink": 0.75, "label": "Corrélation de Pearson (ρ)"})
    ax.tick_params(left=False, bottom=False)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    fig.suptitle(titre, fontsize=15, fontweight="bold", x=0.02, ha="left", y=0.98)
    fig.text(0.02, 0.935, sous_titre, fontsize=10, color=GRIS, ha="left")
    return fig


def tracer_histogrammes(donnees, variables, titre, sous_titre=""):
    """Un histogramme par variable, avec densité, médiane et coefficient d'asymétrie."""
    n_col = 4
    n_lig = int(np.ceil(len(variables) / n_col))
    fig, axes = plt.subplots(n_lig, n_col, figsize=(16, 3.6 * n_lig), squeeze=False)
    for ax, v in zip(axes.flat, variables):
        serie = donnees[v].dropna()
        sns.histplot(serie, ax=ax, bins=30, kde=True, color=COULEUR_POINTS, alpha=0.35,
                     edgecolor="white", line_kws={"linewidth": 2})
        ax.axvline(serie.median(), color=COULEUR_COURBE, linestyle="--", linewidth=1.5)
        ax.set_title(LIBELLES.get(v, v), fontsize=11, fontweight="bold", loc="left")
        ax.text(0.97, 0.92, f"asymétrie = {serie.skew():.2f}".replace(".", ","), transform=ax.transAxes,
                ha="right", fontsize=9, color=GRIS)
        ax.set_xlabel("")
        ax.set_ylabel("")
    for ax in list(axes.flat)[len(variables):]:
        ax.set_visible(False)
    fig.tight_layout(rect=(0, 0, 1, 0.86 if n_lig == 1 else 0.93))
    fig.suptitle(titre, fontsize=15, fontweight="bold", x=0.01, ha="left", y=0.99)
    fig.text(0.01, 0.91 if n_lig == 1 else 0.955, sous_titre, fontsize=10, color=GRIS, ha="left")
    return fig


# ---------------------------------------------------------------------------
# Diagnostics de la régression
# ---------------------------------------------------------------------------


def tracer_influence(tableau, seuil_cook, n_parametres, titre, sous_titre=""):
    """Levier en abscisse, résidu studentisé en ordonnée, bulle proportionnelle au D de Cook.
    Seuls les points influents (D de Cook > 4/n) sont colorés et nommés."""
    n = len(tableau)
    seuil_levier = 2 * n_parametres / n
    normaux = tableau[~tableau["influent"]]
    influents = tableau[tableau["influent"]]

    def taille(d):
        return 30 + 2500 * d

    fig, ax = plt.subplots(figsize=(11, 7))
    ax.scatter(normaux["hat_diag"], normaux["student_resid"], s=taille(normaux["cooks_d"]),
               color="#9CA3AF", alpha=0.45, edgecolor="white", linewidth=0.6, label="Banques")
    ax.scatter(influents["hat_diag"], influents["student_resid"], s=taille(influents["cooks_d"]),
               color=COULEUR_COURBE, alpha=0.75, edgecolor="white", linewidth=0.8,
               label=f"Points influents (D de Cook > 4/n = {seuil_cook:.3f})".replace(".", ","))
    for _, ligne in influents.iterrows():
        ax.annotate(ligne["ticker"], (ligne["hat_diag"], ligne["student_resid"]), xytext=(7, 5),
                    textcoords="offset points", fontsize=9.5, fontweight="bold", color="#111827")
    for y in (-3, 3):
        ax.axhline(y, color=GRIS, linestyle="--", linewidth=1)
    ax.axhline(0, color=GRIS, linewidth=0.8)
    ax.axvline(seuil_levier, color=GRIS, linestyle=":", linewidth=1.2)
    ax.text(seuil_levier, ax.get_ylim()[1], f"  levier élevé (2p/n = {seuil_levier:.3f})".replace(".", ","),
            va="top", fontsize=9, color=GRIS)
    ax.text(ax.get_xlim()[1], 3, "résidu ±3  ", ha="right", va="bottom", fontsize=9, color=GRIS)
    ax.set_xlabel("Levier (hat value)")
    ax.set_ylabel("Résidu studentisé")
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)
    legende = ax.legend(loc="lower right", frameon=False, fontsize=9.5)
    for marqueur in legende.legend_handles:
        marqueur.set_sizes([60])
    _titrer(fig, titre, sous_titre)
    return fig


def tracer_loess(donnees, x, y="car", fractions=(0.3, 0.6), ax=None):
    """Nuage de points, droite MCO et courbes LOESS pour plusieurs largeurs de voisinage."""
    ax = ax or plt.gca()
    ax.scatter(donnees[x], donnees[y], s=16, alpha=0.45, color=COULEUR_POINTS, edgecolor="white", linewidth=0.4)
    droite = smf.ols(f"{y} ~ {x}", data=donnees).fit()
    grille = np.linspace(donnees[x].min(), donnees[x].max(), 100)
    ax.plot(grille, droite.params["Intercept"] + droite.params[x] * grille,
            color=GRIS, linestyle="--", linewidth=1.8, label="Droite MCO")
    for frac, couleur in zip(fractions, [COULEUR_COURBE, "#7C3AED"]):
        courbe = lowess(donnees[y], donnees[x], frac=frac)
        ax.plot(courbe[:, 0], courbe[:, 1], color=couleur, linewidth=2.2, label=f"LOESS (frac = {frac})")
    ax.set_xlabel(LIBELLES.get(x, x))
    ax.set_ylabel(LIBELLES.get(y, y))
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)
    ax.legend(frameon=False, fontsize=9)
    return ax


# ---------------------------------------------------------------------------
# Inférence et test hors échantillon
# ---------------------------------------------------------------------------


def tracer_permutation(simulations, valeur_observee, p_valeur, nom_variable, titre,
                       methode="permutations de Freedman-Lane"):
    """Distribution de la statistique t simulée sous H0 et position de la statistique observée."""
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.histplot(simulations, bins=50, kde=True, ax=ax, color=COULEUR_POINTS, alpha=0.35,
                 edgecolor="white", line_kws={"linewidth": 2})
    ax.axvline(valeur_observee, color=COULEUR_COURBE, linewidth=2.5)
    ax.text(valeur_observee, ax.get_ylim()[1] * 0.9, f"  t observé = {valeur_observee:.2f}".replace(".", ","),
            color=COULEUR_COURBE, fontsize=10, fontweight="bold")
    ax.set_xlabel(f"Statistique t de « {nom_variable} » sous H0 ({len(simulations):,} {methode})".replace(",", " "))
    ax.set_ylabel("Nombre de simulations")
    _titrer(fig, titre, f"p-value unilatérale = {p_valeur:.4f}".replace(".", ",")
            + " · aucune hypothèse de normalité des erreurs")
    return fig


def tracer_classement(classement, titre, sous_titre=""):
    """Distribution des CAR prédits, avec la position des banques hors échantillon."""
    fig, ax = plt.subplots(figsize=(11, 6))
    estimation = classement[classement["echantillon"] == "estimation"]
    sns.histplot(estimation["car_predit"], bins=35, kde=True, ax=ax, color=COULEUR_POINTS,
                 alpha=0.35, edgecolor="white", line_kws={"linewidth": 2})
    hors = classement[classement["echantillon"] == "hors échantillon"]
    for i, (_, ligne) in enumerate(hors.iterrows()):
        ax.axvline(ligne["car_predit"], color=COULEUR_COURBE, linewidth=2)
        ax.text(ligne["car_predit"], ax.get_ylim()[1] * (0.92 - 0.1 * i),
                f" {ligne['ticker']} : rang {ligne['rang']}/{len(classement)}",
                color=COULEUR_COURBE, fontsize=10, fontweight="bold")
    ax.set_xlabel("CAR prédit (plus il est négatif, plus la banque est jugée fragile)")
    ax.set_ylabel("Nombre de banques")
    _titrer(fig, titre, sous_titre)
    return fig

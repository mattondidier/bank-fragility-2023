"""Ligne de commande : python -m fragility [--donnees data] [--resultats resultats] [--figures] [--rapide]."""

import argparse
from pathlib import Path

from fragility.config import DOSSIER_DONNEES, DOSSIER_FIGURES, DOSSIER_RESULTATS, N_BOOTSTRAP, N_PERMUTATIONS
from fragility.pipeline import ecrire_resultats, executer_analyse, resumer, tracer_figures_principales


def main(arguments=None) -> None:
    parseur = argparse.ArgumentParser(prog="python -m fragility",
                                      description="Analyse complète à partir des fichiers de data/.")
    parseur.add_argument("--donnees", type=Path, default=DOSSIER_DONNEES,
                         help="dossier contenant echantillon.csv, prix.csv et marche.csv")
    parseur.add_argument("--resultats", type=Path, default=DOSSIER_RESULTATS,
                         help="dossier où écrire les tableaux de résultats")
    parseur.add_argument("--figures", action="store_true", help="régénérer les figures du README dans figures/")
    parseur.add_argument("--rapide", action="store_true",
                         help="199 simulations au lieu de 2 000 et 4 999 (contrôle rapide)")
    args = parseur.parse_args(arguments)

    n_perm, n_boot = (199, 199) if args.rapide else (N_PERMUTATIONS, N_BOOTSTRAP)
    resultats = executer_analyse(args.donnees, n_permutations=n_perm, n_bootstrap=n_boot)
    print(resumer(resultats))

    fichiers = ecrire_resultats(resultats, args.resultats)
    if args.figures:
        fichiers += tracer_figures_principales(resultats, DOSSIER_FIGURES)
    print(f"\n{len(fichiers)} fichiers écrits :", ", ".join(str(f) for f in fichiers))


if __name__ == "__main__":
    main()

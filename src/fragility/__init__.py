"""Bank Fragility Audit : fragilités de bilan et sanction boursière des banques américaines en mars 2023.

Modules :
    config            paramètres (dates, fenêtres, seuils, formule, tables de classement manuel)
    donnees           API FDIC, SEC, Yahoo Finance, Tiingo ; sauvegarde et relecture de data/
    evenement         rendements, modèle de marché, CAR et BHAR
    variables         ratios de bilan, jeu final, transformations
    regression        MCO, diagnostics, corrections, synthèse des hypothèses, correction de Holm
    inference         permutation de Freedman-Lane, wild bootstrap HC3
    hors_echantillon  classement des banques, référence naïve, précision du décile
    figures           thème graphique et fonctions de tracé
    pipeline          chaîne d'analyse complète (python -m fragility)
"""

__version__ = "1.0.0"

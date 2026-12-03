# Bank Fragility Audit — crise bancaire américaine de 2023

**Les fragilités visibles dans le bilan des banques avant la crise expliquent-elles quelles banques la bourse a le plus sanctionnées en mars 2023 ?**

[![tests](https://github.com/mattondidier/bank-fragility-2023/actions/workflows/tests.yml/badge.svg)](https://github.com/mattondidier/bank-fragility-2023/actions/workflows/tests.yml)

*[English version](README.md)*

---

## Résultats clés

- **Les dépôts non assurés sont la fragilité dominante.** Sur 290 groupes bancaires américains cotés, une part plus élevée de dépôts au-delà de la garantie fédérale de 250 000 $ est associée à un rendement anormal cumulé (CAR) plus négatif pendant la crise : environ **−0,5 à −1,3 point de CAR pour 10 points de dépôts non assurés** en plus, selon l'estimateur.
- **Le résultat est robuste.** Il tient dans **14 spécifications sur 15** (MCO, écarts types HC3, retrait des points influents, M-estimateurs de Huber et bicarré, autres fenêtres d'événement et marché de référence, mesure composée BHAR, fenêtre d'estimation de 120 séances, contrôle quadratique de la taille), dans un **test par permutation de Freedman-Lane** (p = 0,001) et dans un ***wild bootstrap* restreint avec statistique t HC3** (p = 0,002), qui tient compte de l'hétéroscédasticité sans hypothèse de loi. C'est la seule hypothèse principale qui résiste à une **correction de Holm** pour tests multiples. Le lasso le retient comme principale variable.
- **La perte latente sur titres n'explique pas la sanction en moyenne.** Malgré son rôle central dans la faillite de SVB, elle n'est significative dans aucune des 13 spécifications. Le capital n'a protégé que pendant la panique initiale et face aux banques régionales.
- **Les ratios de bilan identifient rétrospectivement les faillites.** Estimé *sans* SVB, Signature Bank et First Republic, le modèle les classe toutes parmi les **4 % de banques les plus fragiles** à partir de leur seul bilan de décembre 2022 (Signature 1re, SVB 3e, First Republic 11e sur 293). Parmi les banques du décile le plus fragile, 41 % ont réellement été parmi les plus sanctionnées, environ quatre fois un classement au hasard. Le modèle étant estimé sur la même crise, c'est un **signal de vulnérabilité**, pas la preuve d'une capacité prédictive pour d'autres crises ; un classement selon les seuls dépôts non assurés donne un résultat proche (précision de 34 % contre 41 % pour le modèle complet) : l'essentiel du signal vient de ce seul ratio.
- **Des limites assumées.** Les ratios de bilan expliquent des tendances moyennes (R² de 7 à 11 %), pas des cas individuels : le R² en validation croisée est négatif. Les banques de conservation de titres (State Street, Northern Trust) sont des faux positifs : la *nature* des dépôts compte, pas seulement leur montant.

![Dépôts non assurés et taille face au CAR : droite MCO contre courbes LOESS](figures/6_loess.png)

![Classement hors échantillon des trois faillites](figures/8_hors_echantillon.png)

## Cadrage de recherche

| Question | Hypothèse | Verdict |
|---|---|---|
| Question principale | Les fragilités de bilan d'avant la crise expliquent le CAR de crise | Oui, principalement par les dépôts non assurés |
| Question secondaire 1 | **H1** dépôts non assurés (−), **H2** perte latente (−), **H1 × H2** interaction (−), **H3** capital (+) | H1 validée ; H2 et interaction rejetées ; H3 conditionnelle |
| Question secondaire 2 | Les résultats sont robustes aux estimateurs, aux points extrêmes et à la mesure du CAR | Oui pour H1 (14/15) |
| Question secondaire 3 | Un modèle estimé sans les faillites les aurait repérées | Oui, rétrospectivement (4 % les plus fragiles) |

## Données

| Source | Contenu | Accès |
|---|---|---|
| **API FDIC BankFind** | Bilans (Call Reports) au 31/12/2022 : actif, dépôts, **dépôts non assurés**, fonds propres, titres au coût amorti et à la juste valeur, prêts | API REST, sans clé |
| **SEC EDGAR** | Sociétés cotées, tickers, places de cotation, État du siège | API REST |
| **Yahoo Finance** (`yfinance`) | Cours quotidiens ajustés, février 2022 – mai 2023, banques encore cotées, SPY et KRE | API |
| **Tiingo** | Cours quotidiens ajustés des **banques radiées** (faillites et rachats depuis 2023) | API REST, clé gratuite |

**Construction de l'échantillon (biais du survivant corrigé).** 999 banques de plus de 1 Md$ d'actif → 946 groupes → 314 groupes cotés en mars 2023, **dont 62 disparus depuis** par faillite ou rachat → 306 avec des cours exploitables → 290 dans l'échantillon d'estimation (SVB, Signature et First Republic mises de côté pour le test hors échantillon ; titres peu liquides et un assureur retirés). Les cours des banques en faillite sont tronqués à leur dernier jour de cotation en bourse (par exemple le 09/03/2023 pour SVB), sans les cours recopiés ni les échanges hors cote. L'unité d'analyse est la société mère cotée ; ses ratios de bilan sont ceux de sa banque principale assurée par la FDIC (Call Report), alors que son cours reflète aussi ses éventuelles activités non bancaires.

## Méthodes

1. **Étude d'événement** (MacKinlay, 1997) : modèle de marché estimé par MCO sur les 250 séances jusqu'au 28/02/2023 ; CAR du 09/03 au 31/03/2023 (robustesse : 09-17/03, 09/03-05/05, et KRE comme marché de référence).
2. **Régression transversale** du CAR sur les ratios de bilan, avec les diagnostics des hypothèses des MCO : VIF, points influents (D de Cook), hétéroscédasticité (Breusch-Pagan), puis WLS, HC3 et **M-estimation robuste**.
3. **Régression pénalisée** (ridge, lasso) dans un `Pipeline` scikit-learn (standardisation à l'intérieur de la validation croisée, sans fuite de données).
4. **ACP** des ratios, **LOESS** pour tester la linéarité (effet de seuil des dépôts non assurés vers 30-35 %, effet de la taille en U), **inférence par simulation de Monte Carlo** (permutation de Freedman-Lane, *wild bootstrap* restreint avec t HC3), **correction de Holm** pour les quatre hypothèses principales. Robustesse de l'étude d'événement : rendements anormaux composés (BHAR) et fenêtre d'estimation de 120 séances (bêtas corrélés à 0,96 avec ceux de la fenêtre de 250 séances).
5. **Test hors échantillon** : classement des trois faillites et précision du décile le plus fragile.

![Test par permutation](figures/7_permutation_h1.png)

## Organisation du dépôt

```
├── notebooks/
│   ├── 01_construction_donnees.ipynb   # API, échantillon, biais du survivant, sauvegarde des données
│   └── 02_analyse.ipynb                # CAR, régressions, diagnostics, robustesse, test hors échantillon
├── src/fragility/                      # paquet Python : les fonctions des notebooks, testées
│   ├── config.py                       # dates, fenêtres, seuils, formule, tables de classement manuel
│   ├── donnees.py                      # API FDIC, SEC, Yahoo Finance, Tiingo ; sauvegarde et relecture
│   ├── evenement.py                    # modèle de marché, CAR, BHAR
│   ├── variables.py                    # ratios de bilan, transformations
│   ├── regression.py                   # MCO, diagnostics, corrections, synthèse, correction de Holm
│   ├── inference.py                    # permutation de Freedman-Lane, wild bootstrap HC3
│   ├── hors_echantillon.py             # classement, référence naïve, précision
│   ├── figures.py                      # thème graphique et tracés
│   └── pipeline.py                     # chaîne d'analyse complète (python -m fragility)
├── tests/                              # pytest, sur données simulées (aucun appel d'API)
├── figures/                            # tous les graphiques (PNG)
├── .github/workflows/tests.yml         # intégration continue : ruff et pytest à chaque push
├── pyproject.toml / requirements.txt
└── .env.example                        # identité SEC et clé Tiingo
```

## Reproduire

```bash
git clone https://github.com/mattondidier/bank-fragility-2023.git
cd bank-fragility-2023
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\Activate.ps1
pip install -r requirements.txt && pip install -e .
cp .env.example .env                                # puis renseigner SEC_USER_AGENT et TIINGO_API_KEY
```

Lancer `01_construction_donnees.ipynb` (il écrit `data/`, non versionné car les cours Tiingo ne peuvent pas être redistribués), puis `02_analyse.ipynb`.

Une fois `data/` constitué, toute l'analyse se relance sans ouvrir de notebook :

```bash
python -m fragility             # tableaux de résultats dans resultats/ (synthèse, Holm, test hors échantillon)
python -m fragility --figures   # régénère aussi les figures du README
pip install -e ".[dev]" && pytest   # tests sur données simulées
```

Sur les mêmes données, le paquet reproduit à l'identique les résultats du notebook 02 (CAR, 13 spécifications, tests par simulation, correction de Holm, classements).

## Outils

Python 3.12 · pandas · NumPy · requests, requests-cache · yfinance · statsmodels · scikit-learn · SciPy · Matplotlib · seaborn · pytest · ruff · GitHub Actions

## Limites et pistes

- Les ratios proviennent du Call Report de la banque principale, pas des comptes consolidés de la société mère (FR Y-9C) : pour les groupes diversifiés, le cours intègre des activités que les ratios ne mesurent pas.
- Pouvoir prédictif individuel faible : les ratios identifient des tendances moyennes.
- Les données FDIC ne distinguent pas les dépôts non assurés opérationnels (stables) des dépôts volatils.
- La perte latente n'est mesurée que sur les titres détenus jusqu'à l'échéance, pas sur les prêts à taux fixe.
- Le test hors échantillon porte sur d'autres banques, pas sur une autre période : un modèle d'alerte précoce devrait être validé sur un autre épisode de tension.
- Toutes les banques partagent la même date d'événement : leurs rendements anormaux sont corrélés, ce qui peut sous-estimer les écarts types La constante absorbe le choc commun et le CAR relatif à KRE retire la composante sectorielle, mais les tests de permutation et de bootstrap supposent des erreurs indépendantes et ne corrigent pas cette corrélation.

## Références

- MacKinlay, A. C. (1997). Event Studies in Economics and Finance. *Journal of Economic Literature*, 35(1), 13–39.
- Davidson, R., & MacKinnon, J. G. (2010). Wild bootstrap tests for IV regression. *Journal of Business & Economic Statistics*, 28(1), 128–144.
- Freedman, D., & Lane, D. (1983). A nonstochastic interpretation of reported significance levels. *Journal of Business & Economic Statistics*, 1(4), 292–298.
- Jiang, E., Matvos, G., Piskorski, T., & Seru, A. (2024). Monetary tightening and U.S. bank fragility in 2023: Mark-to-market losses and uninsured depositor runs? *Journal of Financial Economics*, 159.

---

**Didier Matton** | Ingénieur financier | Data Scientist Full Stack | Python, Django, VBA, BI & LLMs | Finance quantitative

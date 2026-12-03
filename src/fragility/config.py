"""Paramètres du projet : dates, fenêtres, seuils, variables et tables de classement manuel.

Toutes les valeurs reprennent celles des notebooks ; les modifier ici change l'ensemble de l'analyse.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Dossiers (relatifs à la racine du dépôt)
# ---------------------------------------------------------------------------
DOSSIER_DONNEES = Path("data")
DOSSIER_FIGURES = Path("figures")
DOSSIER_RESULTATS = Path("resultats")

# ---------------------------------------------------------------------------
# Sources de données
# ---------------------------------------------------------------------------
URL_FDIC = "https://api.fdic.gov/banks"
URL_SEC_TICKERS = "https://www.sec.gov/files/company_tickers.json"
URL_SEC_BOURSES = "https://www.sec.gov/files/company_tickers_exchange.json"
URL_TIINGO = "https://api.tiingo.com"

DATE_BILAN = "20221231"              # Call Report utilisé pour les ratios
SEUIL_ACTIF = 1_000_000              # milliers de $ : 1 Md$ (déclaration de DEPUNA obligatoire)
DATE_RECENTE = "20260630"            # date récente pour repérer les changements de société mère

CHAMPS_PROJET = [
    "CERT", "NAME", "REPDTE", "ASSET", "DEP", "DEPDOM", "DEPUNA", "EQ",
    "SC", "SCMV", "CHBAL", "LNLSGR", "LNRENRES", "LNREMULT", "LNRECONS",
    "NAMEHCR", "RSSDHCR", "STALP",
]
MONTANTS_FDIC = ["ASSET", "DEP", "DEPDOM", "DEPUNA", "EQ", "SC", "SCMV",
                 "CHBAL", "LNLSGR", "LNRENRES", "LNREMULT", "LNRECONS"]
CHAMPS_INSTITUTIONS = ["CERT", "NAME", "ACTIVE", "ENDEFYMD", "ULTCERT", "CHANGEC1"]

# ---------------------------------------------------------------------------
# Cours de bourse
# ---------------------------------------------------------------------------
DEBUT_COURS = "2022-02-01"
FIN_COURS = "2023-06-01"             # yfinance exclut la date de fin
FIN_COURS_TIINGO = "2023-05-31"      # Tiingo inclut la date de fin
TICKERS_MARCHE = ["SPY", "KRE"]      # marché large ; indice des banques régionales (robustesse)
GRANDS_MARCHES = {"NYSE", "Nasdaq", "TXSE"}

ALIAS_TIINGO = {                     # symbole sous lequel Tiingo range la banque
    "FRC": "FRCB",                   # First Republic : symbole hors cote après la saisie
    "SI": "SICP",                    # Silvergate : action ordinaire de classe A
    "FRBK": "FRBKQ",                 # Republic First : symbole après la faillite (2024)
    "BHLB": "BBT",                   # Berkshire Hills : renommée Beacon Financial (2025)
}
DERNIERE_COTATION = {                # dernier cours en bourse avant la faillite
    "SIVB": "2023-03-09",
    "SBNY": "2023-03-10",
    "FRC": "2023-04-28",
}

# ---------------------------------------------------------------------------
# Étude d'événement
# ---------------------------------------------------------------------------
FIN_ESTIMATION = "2023-02-28"
N_ESTIMATION = 250                   # séances de la fenêtre d'estimation
N_ESTIMATION_COURTE = 120            # robustesse : stabilité des bêtas
MIN_SEANCES_ESTIMATION = 120         # minimum de séances pour estimer le modèle de marché
DEBUT_EVENEMENT, FIN_EVENEMENT = "2023-03-09", "2023-03-31"
FENETRES = {
    "car": ("2023-03-09", "2023-03-31"),
    "car_court": ("2023-03-09", "2023-03-17"),
    "car_long": ("2023-03-09", "2023-05-05"),
}

# ---------------------------------------------------------------------------
# Régression
# ---------------------------------------------------------------------------
RATIOS = ["non_assures", "perte_latente", "capital", "taille", "liquidite", "immo_commercial"]
HORS_ECHANTILLON = ["SIVB", "SBNY", "FRC"]
SEUIL_NULS = 0.20                    # au-delà : titre trop peu échangé, bêta non fiable
EXCLUS_ACTIVITE = {"FAF": "assureur (First American Financial) : la banque est une filiale marginale"}
ACQUEREURS = ["FCNCA", "FLG"]        # rachat de SVB et des dépôts de Signature pendant la crise

COLONNES_REGRESSION = (["ticker", "nom_groupe", "volet", "estimation", "hors_echantillon",
                        "car", "bhar", "car_court", "car_long", "car_kre", "car_est120", "n_car_long"]
                       + RATIOS)

FORMULE = "car ~ non_assures_c * perte_latente_c + capital + taille + liquidite_log + immo_commercial"
FORMULE_QUAD = FORMULE + " + I(taille ** 2)"
VARIABLES_INTERET = ["non_assures_c", "perte_latente_c", "non_assures_c:perte_latente_c", "capital"]
VARIANTES_CAR = ["car", "bhar", "car_court", "car_long", "car_kre", "car_est120"]

HYPOTHESES = [                       # (libellé, variable, signe attendu)
    ("H1 — Dépôts non assurés", "non_assures_c", -1),
    ("H2 — Perte latente", "perte_latente_c", -1),
    ("H1 × H2 — Interaction", "non_assures_c:perte_latente_c", -1),
    ("H3 — Capital", "capital", 1),
]

GRAINE = 11111
N_PERMUTATIONS = 2000
N_BOOTSTRAP = 4999

# ---------------------------------------------------------------------------
# Construction de l'échantillon : tables de classement manuel (notebook 01)
# ---------------------------------------------------------------------------
CERT_FAILLITES = {24735: "SVB", 57053: "Signature", 59017: "First Republic"}

ABREVIATIONS = {                     # abréviations FDIC à développer
    "BCORP": "BANCORP", "BANCORPORATION": "BANCORP",
    "FINL": "FINANCIAL", "FNCL": "FINANCIAL",
    "INTRST": "INTERSTATE", "NATL": "NATIONAL",
    "BCSHS": "BANCSHARES", "BKSHS": "BANKSHARES",
    "HLDG": "HOLDING", "HLDGS": "HOLDINGS",
    "GRP": "GROUP", "SVCS": "SERVICES", "CMNTY": "COMMUNITY",
}
FORMES_JURIDIQUES = {"INC", "CORP", "CORPORATION", "CO", "COMPANY",
                     "LTD", "LLC", "LP", "PLC", "THE", "NA"}

EXCLUSIONS_MANUELLES = {
    "DE": "Deere & Co : société mère non financière",
    "FBLA": "Homonyme probable (Nevada vs Louisiane) et introduction en bourse en 2024",
}
EXCLUS_HORS_CHAMP = {
    58339: "Bank of China : succursale d'une banque étrangère",
    32961: "BlackRock Institutional Trust : société fiduciaire",
    90544: "Depository Trust Co : dépositaire central de titres",
    34629: "Computershare Trust : société fiduciaire",
}

VOLET_B = {                          # CERT → ticker de mars 2023 (banques disparues depuis)
    # Faillites 2023-2024
    24735: "SIVB", 57053: "SBNY", 59017: "FRC", 27330: "SI", 27332: "FRBK",
    # Rachats et fusions 2023-2026
    5649: "DFS", 983: "CMA", 18221: "WBS", 873: "SNV", 11813: "CADE",
    32172: "PPBI", 3076: "IBTX", 4865: "SASR", 58647: "FFWM", 57665: "VBTX",
    23621: "BHLB", 58629: "STEL", 19953: "LBAI", 32489: "HMST", 58458: "HTLF",
    58564: "FFIC", 29845: "PFC", 32178: "LBC", 58648: "CFB", 14843: "MOFG",
    34217: "FBMS", 28710: "NFBK", 8152: "CATC", 59070: "HONE", 33905: "HTBK",
    27408: "EBTC", 7072: "FLIC", 34102: "SMMF", 1208: "GNTY", 58823: "CSTR",
    6837: "AMNB", 30903: "TCFC", 29961: "FSFG", 13879: "CVLY", 30836: "TBNK",
    6947: "EVBN", 58583: "CALB", 58558: "SSBK", 30052: "BLFY", 28262: "ESSA",
    7472: "FNCB", 13716: "MBCN", 90141: "PVBC", 28808: "BFIN", 18467: "SAL",
    29058: "FFNW", 9314: "LMST", 14359: "PWOD", 6892: "OPOF", 27132: "UBFO",
    14863: "LNKB", 29042: "HMNF", 27861: "MLVF",
    # Cas particulier : banque de cartes de Bread Financial (cohérence avec AXP, SYF, DFS)
    27499: "BFH",
}

COMPLEMENT = {                       # CERT → (ticker, volet, justification)
    24045: ("PACW", "B", "PacWest Bancorp (Nasdaq), absorbée par Banc of California (2023)"),
    17798: ("BRKL", "B", "Brookline Bancorp (Nasdaq), fusionnée avec Berkshire Hills (2025)"),
    34618: ("MCBC", "B", "Macatawa Bank Corp (Nasdaq), rachetée par Wintrust (2024)"),
    32541: ("FLG", "A", "New York Community Bancorp (NYSE : NYCB), renommée Flagstar Financial (FLG)"),
    25103: ("SPFI", "A", "South Plains Financial (Nasdaq) ; détenteur FDIC 2022 = son plan d'actionnariat salarié"),
}

EXCLUSIONS_COURS = {
    "CBC": "introduction en bourse après 2022",
    "FRBT": "introduction en bourse après 2022",
    "NPB": "introduction en bourse après 2022",
    "FCBM": "introduction en bourse après 2022",
    "GBC": "introduction en bourse après 2022",
    "CBNA": "introduction en bourse après 2022",
    "COSO": "hors cote (OTC) en 2022-2023, grand marché seulement après",
    "BRKL": "cours introuvables sur Yahoo Finance et sur Tiingo",
}

# Bank Fragility Audit — 2023 U.S. Banking Turmoil

**Did pre-crisis balance-sheet fragilities explain which U.S. banks the stock market punished in March 2023?**

[![tests](https://github.com/mattondidier/bank-fragility-2023/actions/workflows/tests.yml/badge.svg)](https://github.com/mattondidier/bank-fragility-2023/actions/workflows/tests.yml)

*[Version française](README.fr.md)*

---

## Key findings

- **Uninsured deposits are the dominant fragility.** Across 290 listed U.S. bank holding companies, a higher share of deposits above the $250,000 federal guarantee is associated with a more negative cumulative abnormal return (CAR) during the crisis: about **−0.5 to −1.3 percentage points of CAR per 10 points of uninsured deposits**, depending on the estimator.
- **The result is robust.** It holds in **14 of 15 specifications** (OLS, HC3 standard errors, influential points removed, Huber and Tukey bisquare M-estimators, alternative event windows and benchmark, a compounded measure (BHAR), a 120-day estimation window, quadratic size control), in a **Freedman–Lane permutation test** (p = 0.001) and in a **restricted wild bootstrap with HC3 t-statistics** (p = 0.002), which accounts for heteroskedasticity without any distributional assumption. It is the only main hypothesis that survives a **Holm correction** for multiple testing. The lasso selects it as the main variable.
- **Unrealized securities losses do not explain the sanction on average.** Despite their central role at SVB, they are significant in none of 13 specifications. Capital protected banks only during the initial panic and relative to regional peers.
- **Balance-sheet ratios retrospectively identify the failures.** Estimated *without* SVB, Signature Bank and First Republic, the model ranks all three among the **4 % most fragile banks** using only their December 2022 balance sheet (Signature 1st, SVB 3rd, First Republic 11th out of 293). Among banks in the top fragility decile, 41 % were actually among the most sanctioned, about four times a random ranking. Because the model is estimated on the same crisis, this is a **vulnerability signal**, not proof of predictive power for future crises; a ranking on uninsured deposits alone gives a similar result (34 % precision versus 41 % for the full model): most of the signal comes from that single ratio.
- **Honest limits.** Balance-sheet ratios explain average patterns (R² of 7–11 %), not individual outcomes: cross-validated R² is negative. Custody banks (State Street, Northern Trust) are false positives: the *nature* of deposits matters, not only their amount.

![Uninsured deposits and size against the CAR: OLS line versus LOESS curves](figures/6_loess.png)

![Out-of-sample ranking of the three failed banks](figures/8_hors_echantillon.png)

## Research design

| Question | Hypothesis | Verdict |
|---|---|---|
| Main question | Pre-crisis balance-sheet fragilities explain the crisis CAR | Yes, mainly through uninsured deposits |
| Secondary question 1 | **H1** uninsured deposits (−), **H2** unrealized losses (−), **H1 × H2** interaction (−), **H3** capital (+) | H1 validated; H2 and interaction rejected; H3 conditional |
| Secondary question 2 | Results are robust to estimators, outliers and CAR measures | Yes for H1 (14/15) |
| Secondary question 3 | A model estimated without the failed banks would have flagged them | Yes, retrospectively (top 4 %) |

## Data

| Source | Content | Access |
|---|---|---|
| **FDIC BankFind API** | Call Report balance sheets at 31/12/2022: assets, deposits, **uninsured deposits**, equity, securities at amortized cost and fair value, loans | REST API, no key |
| **SEC EDGAR** | Listed companies, tickers, exchanges, headquarters state | REST API |
| **Yahoo Finance** (`yfinance`) | Adjusted daily prices, Feb 2022 – May 2023, banks still listed, SPY and KRE | API |
| **Tiingo** | Adjusted daily prices of **delisted banks** (failures and acquisitions since 2023) | REST API, free key |

**Sample construction (survivorship bias corrected).** 999 banks above $1 bn of assets → 946 holding groups → 314 groups listed in March 2023, **including 62 that have since failed or been acquired** → 306 with usable prices → 290 in the estimation sample (SVB, Signature and First Republic kept aside for the out-of-sample test; illiquid stocks and one insurer removed). Prices of failed banks are truncated at their last exchange trading day (e.g. SVB on 09/03/2023), excluding stale and over-the-counter prices. The unit of analysis is the listed holding company; its balance-sheet ratios are those of its main FDIC-insured bank (Call Report), which the stock price reflects together with any non-bank activities.

## Methods

1. **Event study** (MacKinlay, 1997): market model estimated by OLS on 250 trading days up to 28/02/2023; CAR over 09/03 – 31/03/2023 (robustness: 09–17/03, 09/03–05/05, and KRE as benchmark).
2. **Cross-sectional regression** of the CAR on balance-sheet ratios, with diagnostics from the OLS assumptions: VIF, influential points (Cook's distance), heteroskedasticity (Breusch-Pagan), then WLS, HC3 and **robust M-estimation**.
3. **Penalized regression** (ridge, lasso) in a scikit-learn `Pipeline` (standardization inside cross-validation, no leakage).
4. **PCA** of the ratios, **LOESS** to test linearity (threshold effect of uninsured deposits around 30–35 %, U-shaped size effect), **Monte Carlo inference** (Freedman–Lane permutation test, restricted wild bootstrap with HC3 t-statistics), **Holm correction** for the four main hypotheses. Robustness of the event study: compounded abnormal returns (BHAR) and a 120-day estimation window (betas correlated at 0.96 with the 250-day window).
5. **Out-of-sample test**: ranking of the three failed banks and precision of the top fragility decile.

![Permutation test](figures/7_permutation_h1.png)

## Repository

```
├── notebooks/
│   ├── 01_construction_donnees.ipynb   # APIs, sample, survivorship bias, saved data
│   └── 02_analyse.ipynb                # CAR, regressions, diagnostics, robustness, out-of-sample test
├── src/fragility/                      # Python package: the notebook functions, tested
│   ├── config.py                       # dates, windows, thresholds, formula, manual classification tables
│   ├── donnees.py                      # FDIC, SEC, Yahoo Finance and Tiingo APIs; saving and reloading
│   ├── evenement.py                    # market model, CAR, BHAR
│   ├── variables.py                    # balance-sheet ratios, transformations
│   ├── regression.py                   # OLS, diagnostics, corrections, synthesis, Holm correction
│   ├── inference.py                    # Freedman–Lane permutation, wild bootstrap HC3
│   ├── hors_echantillon.py             # ranking, naive benchmark, precision
│   ├── figures.py                      # chart theme and plots
│   └── pipeline.py                     # full analysis pipeline (python -m fragility)
├── tests/                              # pytest, on simulated data (no API calls)
├── figures/                            # all charts (PNG)
├── .github/workflows/tests.yml         # continuous integration: ruff and pytest on every push
├── pyproject.toml / requirements.txt
└── .env.example                        # SEC user agent and Tiingo key
```

The notebooks are written in French.

## Reproduce

```bash
git clone https://github.com/mattondidier/bank-fragility-2023.git
cd bank-fragility-2023
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt && pip install -e .
cp .env.example .env                                # then fill in SEC_USER_AGENT and TIINGO_API_KEY
```

Run `01_construction_donnees.ipynb` (writes `data/`, not versioned because Tiingo prices cannot be redistributed), then `02_analyse.ipynb`.

Once `data/` exists, the whole analysis runs without opening a notebook:

```bash
python -m fragility             # result tables in resultats/ (synthesis, Holm, out-of-sample test)
python -m fragility --figures   # also regenerates the README figures
pip install -e ".[dev]" && pytest   # tests on simulated data
```

On the same data, the package reproduces the results of notebook 02 exactly (CARs, 13 specifications, simulation tests, Holm correction, rankings).

## Tools

Python 3.12 · pandas · NumPy · requests, requests-cache · yfinance · statsmodels · scikit-learn · SciPy · Matplotlib · seaborn · pytest · ruff · GitHub Actions

## Limitations and next steps

- Low individual predictive power; the ratios identify average patterns.
- Balance-sheet ratios come from the main bank's Call Report, not from consolidated holding-company statements (FR Y-9C): for diversified groups, the stock also prices activities the ratios do not capture.
- FDIC data do not distinguish operational (stable) from volatile uninsured deposits.
- Unrealized losses are measured on held-to-maturity securities only, not on fixed-rate loans.
- The out-of-sample test is across banks, not across time: an early-warning model should be validated on another stress episode.
- All banks share the same event date, so abnormal returns are cross-correlated and standard errors may be understated The intercept absorbs the common shock and the KRE benchmark removes the sector component, but the permutation and bootstrap tests assume independent errors and do not correct for this correlation.

## References

- MacKinlay, A. C. (1997). Event Studies in Economics and Finance. *Journal of Economic Literature*, 35(1), 13–39.
- Davidson, R., & MacKinnon, J. G. (2010). Wild bootstrap tests for IV regression. *Journal of Business & Economic Statistics*, 28(1), 128–144.
- Freedman, D., & Lane, D. (1983). A nonstochastic interpretation of reported significance levels. *Journal of Business & Economic Statistics*, 1(4), 292–298.
- Jiang, E., Matvos, G., Piskorski, T., & Seru, A. (2024). Monetary tightening and U.S. bank fragility in 2023: Mark-to-market losses and uninsured depositor runs? *Journal of Financial Economics*, 159.

---

**Didier Matton** | Financial Engineer | Full-Stack Data Scientist | Python, Django, VBA, BI & LLMs | Quantitative Finance

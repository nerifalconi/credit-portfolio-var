# Risk Management Assignment 4 – Credit Portfolio VaR with a Single-Factor Model

**Financial Engineering – Politecnico di Milano (A.Y. 2024/25) – Group 7**

This Python project measures the credit risk of a bond portfolio with a single-factor model that includes both default and migration risk. It prices the bonds using a rating transition matrix. It then computes the one-year **99% credit VaR** with Monte Carlo simulation and studies how correlation and recovery assumptions affect it. Discounting uses the Euribor curve bootstrapped in Risk Management Assignment 0.

---

## Portfolio and model

On **31 January 2023** the credit desk of Polimi Bank holds **100 zero-coupon bonds**. Each bond matures in 2 years, pays 1 M€, and comes from a different investment-grade issuer.

| Model assumption | Value |
|---|---|
| Risk measure | Credit VaR, 99% confidence, 1-year horizon |
| Risks | Default and migration |
| Rating classes | Investment Grade (IG) and High Yield (HY) |
| Model | Single-factor firm value model |
| Recovery rate | 40% for all issuers |
| Transition matrix | One-year matrix from RM Assignment 2 |

In the single-factor model each issuer's firm value is driven by a common market factor plus its own independent shock. The correlation ρ sets how much they move together. An issuer defaults or is downgraded when its firm value falls below thresholds calibrated on the transition matrix.

---

## Questions

| # | Task |
|---|---|
| 1 | Mark-to-market the portfolio. |
| 2 | Find the 1-year forward price of a zero-coupon bond with 1 year left to maturity, assuming the issuer is still IG in one year. |
| 3 | Same as point 2, assuming the issuer has been downgraded to HY. |
| 4 | Run a Monte Carlo simulation with ρ = 15% and at least 10⁶ scenarios. Compute: (a) the average number of defaults; (b) the average number of downgrades; (c) the 99% VaR with defaults only; (d) the 99% VaR with defaults and migrations. |
| 5 | Repeat the VaR with defaults and migrations for ρ = 0% and ρ = 30%. |
| 6 | Rank the VaRs against the baseline. Discuss how much migration risk matters compared with default risk, and how much correlation matters. |
| 7 | Assume the recovery rate falls to 10% after a downgrade, with the same default probability. Extend the framework to include this risk and support the discussion with numerical results. |

---

## Repository structure

```
.
├── README.md
├── report.pdf              # Results and list of errors found in the starting code
└── src/
    ├── main.py             # Runs all the questions
    ├── bootstrap.py        # Euribor 3M curve (from RM Assignment 0)
    ├── ...                 # Pricing, threshold and Monte Carlo VaR functions
    └── MktData_CurveBootstrap.xls
```

---

## How to run

1. Install the requirements:
   ```bash
   pip install numpy pandas scipy matplotlib python-dateutil xlrd
   ```
2. Run the main script from the `src` folder:
   ```bash
   cd src
   python main.py
   ```

Monte Carlo with 10⁶ scenarios on 100 issuers can take a while and use a lot of memory.

---

## Authors

Group 7: Federico Fabbri, Neri Falconi, Federico Favali, Zixin Susanna Gao

**Contact:** nerifalconi@icloud.com

# Predator-Prey Model with Holling Type II Response and Simultaneous Immigration

Final project for **Mathematical Biology** (MS Mathematics, Fall 2026), Department of Mathematics, COMSATS University Islamabad.

- **Lead:** Kofi Yosua Awougno (`awougno-kofi-josue`)
- **Course Instructor:** Dr. Ifthikar Ahmed
- **Reference paper:** E. Diz-Pita and M. V. Otero-Espinar, *Predator-Prey Models: A Review of Some Recent Advances*, Mathematics **9**(15), 1783 (2021).

---

## Overview

In the literature reviewed by Diz-Pita & Otero-Espinar (2021), immigration in predator-prey models (e.g., Tahara et al., 2018; Sugie & Saito, 2012) is analyzed for **one species at a time**. The case of **simultaneous immigration** in both prey and predator populations was left open.

This project studies the Holling Type II (Rosenzweig-MacArthur type without carrying capacity) system with immigration in both species:

$$\frac{dx}{dt} = rx - \frac{axy}{1+hx} + C_1(x), \qquad \frac{dy}{dt} = \frac{bxy}{1+hx} - ny + C_2(y),$$

for both **constant** ($C_1 = c_1, C_2 = c_2$) and **density-dependent** ($C_1 = c_1/x, C_2 = c_2/y$) immigration.

### Main results
1. **Non-dimensionalization:** reduction from 7 parameters to 4 ($\beta, \delta, \varepsilon_1, \varepsilon_2$).
2. **Positive invariance & equilibria:** positivity of solutions, no extinction equilibria for $\varepsilon_1, \varepsilon_2 > 0$, and proof of a unique positive equilibrium $E^*$.
3. **Exact linear stability & Hopf curve:** closed-form criterion $\varepsilon_1 > u^*[(1+\beta-\delta)u^* - \delta]$ and supercritical Hopf bifurcation curve in the $(c_1, c_2)$-plane.
4. **Nonlinear stability (Lyapunov):** Volterra-type Lyapunov function $V(u,v)$ yielding the sufficient condition $\varepsilon_1 > u^{*2}$ and an explicit basin estimate $\{V < c^*\}$.
5. **Density-dependent extension:** equilibrium existence, closed-form Hopf curve, Lyapunov region, and 2D stability maps showing thresholds 3 to 5 times smaller than in the constant case.

---

## Repository structure

```text
.
├── figures/          # Generated PNG figures used in the slides
│   ├── dd.png
│   ├── equilibrium.png
│   ├── holling.png
│   ├── hopf.png
│   ├── lyapunov.png
│   ├── regimes.png
│   ├── stabmap.png
│   └── thresholds.png
├── latex/            # Beamer presentation sources and compiled PDF
├── python/
│   ├── model.py      # ODE definitions, Jacobians, equilibria, Hopf curves
│   ├── verify.py     # Numerical verification of all analytical claims
│   ├── figures.py    # Script to generate all plots in figures/
│   └── run_all.py    # Runs verification and regenerates all figures
├── .gitignore
├── requirements.txt
└── README.md

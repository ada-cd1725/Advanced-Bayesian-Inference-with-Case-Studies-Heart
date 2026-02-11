# Advanced-Bayesian-Inference-with-Case-Studies-Heart
Bayesian mixture model for treatment effect estimation using MCMC (Metropolis–Hastings), applied to medical count data with a cure component.

## Overview

This project implements a Bayesian Poisson cure model to evaluate the effect of a medical treatment on count data.

The objective is to distinguish between:
- patients who are truly cured (structural zeros),
- patients who remain affected but experience a reduction in event rate.

The model is applied to ventricular premature contraction (PVC) counts measured before and after treatment.

---

## Statistical Model

For each patient i:

- x_i: count before treatment
- y_i: count after treatment

We assume a mixture model:

- With probability θ, the patient is cured (structural zero).
- With probability 1 − θ, post-treatment counts follow a Poisson reduction model.

After conditioning on t_i = x_i + y_i, we obtain a binomial mixture with cure component:

P(y_i = 0) = θ + (1 − θ)(1 − p)^(t_i)

P(y_i = k) = (1 − θ) * C(t_i, k) * p^k * (1 − p)^(t_i − k)

Parameters are reparameterized as:
- α = log(β)
- δ = logit(θ)

with weakly informative Gaussian priors.

---

## Implementations

### 1) Metropolis–Hastings (from scratch)
File: `src/mh_poisson_cure_model.py`

- Custom MH sampler
- Random-walk Gaussian proposals
- Burn-in handling
- Posterior summaries
- Credible intervals

### 2) Hamiltonian Monte Carlo (NUTS via NumPyro)
File: `src/poisson_cure_model.py`

- Automatic HMC using NUTS
- Efficient posterior sampling
- Deterministic transformation for β and θ

---

## Results

Posterior inference suggests:

- A substantial proportion of cured patients
- A significant reduction in event rate among non-cured patients
- Consistent estimates across MH and NUTS implementations

The two approaches produce stable and comparable posterior distributions, supporting the robustness of the model.

---

## Project Structure

- `notebooks/`
  Exploratory analysis and visual diagnostics

- `src/`
  Model implementation (MH and NUTS versions)

- `report/`
  Final project report (PDF)

---

## Dependencies

Python 3.9+

Main libraries:
- numpy
- scipy
- matplotlib
- seaborn
- jax
- numpyro


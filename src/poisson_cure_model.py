import numpy as np
import jax.numpy as jnp
import jax.random as random

import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from jax.scipy.special import gammaln


# Data
x = np.array([6, 9, 17, 22, 7, 5, 5, 14, 9, 7, 9, 51])
y = np.array([5, 2, 0, 0, 2, 1, 0, 0, 0, 0, 13, 0])
n = len(x)


# Log-likelihood
def logpmf_cure_binomial(y_i, t_i, p, theta):

    log_prob_y0 = jnp.log(theta + (1 - theta) * ((1 - p) ** t_i))

    coef_binomial = (
        gammaln(t_i + 1)
        - gammaln(y_i + 1)
        - gammaln(t_i - y_i + 1)
    )

    log_prob_ypos = (
        jnp.log(1 - theta)
        + coef_binomial
        + y_i * jnp.log(p)
        + (t_i - y_i) * jnp.log(1 - p)
    )

    return jnp.where(y_i == 0, log_prob_y0, log_prob_ypos)


# Model
def heart_model(x, y):

    alpha = numpyro.sample("alpha", dist.Normal(0., 10.))
    delta = numpyro.sample("delta", dist.Normal(0., 10.))

    p = 1.0 / (1.0 + jnp.exp(-alpha))
    theta = 1.0 / (1.0 + jnp.exp(-delta))

    beta = jnp.exp(alpha)

    numpyro.deterministic("beta", beta)
    numpyro.deterministic("theta", theta)

    for i in range(len(x)):
        t_i = x[i] + y[i]
        loglik = logpmf_cure_binomial(y[i], t_i, p, theta)
        numpyro.factor(f"loglike_{i}", loglik)



# Run MCMC

def main():

    kernel = NUTS(heart_model)
    mcmc = MCMC(kernel, num_warmup=2000, num_samples=10000, num_chains=1)

    rng_key = random.PRNGKey(0)
    mcmc.run(rng_key, x=x, y=y)

    mcmc.print_summary()

    samples = mcmc.get_samples()

    print("\nPosterior means:")
    print(f"alpha = {jnp.mean(samples['alpha']):.4f}")
    print(f"beta  = {jnp.mean(samples['beta']):.4f}")
    print(f"delta = {jnp.mean(samples['delta']):.4f}")
    print(f"theta = {jnp.mean(samples['theta']):.4f}")


if __name__ == "__main__":
    main()

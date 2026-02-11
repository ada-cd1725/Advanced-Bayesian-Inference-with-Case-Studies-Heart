import numpy as np
import math



# Data

x = np.array([6, 9, 17, 22, 7, 5, 5, 14, 9, 7, 9, 51])
y = np.array([5, 2, 0, 0, 2, 1, 0, 0, 0, 0, 13, 0])

n = len(x)
t = x + y  # total counts


# Utility functions

def log_factorial(n):
    return math.lgamma(n + 1)


def log_binomial_coeff(t_i, y_i):
    return (
        log_factorial(t_i)
        - log_factorial(y_i)
        - log_factorial(t_i - y_i)
    )


def logistic(u):
    return 1.0 / (1.0 + math.exp(-u))



# Log-likelihood

def log_likelihood(alpha, delta):

    p = logistic(alpha)
    theta = logistic(delta)

    loglik = 0.0

    for i in range(n):

        if y[i] == 0:
            value = theta + (1 - theta) * ((1 - p) ** t[i])

            if value <= 0:
                return -np.inf

            loglik += math.log(value)

        else:
            if (1 - theta) <= 0:
                return -np.inf

            loglik += math.log(1 - theta)
            loglik += log_binomial_coeff(t[i], y[i])
            loglik += y[i] * math.log(p)
            loglik += (t[i] - y[i]) * math.log(1 - p)

    return loglik



# Log-prior (Normal(0, 10))

def log_prior(alpha, delta):

    sigma = 10.0
    const = -math.log(sigma * math.sqrt(2.0 * math.pi))

    lp_alpha = const - (alpha ** 2) / (2.0 * sigma ** 2)
    lp_delta = const - (delta ** 2) / (2.0 * sigma ** 2)

    return lp_alpha + lp_delta


def log_posterior(alpha, delta):
    return log_prior(alpha, delta) + log_likelihood(alpha, delta)



# Metropolis-Hastings

def metropolis_hastings(
    n_iter=12000,
    proposal_std_alpha=0.3,
    proposal_std_delta=0.3,
    seed=0
):

    np.random.seed(seed)

    alpha_chain = np.zeros(n_iter)
    delta_chain = np.zeros(n_iter)

    alpha_current = 0.0
    delta_current = 0.0
    log_post_current = log_posterior(alpha_current, delta_current)

    for i in range(n_iter):

        alpha_prop = np.random.normal(alpha_current, proposal_std_alpha)
        delta_prop = np.random.normal(delta_current, proposal_std_delta)

        log_post_prop = log_posterior(alpha_prop, delta_prop)

        log_accept_ratio = log_post_prop - log_post_current

        if math.log(np.random.rand()) < log_accept_ratio:
            alpha_current = alpha_prop
            delta_current = delta_prop
            log_post_current = log_post_prop

        alpha_chain[i] = alpha_current
        delta_chain[i] = delta_current

    return alpha_chain, delta_chain



# Main

def main():

    burn_in = 2000

    alpha_chain, delta_chain = metropolis_hastings()

    alpha_post = alpha_chain[burn_in:]
    delta_post = delta_chain[burn_in:]

    beta_post = np.exp(alpha_post)
    theta_post = 1.0 / (1.0 + np.exp(-delta_post))

    print("Posterior sample size:", len(alpha_post))
    print(f"Mean alpha = {np.mean(alpha_post):.4f}")
    print(f"Mean beta  = {np.mean(beta_post):.4f}")
    print(f"Mean delta = {np.mean(delta_post):.4f}")
    print(f"Mean theta = {np.mean(theta_post):.4f}")

    ci_beta = np.percentile(beta_post, [2.5, 97.5])
    ci_theta = np.percentile(theta_post, [2.5, 97.5])

    print(f"95% CI beta  = [{ci_beta[0]:.3f}, {ci_beta[1]:.3f}]")
    print(f"95% CI theta = [{ci_theta[0]:.3f}, {ci_theta[1]:.3f}]")


if __name__ == "__main__":
    main()

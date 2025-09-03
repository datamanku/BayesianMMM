
# Explanation of Bayesian Marketing Mix Model Code

## Data Generation

- Created synthetic datasets for TV and Social media advertising spends.
- Sales is modeled as a linear combination of these spends plus noise.

## Bayesian Model

- Priors set for intercept (`alpha`) and coefficients (`beta_tv`, `beta_social`).
- Noise (`sigma`) modeled as HalfNormal to ensure positivity.
- Expected sales (`mu`) modeled as a linear function of spends.
- Observed sales data linked to the model with Normal likelihood.

## Inference

- Used Markov Chain Monte Carlo (MCMC) to sample from posterior distributions.
- Posterior outputs represent updated beliefs about parameters after seeing data.

## Results

- Summarized parameter estimates and 95% credible intervals.
- Plotted posterior distributions to visually assess certainty and range.

This foundational example demonstrates essential Bayesian inference and predictive modeling skills for marketing analytics roles.


import numpy as np
import pandas as pd
import pymc3 as pm
import arviz as az
import matplotlib.pyplot as plt

def main():
    # Step 1: Create synthetic marketing data
    np.random.seed(42)
    n = 100
    tv_spend = np.random.normal(100, 20, n)
    social_spend = np.random.normal(50, 10, n)
    
    true_alpha = 30
    true_beta_tv = 0.5
    true_beta_social = 1.5
    true_sigma = 10
    
    sales = true_alpha + true_beta_tv * tv_spend + true_beta_social * social_spend + np.random.normal(0, true_sigma, n)
    
    data = pd.DataFrame({
        'tv_spend': tv_spend,
        'social_spend': social_spend,
        'sales': sales
    })
    
    # Step 2: Define Bayesian multivariate regression model
    with pm.Model() as marketing_mix_model:
        alpha = pm.Normal('alpha', mu=0, sigma=100)
        beta_tv = pm.Normal('beta_tv', mu=0, sigma=10)
        beta_social = pm.Normal('beta_social', mu=0, sigma=10)
        sigma = pm.HalfNormal('sigma', sigma=10)
    
        mu = alpha + beta_tv * data['tv_spend'] + beta_social * data['social_spend']
        sales_obs = pm.Normal('sales_obs', mu=mu, sigma=sigma, observed=data['sales'])
    
        # Step 3: Sample from posterior
        trace = pm.sample(2000, tune=1000, target_accept=0.95, return_inferencedata=True)
    
    # Step 4: Print summary and plot results
    print(az.summary(trace, hdi_prob=0.95))
    az.plot_posterior(trace)
    plt.show()

if __name__ == "__main__":
    main()

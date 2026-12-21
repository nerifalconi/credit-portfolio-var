"""
Mathematical Engineering - Financial Engineering, FY 2024-2025
Risk Management - Exercise 3: Equity Portfolio VaR/ES and Counterparty Risk
"""

from enum import Enum
import numpy as np
import pandas as pd
from scipy.stats import norm
from typing import Optional, Tuple, Union
from numpy.typing import NDArray
from scipy.integrate import quad

from boot import yearfrac


class OptionType(Enum):
    """
    Types of options.
    """
    CALL = "call"
    PUT = "put"


def compute_VaR_for_rho(
        rho: float,
        transition_matrix: pd.DataFrame,
        df_expiry: float,
        recovery_rate: float,
        frwdis6mesi: float,
        df_1y2ydef: float,
        df_1y2yHY: float,
        bond_mtm: float,
        face_value: float,
        issuers_num: int,
        mc_simulations: int,
        only_default: bool = False,
        seed: int = 0
) -> float:
    """
        Computes the 99% Monte Carlo Value at Risk (VaR) for a credit portfolio of zero-coupon bonds,
        using a single-factor Gaussian copula model, including default and migration risk.
    """
    # Initialize random number generator with a fixed seed
    rng = np.random.default_rng(seed=seed)

    # Generate idiosyncratic shocks for each issuer and a common systematic factor
    epsilon = rng.normal(size=(mc_simulations, issuers_num))
    y = rng.normal(size=(mc_simulations, 1))

    # Compute default threshold using inverse CDF
    barrier_default = norm.ppf(transition_matrix.loc["IG", "Def"])

    # Compute downgrade threshold
    if only_default:
        barrier_downgrade = barrier_default  # Ignore downgrades
    else:
        barrier_downgrade = norm.ppf(transition_matrix.loc["IG", "Def"] + transition_matrix.loc["IG", "HY"])

    # Single-factor latent variable model
    v = np.sqrt(rho) * y + np.sqrt(1 - rho) * epsilon

    # Count default and, if only_default=False, count also downgrade
    vecdef = np.sum(v < barrier_default, axis=1)
    if only_default:
        vecdown = 0  # escludiamo il rischio di downgrade
        vecstay = issuers_num - vecdef
        avgdowngrade=0
    else:
        vecdown = np.sum((v < barrier_downgrade) & (v >= barrier_default), axis=1)
        vecstay = issuers_num - vecdef - vecdown
        avgdowngrade = np.mean(vecdown)


    # Compute average number of defaults and downgrades
    avgdefault = np.mean(vecdef)


    # Compute forward price 1 year
    if only_default:
        price1y = ((vecdef * recovery_rate * frwdis6mesi +
                    vecstay * df_1y2ydef) / issuers_num) * face_value
    else:
        price1y = ((vecdef * recovery_rate * frwdis6mesi +
                    vecdown * df_1y2yHY +
                    vecstay * df_1y2ydef) / issuers_num) * face_value

    # Compute loss per scenario
    lossexd = bond_mtm / df_expiry - price1y
    # Sort losses in descending order to compute VaR
    lossordexd = np.sort(lossexd)[::-1]

    # Index of the 1% quantile
    idx = int(np.ceil(0.01 * mc_simulations)) - 1
    # Compute VaR
    VaR_ex = lossordexd[idx] * issuers_num

    return VaR_ex, avgdefault, avgdowngrade, lossexd






def black_scholes_option_pricer(
    S: float,
    K: float,
    ttm: float,
    r: float,
    sigma: float,
    d: float,
    option_type: OptionType = OptionType.PUT,
    return_delta_gamma: bool = False,
) -> Union[float, Tuple[float, float, float]]:
    """
    Return the price (and possibly delta and gamma) of an option according to the Black-Scholes
    formula.

    Parameters:
        S (float): Current stock price.
        K (float): Strike price.
        ttm (float): Time to maturity.
        r (float): Risk-free rate.
        sigma (float): Implied volatility.
        d (float): Dividend yield.
        option_type (OptionType, {'put', 'call'}): Option type, default to put.
        return_delta_gamma (bool): If True the option delta and gamma are returned.

    Returns:
        Union[float, Tuple[float, float, float]]: Option price (and possibly delta and gamma).
    """

    d1 = (np.log(S / K) + (r - d + sigma**2 / 2) * ttm) / (sigma * np.sqrt(ttm))
    d2 = d1 - sigma * np.sqrt(ttm)

    if option_type == OptionType.CALL:
        if return_delta_gamma:
            return (
                S * np.exp(-d * ttm) * norm.cdf(d1)
                - K * np.exp(-r * ttm) * norm.cdf(d2),
                np.exp(-d * ttm) * norm.cdf(d1),
                np.exp(-d * ttm) * norm.pdf(d1) / (S * sigma * ttm ** (0.5)),
            )
        else:
            return S * np.exp(-d * ttm) * norm.cdf(d1) - K * np.exp(
                -r * ttm
            ) * norm.cdf(d2)
    elif option_type == OptionType.PUT:
        if return_delta_gamma:
            return (
                K * np.exp(-r * ttm) * norm.cdf(-d2)
                - S * np.exp(-d * ttm) * norm.cdf(-d1),
                -np.exp(-d * ttm) * norm.cdf(-d1),
                -np.exp(d * ttm) * norm.pdf(-d1) * (-1 / (S * sigma * ttm ** (0.5))),
            )
        else:
            return K * np.exp(-r * ttm) * norm.cdf(-d2) - S * np.exp(
                -d * ttm
            ) * norm.cdf(-d1)
    else:
        raise ValueError("Invalid option type.")



def principal_component_analysis(
    matrix: NDArray[np.float64],
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Given a matrix, returns the eigenvalues vector and the eigenvectors matrix.
    """

    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    # Sorting from greatest to lowest the eigenvalues and the eigenvectors
    sort_indices = eigenvalues.argsort()[::-1]

    return eigenvalues[sort_indices], eigenvectors[:, sort_indices]


def gaussian_var_es(
    mu: pd.Series,
    sigma: pd.DataFrame,
    alpha: float,
    weights: pd.Series,
    ptf_notional: float = 1e6,
    delta: float = 1,
) -> Tuple[float, float]:
    """
    Return VaR and ES computed via Gaussian parametric approach according to the following formulas:
        VaR_{alpha} = delta * mu + sqrt(delta) * sigma * VaR^{std}_{alpha}, where
            VaR^{std}_{alpha} = N^{-1}(alpha) and N is the standard normal cumulative distribution
            function.
        ES_{alpha} = delta * mu + sqrt(delta) * sigma * ES^{std}_{alpha}, where
            ES^{std}_{alpha} = phi(N^{-1}(alpha)) / (1 - alpha) and phi is the standard normal
            probability density function.

    Parameters:
        mu (pd.Series): Series of mean returns.
        sigma (pd.DataFrame): Returns covariance matrix.
        alpha (float): Confidence level.
        weights (pd.Series): Portfolio weights (considered unchanged).
        ptf_notional (float): Portfolio notional, default to 1MM.
        delta (float): Scaling factor, default to 1 i.e. no adjusment is performed.

    Returns:
        Tuple[float, float]: VaR and ES.
    """

    var = norm.ppf(alpha)

    var1 = -delta * np.dot(np.array(mu), np.array(weights)) + np.sqrt(delta)*np.sqrt(np.dot(np.dot(np.array(weights), np.array(sigma)), np.array(weights))) * var

    ES=norm.pdf(norm.ppf(alpha))/(1-alpha)
    ES1 = -delta * np.dot(np.array(mu), np.array(weights)) + np.sqrt(delta) * np.sqrt(np.dot(np.dot(np.array(weights), np.array(sigma)), np.array(weights))) *ES
    var1*=ptf_notional
    ES1*=ptf_notional



    return var1,ES1



def hs_var_es(
    returns: pd.DataFrame,
    alpha: float,
    weights: pd.Series,
    ptf_notional: float = 1e6,
    delta: float = 1,
    lambda_: Optional[float] = None,
) -> Tuple[float, float]:
    """
    Return VaR and ES computed via possibly weighted historical simulation:

    Parameters:
        returns (pd.DataFrame): Returns.
        alpha (float): Confidence level.
        weights (pd.Series): Portfolio weights (considered unchanged).
        ptf_notional (float): Portfolio notional, default to 1MM.
        delta (float): Scaling factor, default to 1 i.e. no adjusment is performed.
        lambda_ (Optional[float]): Decay factor for weighted historical simulation, default to None
            i.e. standard historical simulation is performed.

    Returns:
        Tuple[float, float]: VaR and ES.
    """
    if (lambda_==None):
        Lt = -ptf_notional * np.dot(np.array(weights), returns.transpose())
        Lt_array = np.array([x.item() for x in Lt])
        Lt_ordinati = np.sort(Lt_array)[::-1]
        parte_int = np.floor(len(Lt_ordinati) * (1 - alpha))
        VaR = Lt_ordinati[int(parte_int) - 1]

        ES = np.mean(Lt_ordinati[0:int(parte_int)])
    else:
        c = (1 - lambda_) / (1 - lambda_ ** (len(returns)))
        dateutili = returns.index
        newweights = [c * (lambda_) ** (len(dateutili)-1-i) for i in range(len(dateutili))]

        Lt = -ptf_notional * np.dot(np.array(weights), returns.transpose())
        Lt_array = np.array([x.item() for x in Lt])
        Lt_weight_pairs = list(zip(Lt_array, newweights))
        Lt_weight_pairs_sorted = sorted(Lt_weight_pairs, key=lambda x: x[0], reverse=True)
        Lt_ordinati, newweights_ordinati = zip(*Lt_weight_pairs_sorted)
        Lt_ordinati = np.array(Lt_ordinati)
        newweights_ordinati = np.array(newweights_ordinati)
        somma=0
        i=0
        while(somma<=1-alpha):
            somma+=newweights_ordinati[i]
            i+=1

        VaR = Lt_ordinati[i-1]
        ES = np.dot(newweights_ordinati[0:i], Lt_ordinati[0:i])/sum(newweights_ordinati[0:i])


    # !!! IMPLEMENT THE FUNCTION !!!
    return VaR, ES



def plausility_check(
    returns: pd.DataFrame,
    weights: pd.Series,
    alpha: float,
    ptf_notional: float = 1e6,
    delta: float = 1,
) -> float:
    """
    Perform plausibility check on a portfolio VaR estimating its order of magnitude.

    Parameters:
        returns (pd.DataFrame): Returns.
        weights (pd.Series): Portfolio weights.
        alpha (float): Confidence level.
        ptf_notional (float): Portfolio notional, default to 1MM.
        delta (float): Scaling factor, default to one, i.e. no scaling is performed.

    Returns:
        float: Portfolio VaR order of magnitude.
    """

    sVaR = (
        -ptf_notional
        * weights
        * returns.quantile(q=[1 - alpha, alpha], axis=0).T.abs().sum(axis=1)
        / 2
    )

    return np.sqrt(delta * np.dot(sVaR, np.dot(returns.corr(), sVaR)))


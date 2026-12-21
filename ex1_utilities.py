"""
Mathematical Engineering - Financial Engineering, FY 2024-2025
Risk Management - Exercise 1: Hedging a Swaption Portfolio
"""

from enum import Enum
import numpy as np
import pandas as pd
import datetime as dt
import calendar
from datetime import datetime, date
from scipy.interpolate import interp1d
import numpy as np

import scipy.stats as st


from typing import Iterable, Union, List, Union, Tuple



class SwapType(Enum):
    """
    Types of swaptions.
    """

    RECEIVER = "receiver"
    PAYER = "payer"

def datenum(end_date):
    """
        Converts a given date into a numerical representation (Matlab datenum).
        :param end_date: The date to be converted
        :return: The converted date
    """
    # start_date è la settlement date:  2-feb-2023 (datenum 738919)
    start_date = datetime(2023, 2, 2)
    delta=end_date-start_date
    return delta.days+738919

def yearfrac(start_date: date, end_date: date, convention) -> float:
    """
    Replicates MATLAB's yearfrac function for ACT/360, ACT/365, and EU 30/360.
    :param start_date: Start date as a datetime.date object.
    :param end_date: End date as a datetime.date object.
    :param convention: Day count basis (0 = ACT/360, 1 = ACT/365, 2 = EU 30/360).
    :return: Year fraction as a float.
    """
    if convention == 0:  # ACT/360
        return (end_date - start_date).days / 360.0
    elif convention == 1:  # ACT/365
        return (end_date - start_date).days / 365.0
    elif convention == 2:  # EU 30/360
        d1, m1, y1 = start_date.day, start_date.month, start_date.year
        d2, m2, y2 = end_date.day, end_date.month, end_date.year

        # Apply EU 30/360 rules
        d1 = min(d1, 30)
        d2 = 30 if (d1 == 30 and d2 == 31) else min(d2, 30)

        return ((y2 - y1) * 360 + (m2 - m1) * 30 + (d2 - d1)) / 360.0
    else:
        raise ValueError("Unsupported convention")


def zeroRates(dates, discounts):
    """
    Calcola gli zero rates dai fattori di sconto.

    INPUT:
        dates: lista di datetime, scadenze degli strumenti di interesse.
        discounts: lista di fattori di sconto corrispondenti alle date.

    OUTPUT:
        Zero rates annualizzati (%), composti in maniera continua.
    """
    # Data di settlement (hard-coded come nel MATLAB originale)
    settlement = datetime(2023, 2, 2)

    # Calcola le frazioni anno tra la data di settlement e ciascuna data
    delta = np.array([yearfrac(settlement, date, 1) for date in dates[:len(discounts)]])

    # Calcola zero rates (continuamente composti)
    zRates = (-np.log(discounts) / delta) * 100

    return zRates
def disc(dates, rates):
    """
    Calcola gli zero rates dai fattori di sconto.

    INPUT:
        dates: lista di datetime, scadenze degli strumenti di interesse.
        discounts: lista di fattori di sconto corrispondenti alle date.

    OUTPUT:
        Zero rates annualizzati (%), composti in maniera continua.
    """
    # Data di settlement (hard-coded come nel MATLAB originale)
    settlement = datetime(2023, 2, 2)

    # Calcola le frazioni anno tra la data di settlement e ciascuna data
    delta = np.array([yearfrac(settlement, date, 1) for date in dates[:len(rates)]])

    # Calcola zero rates (continuamente composti)
    zRates = np.exp(-rates * delta)

    return zRates

# def getDiscount(dates, discounts, datepag):
#     delta = yearfrac(dates[0], datepag, 1)
#     zrate = zeroRates(dates[1:], discounts[1:]) / 100
#     f = interp1d(
#         [d for d in dates[1:]],
#         zrate,
#         kind='linear',
#         fill_value="extrapolate"
#     )
#     ratenuovi = f(datepag)
#     discountnuovi = np.exp(-ratenuovi * delta)
#     return discountnuovi


def getDiscount(dates, discounts, datepags):
    """
    Calcola i fattori di sconto per una serie di date di pagamento (datepags)
    utilizzando i tassi zero derivati dai fattori di sconto degli strumenti.

    Parametri:
        dates: lista di datetime, dove dates[0] è la data di settlement e le altre le scadenze.
        discounts: lista di fattori di sconto corrispondenti alle date.
        datepags: lista (o array) di datetime per cui calcolare il fattore di sconto.

    Ritorna:
        Array numpy dei fattori di sconto per ciascuna data in datepags.
    """
    # La data di settlement è la prima data della lista.
    settlement = dates[0]

    # Calcola il delta in anni (usando ACT/365) per ogni data di pagamento
    delta = np.array([yearfrac(settlement, dp, 1) for dp in datepags])

    # Calcola i tassi zero (continuamente composti, in frazioni) dagli strumenti
    # Utilizza le date degli strumenti a partire dal secondo elemento
    zrates = zeroRates(dates[1:], discounts[1:]) / 100.0

    # Per l'interpolazione, convertiamo le date in frazioni d'anno (rispetto al settlement)
    x_instruments = np.array([yearfrac(settlement, d, 1) for d in dates[1:]])
    x_payments = np.array([yearfrac(settlement, dp, 1) for dp in datepags])

    # Interpolazione lineare dei tassi zero per ottenere il tasso a ciascuna data di pagamento
    f = interp1d(x_instruments, zrates, kind='linear', fill_value="extrapolate")
    interpolated_rates = f(x_payments)

    # Calcola il fattore di sconto per ciascuna data: exp(-tasso * tempo)
    discount_factors = np.exp(-interpolated_rates * delta)

    return discount_factors


def business_date_offset(
    base_date: Union[dt.date, pd.Timestamp],
    year_offset: int = 0,
    month_offset: int = 0,
    day_offset: int = 0,
) -> Union[dt.date, pd.Timestamp]:
    """
    Return the closest following business date to a reference date after applying the specified offset.

    Parameters:
        base_date (Union[dt.date, pd.Timestamp]): Reference date.
        year_offset (int): Number of years to add.
        month_offset (int): Number of months to add.
        day_offset (int): Number of days to add.

    Returns:
        Union[dt.date, pd.Timestamp]: Closest following business date to ref_date once the specified
            offset is applied.
    """

    # Adjust the year and month
    total_months = base_date.month + month_offset - 1
    year, month = divmod(total_months, 12)
    year += base_date.year + year_offset
    month += 1

    # Adjust the day and handle invalid days
    day = base_date.day
    try:
        adjusted_date = base_date.replace(
            year=year, month=month, day=day
        ) + dt.timedelta(days=day_offset)
    except ValueError:
        # Set to the last valid day of the adjusted month
        last_day_of_month = calendar.monthrange(year, month)[1]
        adjusted_date = base_date.replace(
            year=year, month=month, day=last_day_of_month
        ) + dt.timedelta(days=day_offset)

    # Adjust to the closest business day
    if adjusted_date.weekday() == 5:  # Saturday
        adjusted_date += dt.timedelta(days=2)
    elif adjusted_date.weekday() == 6:  # Sunday
        adjusted_date += dt.timedelta(days=1)

    return adjusted_date


def date_series(
    t0: Union[dt.date, pd.Timestamp], t1: Union[dt.date, pd.Timestamp], freq: int
) -> Union[List[dt.date], List[pd.Timestamp]]:
    """
    Return a list of dates from t0 to t1 inclusive with frequency freq, where freq is specified as
    the number of dates per year.
    """

    dates = [t0]
    while dates[-1] < t1:
        dates.append(business_date_offset(t0, month_offset=len(dates) * 12 // freq))
    if dates[-1] > t1:
        dates.pop()
    if dates[-1] != t1:
        dates.append(t1)

    return dates


def swaption_price_calculator(
    S0: float,
    strike: float,
    ref_date: Union[dt.date, pd.Timestamp],
    expiry: Union[dt.date, pd.Timestamp],
    underlying_expiry: Union[dt.date, pd.Timestamp],
    sigma_black: float,
    freq: int,
    discount_factors: pd.Series,
    fixed_leg_schedule: List[dt.datetime],
    fwd_start_date: dt.datetime,
    swaption_type: SwapType = SwapType.RECEIVER,
    compute_delta: bool = False
) -> Union[float, Tuple[float, float]]:
    """
    Return the swaption price defined by the input parameters.

    Parameters:
        S0 (float): Forward swap rate.
        strike (float): Swaption strike price.
        ref_date (Union[dt.date, pd.Timestamp]): Value date.
        expiry (Union[dt.date, pd.Timestamp]): Swaption expiry date.
        underlying_expiry (Union[dt.date, pd.Timestamp]): Underlying forward starting swap expiry.
        sigma_black (float): Swaption implied volatility.
        freq (int): Number of times a year the fixed leg pays the coupon.
        discount_factors (pd.Series): Discount factors.
        swaption_type (SwaptionType ["receiver", "payer"]): Swaption type, default to receiver.
        swaption_type (SwapType): Swaption type, default to receiver.

    Returns:
        Union[float, Tuple[float, float]]: Swaption price (and possibly delta).
    """
    d1 = (1/(sigma_black*np.sqrt(yearfrac(ref_date, expiry, 1))))*np.log(S0/strike)+0.5*sigma_black * np.sqrt(yearfrac(ref_date, expiry, 1))
    d2 = (1/(sigma_black*np.sqrt(yearfrac(ref_date, expiry, 1))))*np.log(S0/strike)-0.5*sigma_black * np.sqrt(yearfrac(ref_date, expiry, 1))
    BPV = 0

    for i in range(1, len(fixed_leg_schedule)):
        BPV += discount_factors[i] * yearfrac(fixed_leg_schedule[i - 1], fixed_leg_schedule[i], 2)

    price=BPV*(-S0*st.norm.cdf(-d1)+strike*st.norm.cdf(-d2))
    delta=(st.norm.cdf(d1)-1)*BPV
    return price,delta


def irs_proxy_duration(
    ref_date: dt.date,
    swap_rate: float,
    fixed_leg_payment_dates: List[dt.date],
    discount_factors: pd.Series,
) -> float:
    """
    Given the specifics of an interest rate swap (IRS), return its rate sensitivity calculated as
    the duration of a fixed coupon bond.

    Parameters:
        ref_date (dt.date): Reference date.
        swap_rate (float): Swap rate.
        fixed_leg_payment_dates (List[dt.date]): Fixed leg payment dates.
        discount_factors (pd.Series): Discount factors.

    Returns:
        (float): Swap duration.
    """
    pricebond=0
    num=0
    for i in range(1,len(fixed_leg_payment_dates)):
        pricebond+=swap_rate*yearfrac(fixed_leg_payment_dates[i-1],fixed_leg_payment_dates[i],2)*discount_factors[i]
        num+=swap_rate*yearfrac(fixed_leg_payment_dates[i-1],fixed_leg_payment_dates[i],2)*discount_factors[i]*yearfrac(ref_date,fixed_leg_payment_dates[i],2)
    pricebond+=discount_factors[-1]
    num+=discount_factors[-1]*yearfrac(ref_date,fixed_leg_payment_dates[-1],2)
    duration = num/pricebond
    # !!! COMPLETE AS APPROPRIATE !!!
    return duration


def swap_par_rate(
    fixed_leg_schedule: List[dt.datetime],
    discount_factors: pd.Series,
    fwd_start_date: dt.datetime | None = None,
) -> float:
    """
    Given a fixed leg payment schedule and the discount factors, return the swap par rate. If a
    forward start date is provided, a forward swap rate is returned.

    Parameters:
        fixed_leg_schedule (List[dt.datetime]): Fixed leg payment dates.
        discount_factors (pd.Series): Discount factors.
        fwd_start_date (dt.datetime | None): Forward start date, default to None.

    Returns:
        float: Swap par rate.
    """
    BPV=discount_factors[1]*yearfrac(fwd_start_date,fixed_leg_schedule[0],2)
    ### !!! MODIFY AS APPROPRIATE !!!
    for i in range(1,len(fixed_leg_schedule)):
        BPV+=discount_factors[i+1]*yearfrac(fixed_leg_schedule[i-1],fixed_leg_schedule[i],2)
    s=(discount_factors[0]-discount_factors[-1])/BPV


    #

    return s


def swap_mtm(
    swap_rate: float,
    fixed_leg_schedule: List[dt.datetime],
    discount_factors: pd.Series,
    fwd_start_date: dt.datetime,
    pterm: float,
    swap_type: SwapType = SwapType.PAYER,
) -> float:
    """
    Given a swap rate, a fixed leg payment schedule and the discount factors, return the swap
    mark-to-market.

    Parameters:
        swap_rate (float): Swap rate.
        fixed_leg_schedule (List[dt.datetime]): Fixed leg payment dates.
        discount_factors (pd.Series): Discount factors.
        swap_type (SwapType): Swap type, either 'payer' or 'receiver', default to 'payer'.

    Returns:
        float: Swap mark-to-market.
    """

    # Single curve framework, returns price and basis point value
    BPV = discount_factors[1] * yearfrac(fwd_start_date, fixed_leg_schedule[0], 2)
    ### !!! MODIFY AS APPROPRIATE !!!
    for i in range(1, len(fixed_leg_schedule)):
        BPV += discount_factors[i + 1] * yearfrac(fixed_leg_schedule[i - 1], fixed_leg_schedule[i], 2)

    float_leg = discount_factors[0] - pterm
    fixed_leg = swap_rate * BPV

    return float_leg - fixed_leg

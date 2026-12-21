"""
Mathematical Engineering - Financial Engineering, FY 2024-2025
Risk Management - Exercise 2: Corporate Bond Portfolio
"""

from typing import Union
import numpy as np
import pandas as pd
import datetime as dt
from ex1_utilities import (
    yearfrac,
    business_date_offset,
    getDiscount,
)

def duplicate_elements(vec):
    return [x for x in vec for _ in range(2)]  # Ogni elemento viene ripetuto due volte


def bond_cash_flows(
    ref_date: Union[dt.date, pd.Timestamp],
    expiry: Union[dt.date, pd.Timestamp],
    coupon_rate: float,
    coupon_freq: int,
    notional: float = 1.0,
) -> pd.Series:
    """
    Calculate the cash flows of a bond.

    Parameters:
    ref_date (Union[dt.date, pd.Timestamp]): Reference date.
    expiry (Union[dt.date, pd.Timestamp]): Bond's expiry date.
    coupon_rate (float): Coupon rate.
    coupon_freq (int): Coupon frequency in payments per years.
    notional (float): Notional amount.

    Returns:
        pd.Series: Bond cash flows.
    """

    # Payment dates
    cash_flows_dates = []
    payment_dt = ref_date
    counter = 1
    while payment_dt < expiry:

        payment_dt = business_date_offset(
            ref_date, month_offset=(12 * counter) // coupon_freq
        )
        cash_flows_dates.append(payment_dt)
        counter += 1

    cash_flows_dates = sorted(cash_flows_dates)

    # Coupon payments
    cash_flows = pd.Series(
        data=[notional * coupon_rate / coupon_freq] * len(cash_flows_dates),
        index=cash_flows_dates,
    )

    # Notional payment
    return cash_flows


def defaultable_bond_dirty_price_from_intensity(
    ref_date: Union[dt.date, pd.Timestamp],
    expiry: Union[dt.date, pd.Timestamp],
    coupon_rate: float,
    coupon_freq: int,
    recovery_rate: float,
    intensity: Union[float, pd.Series],
    discount_factors: pd.Series,
    notional: float = 1.0,

) -> float:
    """
    Calculate the dirty price of a defaultable bond neglecting the recovery of the coupon payments.

    Parameters:
    ref_date (Union[dt.date, pd.Timestamp]): Reference date.
    expiry (Union[dt.date, pd.Timestamp]): Bond's expiry date.
    coupon_rate (float): Coupon rate.
    coupon_freq (int): Coupon frequency in payments a years.
    recovery_rate (float): Recovery rate.
    intensity (Union[float, pd.Series]): Intensity, can be the average intensity (float) or a
        piecewise constant function of time (pd.Series).
    discount_factors (pd.Series): Discount factors.
    notional (float): Notional amount.

    Returns:
        float: Dirty price of the bond.

    """



    cashflows = bond_cash_flows(ref_date, expiry, coupon_rate, coupon_freq, notional)
    cashflows_dates = cashflows.index

    # Calcolo dei frazionamenti temporali
    frac = [yearfrac(ref_date, cashflows_dates[0], 2)]  # Primo periodo

    # Usa una list comprehension per calcolare correttamente yearfrac su intervalli multipli
    frac.extend([yearfrac(start, end, 2) for start, end in zip(cashflows_dates[:-1], cashflows_dates[1:])])


    # Convertiamo frac in array NumPy per operazioni matematiche
    frac = np.array(frac)
    frac2 = [yearfrac(ref_date, end, 1) for end in cashflows_dates]
    frac2 = np.array(frac2)
    if type(intensity) == pd.Series:
        prob = np.exp(-np.array([intensity.iloc[i // 2] * frac2[i] for i in range(len(frac2))]))
    else:

        prob = np.exp(-frac2 * intensity)


    cashflows_values=coupon_rate*notional

    btilde = discount_factors * prob
    # Calcolo del prezzo
    num1 = sum(cashflows_values * btilde*frac)+notional*btilde[-1]
    num2 = discount_factors[0] * (1 - prob[0])*recovery_rate*notional
    num2+=sum(discount_factors[1:] * (prob[:-1]-prob[1:])*recovery_rate*notional)

    price = num1 + num2
    return price


def defaultable_bond_dirty_price_from_z_spread(
    ref_date: Union[dt.date, pd.Timestamp],
    expiry: Union[dt.date, pd.Timestamp],
    coupon_rate: float,
    coupon_freq: int,
    z_spread: float,
    discount_factors: pd.Series,
    notional: float = 1.0,
) -> float:
    """
    Calculate the dirty price of a defaultable bond from the Z-spread.

    Parameters:
    ref_date (Union[dt.date, pd.Timestamp]): Reference date.
    expiry (Union[dt.date, pd.Timestamp]): Bond's expiry date.
    coupon_rate (float): Coupon rate.
    coupon_freq (int): Coupon frequency in payments a years.
    z_spread (float): Z-spread.
    discount_factors (pd.Series): Discount factors.
    notional (float): Notional amount.

    Returns:
        float: Dirty price of the bond.

    """
    cashflows = bond_cash_flows(ref_date, expiry, coupon_rate, coupon_freq, notional)
    cashflows_dates = cashflows.index


    # Calcolo dei frazionamenti temporali
    frac = [yearfrac(ref_date, cashflows_dates[0], 2)]  # Primo periodo

    # Usa una list comprehension per calcolare correttamente yearfrac su intervalli multipli
    frac.extend([yearfrac(start, end, 2) for start, end in zip(cashflows_dates[:-1], cashflows_dates[1:])])
    # Convertiamo frac in array NumPy per operazioni matematiche
    frac = np.array(frac)
    frac2 = [yearfrac(ref_date, end, 1) for end in cashflows_dates]
    frac2 = np.array(frac2)

    prob = np.exp(- frac2 * z_spread)

    cashflows_values = coupon_rate * notional

    # Calcolo del prezzo
    num1 = sum(cashflows_values * discount_factors * prob*frac) + notional * prob[-1] * discount_factors[-1]
    price = num1


    return price








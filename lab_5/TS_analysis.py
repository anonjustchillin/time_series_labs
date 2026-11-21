import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from bs4 import BeautifulSoup
import requests
import scipy.stats as stats
from lmfit import minimize, Parameters, report_fit
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import kpss, acf, pacf
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

LINES = '-----------------'

def show_plot(col, col_name):
    plt.figure(figsize=(15, 6))
    plt.plot(col)
    plt.title(col_name)
    plt.xlabel('Date')
    plt.ylabel(col_name)
    plt.xticks(rotation=30, ha='right')
    plt.grid(True)
    plt.show()
    return

def show_hist(col, col_name):
    plt.hist(col, density=True, edgecolor='black')
    plt.grid(True)
    plt.title(f'Histogram of {col_name}')
    plt.show()
    return


def decompose_ts(col):
    decomp = seasonal_decompose(col, model='additive')
    trend = decomp.trend
    seasonal = decomp.seasonal
    residual = decomp.resid

    fig, ax = plt.subplots(2, 2)
    fig.set_figheight(8)
    fig.set_figwidth(14)
    ax[0, 0].plot(col); ax[0, 0].set_title("Original data")
    ax[0, 1].plot(trend); ax[0, 1].set_title("Trend")
    ax[1, 0].plot(seasonal); ax[1, 0].set_title("Seasonality")
    ax[1, 1].plot(residual); ax[1, 1].set_title("Residuals")
    plt.show()
    print(LINES)

    return


def check_stationarity(col):
    def KPSS():
        result = kpss(col)
        output = pd.Series(result[0:3],
                           index=['KPSS_Statistic', 'p_value', 'Lags_Used'])
        for key, value in result[3].items():
            output['Critical_Value_(%s)' % key] = value
        print(output)

        if output['p_value'] >= 0.05:
            print("Stationary")
            print(LINES)
            return True
        else:
            print("Non-stationary")
            print(LINES)
            return False

    rolmean = col.rolling(window=12).mean()
    rolstd = col.rolling(window=12).std()

    plt.figure(figsize=(12, 8))
    plt.plot(col, color='blue', label='Original')
    plt.plot(rolmean, color='red', linestyle='--', label='Rolling Mean')
    plt.plot(rolstd, color='black', linestyle='--', label='Rolling Std')
    plt.legend(loc='best')
    plt.title('Rolling Mean & Standard Deviation')
    plt.grid(alpha=0.5)
    plt.show()

    is_stat = KPSS()
    return is_stat


def arima_forecast(data):
    df = data.df
    col_name = data.value_col
    col_orig = df[col_name].copy()
    is_stat = data.stationary

    def arima_params(col):
        plot_acf(col)
        plot_pacf(col)
        plt.show()
        return

    col = col_orig.copy()
    arima_params(col)
    d=1
    while not is_stat:
        col = col.diff().fillna(0)
        is_stat = check_stationarity(col)
        d+=1
        show_plot(col, col_name + f' differentiation (order={d})')
        show_hist(col.to_list(), col_name)
        arima_params(col)

    acf_res = acf(col)
    pacf_res = pacf(col)

    q=0
    curr_val=acf_res[1]
    for acf_val in acf_res[2:]:
        q+=1
        if curr_val < acf_val:
            break

    p=0
    curr_val = pacf_res[1]
    for pacf_val in pacf_res[2:]:
        p += 1
        if curr_val < pacf_val:
            break

    n = int(len(col_orig) * 0.8)
    col = col_orig.asfreq('MS')
    train, test = col[:n], col[n:]

    model = ARIMA(train, order=(p,d,q))
    model_fit = model.fit()
    print(model_fit.summary())

    forecast = model_fit.forecast(len(test))

    plt.figure(figsize=(15, 6))
    plt.plot(df[col_name], label='Original data')
    plt.plot(forecast, color='red', label='Forecasted data')
    plt.title(f'ARIMA forecast {col_name} (p={p}, d={d}, q={q})')
    plt.ylabel(col_name)
    plt.grid(True)
    plt.legend()
    plt.show()

    print(LINES)

    print('ARIMA model evaluation')
    mae = mean_absolute_error(test, forecast)
    mape = mean_absolute_percentage_error(test, forecast)
    rmse = np.sqrt(mean_squared_error(test, forecast))

    print(f'MAE: {mae}')
    print(f'MAPE: {mape}')
    print(f'RMSE: {rmse}')

    print(LINES)

    return
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import kpss, acf, pacf
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, \
    root_mean_squared_error, r2_score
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


def sarima_analysis(data, ep_interval: list):
    df = data.df
    col_name = data.value_col
    col_orig = df[col_name].copy()
    is_stat = data.stationary

    def arima_params(col):
        plot_acf(col)
        plot_pacf(col)
        plt.show()
        return

    def kpis(x, y, title='', verbose=False):
        if verbose: print(title)
        mae = round(mean_absolute_error(x, y), 4)
        mape = round(mean_absolute_percentage_error(x, y), 4)
        rmse = round(root_mean_squared_error(x, y), 4)
        r2 = round(r2_score(x, y), 4)

        if verbose:
            print(f'MAE: {mae}')
            print(f'MAPE: {mape}')
            print(f'RMSE: {rmse}')
            print(f'R^2 score: {r2}')
            print(LINES)

        return mae, mape, rmse, r2

    def sarima_model(train, test,
                    p, d, q, S,
                    P=0, D=0, Q=0,
                    verbose=False):
        if P==0: P = p
        if D==0: D = d
        if Q==0: Q = q

        model = sm.tsa.statespace.SARIMAX(
            train,
            order=(p, d, q),
            seasonal_order=(P, D, Q, S),
            enforce_stationarity=False,
            enforce_invertibility=False
        )

        model_fit = model.fit(disp=False)
        forecast = model_fit.forecast(len(test))
        if verbose:
            print(model_fit.summary())
            model_fit.plot_diagnostics()

        mae, mape, rmse, r2 = kpis(test, forecast, verbose=verbose)

        return model


    def sarima_forecast(model, interval,
                        p, d, q,
                        S, P=0, D=0, Q=0,
                        verbose=False):
        if P==0: P = p
        if D==0: D = d
        if Q==0: Q = q

        model = sm.tsa.statespace.SARIMAX(
            train,
            order=(p, d, q),
            seasonal_order=(P, D, Q, S),
            enforce_stationarity=False,
            enforce_invertibility=False
        ).fit(disp=False)

        forecast = model.forecast(interval)

        plt.figure(figsize=(15, 6))
        plt.plot(df[col_name], label='Original data')
        plt.plot(forecast, color='red', label=f'Forecasted data (points={interval})')
        plt.title(f'SARIMA forecast {col_name}\n(p={p}, d={d}, q={q}, P={P}, D={D}, Q={Q}, S={S})')
        plt.ylabel(col_name)
        plt.grid(True)
        plt.legend()
        plt.show()

        return forecast

    # splitting dataset
    col = col_orig.copy()
    col_split = col_orig.asfreq('MS')
    n = int(len(col_split) * 0.85)
    train, test = col_split[:n], col_split[n:]

    # getting p,d,q
    arima_params(col)
    d=1
    while not is_stat:
        col = col.diff().fillna(0)
        d += 1
        print(f'd = {d}')
        is_stat = check_stationarity(col)
        show_plot(col, col_name + f' differentiation (order={d})')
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

    S=12
    model = sarima_model(train, test,
                         p, d, q, S, verbose=True)
    # forecasting
    for i in ep_interval:
        interval = int(i*len(col_orig))
        sarima_forecast(model, interval, p, d, q, S)

    return
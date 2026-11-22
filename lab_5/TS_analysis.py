import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.arima.model import ARIMA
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


def compare_algos(data, ep_interval: list):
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

    def arima_model(train, test, p, d, q, verbose=False):
        model = ARIMA(train, order=(p, d, q))
        model_fit = model.fit()
        if verbose: print(model_fit.summary())

        forecast = model_fit.forecast(len(test))
        mae, mape, rmse, r2 = kpis(test, forecast, verbose=verbose)

        return mae, mape, rmse, r2


    def arima_forecast(model, interval, p, d, q):
        forecast = model.forecast(interval)

        plt.figure(figsize=(15, 6))
        plt.plot(df[col_name], label='Original data')
        plt.plot(forecast, color='red', label=f'Forecasted data (points={interval})')
        plt.title(f'ARIMA forecast {col_name} (p={p}, d={d}, q={q})')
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

    # BASIC params
    arima_model(train, test, p, d, q, verbose=True)
    # forecasting
    model = ARIMA(train, order=(p,d,q)).fit()
    arima_forecast(model, len(test), p, d, q)
    for i in ep_interval:
        interval = int(i*len(col_orig))
        arima_forecast(model, interval, p, d, q)


    # OPTIMIZED p,q params
    def arima_optimize(p_q):
        best_p, best_q = 0, 0
        best_rmse = float('inf')
        scores = {f'{p},{q}': {'mae': 0.0, 'mape': 0.0, 'rmse': 0.0, 'r2': 0.0} for p,q in p_q}

        for p,q in p_q:
            mae, mape, rmse, r2 = arima_model(train, test, p, d, q)
            pair = f'{p},{q}'
            #print(f'curr pair: {pair}')
            #print(f'rmse: {rmse}\n')
            scores[pair]['mae'] = mae
            scores[pair]['mape'] = mape
            scores[pair]['rmse'] = rmse
            scores[pair]['r2'] = r2
            if best_rmse > rmse:
                best_rmse = rmse
                best_p = p
                best_q = q

        print('ARIMA parameters optimization results')
        print(f'Optimal p: {best_p}')
        print(f'Optimal q: {best_q}')
        print(scores[f'{best_p},{best_q}'])

        model = ARIMA(train, order=(best_p, d, best_q)).fit()
        arima_forecast(model, len(test), best_p, d, best_q)
        print(LINES)
        return

    pq_range = range(1, 12)
    pq_pairs = [(pq_range[i], pq_range[j]) for i in range(len(pq_range)) for j in range(len(pq_range))]
    arima_optimize(pq_pairs)

    ## SMA/EMA
    def sma_ema_optimize(mode: str, col, w_range):
        best_w = w_range[0]
        best_rmse = float('inf')
        worst_w = w_range[0]
        worst_rmse = 0
        scores = {x: {'mae': 0.0, 'mape': 0.0, 'rmse': 0.0, 'r2': 0.0} for x in w_range}

        for w in w_range:
            if mode=='sma':
                col_pred = col.rolling(window=w).mean().shift(1).dropna()
            else:
                col_pred = col.ewm(span=w, adjust=False).mean().shift(1).dropna()
            mae, mape, rmse, r2 = kpis(col.iloc[w:] if mode=='sma' else col.iloc[1:], col_pred)
            scores[w]['mae'] = mae
            scores[w]['mape'] = mape
            scores[w]['rmse'] = rmse
            scores[w]['r2'] = r2
            if best_rmse > rmse:
                best_rmse = rmse
                best_w = w
            if worst_rmse < rmse:
                worst_rmse = rmse
                worst_w = w

        print(f'{mode.upper()} optimization results')
        print(f'Optimal window size: {best_w}')
        print(scores[best_w])

        if mode == 'sma':
            col_w = col.rolling(window=best_w).mean()
        else:
            col_w = col.ewm(span=best_w, adjust=False).mean()
        plt.figure(figsize=(12, 8))
        plt.plot(col, label='Original data')
        plt.plot(col_w, label=f'{best_w}-Month {mode.upper()}', linestyle='--', color='orange' if mode == 'sma' else 'green')
        plt.title(f'{mode.upper()} and Original data')
        plt.grid(alpha=0.5)
        plt.legend()
        plt.show()

        print(f'Window size with the highest RMSE: {worst_w}')
        print(scores[worst_w])

        if mode == 'sma':
            col_w = col.rolling(window=worst_w).mean()
        else:
            col_w = col.ewm(span=worst_w, adjust=False).mean()
        plt.figure(figsize=(12, 8))
        plt.plot(col, label='Original data')
        plt.plot(col_w, label=f'{worst_w}-Month {mode.upper()}', linestyle='--', color='orange' if mode == 'sma' else 'green')
        plt.title(f'{mode.upper()} and Original data')
        plt.grid(alpha=0.5)
        plt.legend()
        plt.show()

        print(LINES)

    w = range(3, 24)
    sma_ema_optimize('sma', col_orig, w)
    sma_ema_optimize('ema', col_orig, w)

    return
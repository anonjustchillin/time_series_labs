import pandas as pd
import numpy as np
import seaborn as sns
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

def show_plots(df):
    plt.figure(figsize=(15, 6))
    for col_name in df.columns:
        col = df[col_name]
        plt.plot(col, label=col_name)
    plt.title('Sales in each region')
    plt.xlabel('Date')
    plt.ylabel('Sales, USD')
    plt.xticks(rotation=30, ha='right')
    plt.grid(alpha=0.5)
    plt.legend()
    plt.show()

    # kde
    plt.figure(figsize=(15, 6))
    sns.kdeplot(data=df, multiple="stack")
    plt.grid(alpha=0.5)
    plt.title(f'KDE plot of Sales dataset')
    plt.show()

    # cumulative distribution
    plt.figure(figsize=(15, 6))
    sns.kdeplot(data=df, cumulative=True, common_norm=False, common_grid=True)
    plt.grid(alpha=0.5)
    plt.title(f'Cumulative distribution of Sales dataset')
    plt.show()
    return


def show_m_y_heatmap(df, col_name):
    df = df.reset_index()
    df = df.rename(columns={'index': 'Date'})
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month

    heatmap_data = pd.pivot_table(df, values=col_name,
                                   index=['Year'],
                                   columns='Month')

    sns.heatmap(heatmap_data, cmap="YlGnBu")
    plt.title('Seasonal heatmap (Year/Month)')
    plt.xlabel('Year')
    plt.ylabel('Month')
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


#TODO exp smoothie
def exponential_smoothing():
    return
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from bs4 import BeautifulSoup
import requests
from hurst import compute_Hc
from scipy.spatial.distance import euclidean, cosine
from sklearn.cluster import KMeans, AgglomerativeClustering
import scipy.stats as stats
from lmfit import minimize, Parameters, report_fit
from statsmodels.tsa.seasonal import seasonal_decompose
import os.path
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error
import warnings

warnings.filterwarnings('ignore')

TITLE = "Price indices - Consumer price indices in Ukraine"
URL_NAME = "https://unstats.un.org/unsd/mbs/app/DataView.aspx?sid=5001&cid=804&yearfrom=2000&yearto=2026&p=M"
FILENAME = 'data.csv'
SEP = '|'
LINES = '-----------------'
MONTH_DICT = {
    'JAN': 1,
    'FEB': 2,
    'MAR': 3,
    'APR': 4,
    'MAY': 5,
    'JUN': 6,
    'JUL': 7,
    'AUG': 8,
    'SEP': 9,
    'OCT': 10,
    'NOV': 11,
    'DEC': 12
}

class my_data:
    def __init__(self, title=None, df=None):
        self.title = title
        self.df = df
        self.stationary = False

    def add_df(self, df):
        self.df = df
        return

    def add_col(self, col, col_name):
        self.df.insert(len(self.df.columns), col_name, col)
        return

    def add_title(self, title):
        self.title = title
        return

    def view_df(self):
        print(self.title)
        print(self.df)
        print(LINES)
        return

    def show_col(self, col):
        print(self.df[col])
        print(LINES)
        return

    def show_stats(self):
        print('STATS')
        print(self.df.describe())
        print(LINES)
        return

    def show_col_stats(self, col_name):
        print(f'Stats for {col_name}')
        col = self.df[col_name]

        mean_col = round(np.mean(col), 4)
        med_col = round(np.median(col), 4)
        var_col = round(np.var(col), 4)
        std_col = round(np.std(col), 4)

        print(f'Length = {len(col)}')
        print(f'Mean = {mean_col}')
        print(f'Median = {med_col}')
        print(f'Variance = {var_col}')
        print(f'Standard deviation = {std_col}')

        print(LINES)
        return



def get_data(url=URL_NAME):
    page = requests.get(url)
    soup = BeautifulSoup(page.content, 'html.parser')

    # get data
    data_soup = soup.find('table', {"id": "PackageTable"})
    rows = data_soup.find_all('tr')

    def get_row(row, tag):
        row_complete = ''

        cols = row.find_all(tag)
        for col in cols:
            col = col.text
            if col == ' ' or '/' in col or col is None:
                continue
            row_complete += col
            row_complete = row_complete.strip()
            row_complete += '|'
        row_complete += '\n'
        #print(row_complete)
        #print(LINES)
        return row_complete

    with open(FILENAME, 'w', encoding="utf-8") as csvfile:
        for row in rows:
            csvfile.write(get_row(row, 'td'))
    return


def get_dataframe():
    df = pd.read_csv(FILENAME, encoding='utf-8', sep=SEP)
    df.drop(index=df.index[0], axis=0, inplace=True)
    df.dropna(axis=1, inplace=True)
    print(df.head())
    print(df.tail())

    print(LINES)

    df.columns = ['M_Y', 'Value']
    df.drop(index=df.index[0], axis=0, inplace=True)
    print(df.head())
    print(df.tail())

    print(LINES)

    df['Year'] = df['M_Y'].apply(lambda x: x[:4])
    df['Month'] = df['M_Y'].apply(lambda x: x[4:])
    df['Month'] = df['Month'].apply(lambda x: MONTH_DICT[x])
    df.drop('M_Y', axis=1, inplace=True)
    print(df.head())
    print(df.tail())

    print(LINES)

    df['Date'] = pd.to_datetime(df['Year'].astype(str) + '-' + df['Month'].astype(str))
    df.set_index(pd.DatetimeIndex(df['Date']), inplace=True)
    df.drop(['Date', 'Year', 'Month'], axis=1, inplace=True)
    df['Value'] = df['Value'].astype(float)
    print(df.head())
    print(df.tail())

    print(LINES)

    print('Check for missing dates')
    missed_dates = pd.date_range(start=df.index[0], end=df.index[-1]).difference(df.index)
    print(missed_dates.values)

    print(LINES)

    df.to_csv('cleaned_'+FILENAME, encoding='utf-8', index=True)

    return df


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
    def seasonal_decompose_ts(model):
        decomp = seasonal_decompose(col, model=model)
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

        plt.suptitle(f'Decomposition (model={model})')
        plt.show()

    def sma_ema(sma_w=6, ema_w=6):
        sma = col.rolling(window=sma_w).mean()
        ema = col.ewm(span=ema_w, adjust=False).mean()

        fig = plt.figure(figsize=(12, 8))
        plt.plot(col, label='Original data')
        plt.plot(sma, label=f'{sma_w}-Month SMA', linestyle='--', color='orange')
        plt.title('SMA and Original data')
        plt.grid(alpha=0.5)
        plt.legend()
        plt.show()

        fig = plt.figure(figsize=(12, 8))
        plt.plot(col, label='Original data')
        plt.plot(ema, label=f'{ema_w}-Month EMA', linestyle='--', color='green')
        plt.title('EMA and Original data')
        plt.grid(alpha=0.5)
        plt.legend()
        plt.show()

    def hurst_exponent():
        H, c, data = compute_Hc(col)

        f, ax = plt.subplots()
        ax.plot(data[0], c * data[0] ** H, color="blue")
        ax.scatter(data[0], data[1], color="red")
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('Time interval')
        ax.set_ylabel('R/S ratio')
        ax.grid(True)
        plt.show()

        print(f"H = {H:.4f}, c = {c:.4f}")
        if H == 0.5:
            print('H == 0.5: Random walk')
        elif H < 0.5:
            print('H < 0.5: Negative trend')
        else:
            print('H > 0.5: Positive trend')
        return

    seasonal_decompose_ts('additive')
    seasonal_decompose_ts('multiplicative')
    sma_ema()
    hurst_exponent()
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

    def ADF_test():
        result = adfuller(col, result_object=False)
        output = pd.Series(result[0:4],
                             index=['ADF_Statistic', 'p_value', 'Lags_Used', 'Observations'])
        for key, value in result[4].items():
            output['Critical_Value_(%s)'%key] = value
        print(output)

        if ((output['p_value'] <= 0.05) & (output['Critical_Value_(5%)'] > output['ADF_Statistic'])):
            if (output['ADF_Statistic'] < output['Critical_Value_(1%)'] and
                output['ADF_Statistic'] < output['Critical_Value_(5%)'] and
                output['ADF_Statistic'] < output['Critical_Value_(10%)']):
                is_stat = False
            else:
                is_stat = True
        else:
            is_stat = False

        print("Stationary" if is_stat else "Non-stationary")
        print(LINES)
        return is_stat

    rolmean = col.rolling(window=12).mean()
    rolstd = col.rolling(window=12).std()
    fig = plt.figure(figsize=(12, 8))
    orig = plt.plot(col, color='blue', label='Original')
    mean = plt.plot(rolmean, color='red', linestyle='--', label='Rolling Mean')
    std = plt.plot(rolstd, color='black', linestyle='--', label='Rolling Std')
    plt.legend(loc='best')
    plt.title('Rolling Mean & Standard Deviation')
    plt.grid(alpha=0.5)
    plt.show()

    is_stat = ADF_test()
    is_stat = KPSS()
    return is_stat


def clustering():
    return


def correlation():
    return


if __name__ == '__main__':
    data = my_data()
    col_name = 'Value'

    if not os.path.exists(FILENAME):
        get_data()
    df = get_dataframe()

    data.add_title(TITLE)
    data.add_df(df)

    data.view_df()
    data.show_stats()
    data.show_col(col_name)
    data.show_col_stats(col_name)
    show_plot(data.df[col_name], col_name)
    show_hist(data.df[col_name], col_name)

    decompose_ts(data.df[col_name])
    data.stationary = check_stationarity(data.df[col_name])

    pass

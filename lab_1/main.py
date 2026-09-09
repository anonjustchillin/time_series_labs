import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from bs4 import BeautifulSoup
import requests
import scipy.stats as stats
from lmfit import minimize, Parameters, Parameter, report_fit
from statsmodels.tsa.seasonal import seasonal_decompose
import os.path
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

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

    df.to_csv('cleaned_'+FILENAME, encoding='utf-8', index=False)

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
    decomp = seasonal_decompose(col, model='multiplicative')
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

    return


def kendall_tau(df, col_name):
    X = df.index.values.reshape(-1, 1)
    y = df[col_name].values.reshape(-1, 1)

    tau, p_value = stats.kendalltau(X, y)

    print(f'Kendall Tau statistics for {col_name}')
    print(f'tau = {tau}')
    print(f'p_value = {p_value}')
    print(LINES)

    return


def lsm(df, col_name):
    def fcn2min(params, x, data):
        """ model decaying sine wave, subtract data"""
        slope = params['slope'].value
        offset = params['offset'].value

        model = slope * x + offset
        return model - data

    X = np.arange(0, len(df))
    y = df[col_name].values

    # create a set of Parameters
    params = Parameters()
    params.add('slope', value=1.)
    params.add('offset', value=0.)

    # do fit, here with leastsq model
    result = minimize(fcn2min, params, args=(X, y))

    # calculate final result
    final = y + result.residual

    # write error report
    report_fit(result.params)

    # plot results
    plt.plot(df[col_name], 'b', label='Original data')
    plt.plot(df.index.values, final, 'r', label='Fitted line')
    plt.legend()
    plt.grid(alpha=0.5)
    plt.xticks(rotation=45)
    plt.title('LSM for fitting')
    plt.show()

    return

#TODO fix this function, the dates are ruining everything
def arima_forecast(col, col_name):
    def arima_params(col):
        plot_acf(col)
        plot_pacf(col)
        plt.show()
        return

    def check_stationarity(col):
        result = adfuller(col.values)

        print('ADF Statistic: %f' % result[0])
        print('p-value: %f' % result[1])
        print('Critical Values:')
        for key, value in result[4].items():
            print('\t%s: %.3f' % (key, value))

        if (result[1] <= 0.05) & (result[4]['5%'] > result[0]):
            print("Stationary\n")
            return True
        else:
            print("Non-stationary\n")
            return False

    is_stat = check_stationarity(col)
    arima_params(col)
    if not is_stat:
        col = col.diff().fillna(0)
        is_stat = check_stationarity(col)
        show_plot(col, col_name+' differentiation')
        show_hist(col.to_list(), col_name)
        arima_params(col)

    #p, d, q = int(input("p = ")), int(input("d = ")), int(input("q = "))
    p, d, q = 1, 1, 1
    n = int(len(col) * 0.8)

    col.index = pd.to_datetime(col.index)
    col = col.asfreq('ME')

    train, test = col[:n], col[n:]

    model = ARIMA(train, order=(p,d,q))
    model_fit = model.fit()

    pred = model_fit.predict(start='2026-01-01', end='2027-01-01')

    plt.figure(figsize=(15, 6))
    plt.plot(col, label='Original data')
    plt.plot(pred, color='red', label='Forecasted data')
    plt.title(f'ARIMA forecast {col_name}')
    plt.ylabel(col_name)
    plt.grid(True)
    plt.legend()
    plt.show()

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

    #decompose_ts(data.df[col_name])
    #kendall_tau(data.df, col_name)
    #lsm(data.df, col_name)
    arima_forecast(data.df[col_name], col_name)

    pass

import random
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from bs4 import BeautifulSoup
import requests
import scipy.stats as stats
from lmfit import minimize, Parameters, report_fit
from sklearn.preprocessing import PolynomialFeatures
from statsmodels.tsa.seasonal import seasonal_decompose
import os.path
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

random.seed(15)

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
ep_interval = 0.5

class my_data:
    def __init__(self, title=None, df=None):
        self.title = title
        self.df = df
        self.best_pol_order = 0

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

        quartiles = self.df[col_name].quantile([0.25, 0.75])
        iqr = round(quartiles[0.75]-quartiles[0.25], 4)

        print(f'Length = {len(col)}')
        print(f'Mean = {mean_col}')
        print(f'Median = {med_col}')
        print(f'Variance = {var_col}')
        print(f'Standard deviation = {std_col}')
        print(f'IQR = {iqr}')

        print(LINES)
        return

    def lsm_optimization(self, col_name):
                # [mae, rmse, r2]
        orders = {1: {'mae': 0.0, 'rmse': 0.0, 'r2': 0.0},
                  2: {'mae': 0.0, 'rmse': 0.0, 'r2': 0.0},
                  3: {'mae': 0.0, 'rmse': 0.0, 'r2': 0.0}}

        curr_mae = None
        curr_order = 0
        for order in orders.keys():
            mae, rmse, r2 = lsm(self.df, col_name, order)
            orders[order]['mae'] = mae
            orders[order]['rmse'] = rmse
            orders[order]['r2'] = r2
            if curr_mae is None or curr_mae > mae:
                curr_mae = mae
                curr_order = order

        self.best_pol_order = curr_order
        print('LSM optimization results')
        print(f'Polynomial order: {self.best_pol_order}')
        print(orders[self.best_pol_order])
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
    df = df.sort_values(by=['Date'], ascending=True)
    df.set_index(pd.DatetimeIndex(df['Date']), inplace=True)
    df.drop(['Date', 'Year', 'Month'], axis=1, inplace=True)
    df['Value'] = df['Value'].astype(float)
    print(df.head())
    print(df.tail())

    print(LINES)

    print('Check for missing dates')
    missed_dates = pd.date_range(start=df.index[0], end=df.index[-1]).difference(df.index)
    if missed_dates.values.size <= 0:
        print(missed_dates.values)
        for missed_date in missed_dates.values:
            df.at[missed_date, 'Value'] = df.NA
            df.bfill(inplace=True)
    else:
        print('No missing dates')

    print(LINES)

    df.to_csv('cleaned_'+FILENAME, encoding='utf-8', index=True)

    return df


def add_anomalies(df):
    start = 0
    last = len(df)-1
    for i in range(10):
        idx = random.randrange(start, last)
        df.iat[idx, 0] = random.random()*1000
        #print(df.iat[idx, 0])

    return df


def show_plot(col, col_name):
    plt.figure(figsize=(15, 6))
    plt.plot(col)
    plt.title(col_name)
    plt.xlabel('Date')
    plt.ylabel('Price index')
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


def lsm(df, col_name, order=2, interval = ep_interval):
    orig_len = len(df)

    def plot_reg(x, y_real, y_pred, title, predictions=False):
        plt.figure(figsize=(15, 6))
        if predictions:
            plt.vlines(x=[orig_len], ymin=0, ymax=y_pred[-1], color='red', linestyle='--')
            plt.plot(x[0:orig_len], y_real, color='blue')
            plt.plot(x[orig_len:], y_pred, color='red')
        else:
            plt.scatter(x, y_real, color='blue')
            plt.plot(x, y_pred, color='red')
        plt.title(title)
        plt.xlabel('X')
        plt.ylabel('y')
        plt.grid(True)

        plt.show()


    def view_score(y_real, y_pred, title):
        print(title)
        mae = round(mean_absolute_error(y_real, y_pred), 4)
        rmse = round(root_mean_squared_error(y_real, y_pred), 4)
        r2 = round(r2_score(y_real, y_pred), 4)
        print(f'MAE: {mae}')
        print(f'RMSE: {rmse}')
        print(f'R2: {r2}')
        print()
        return mae, rmse, r2

    X = np.arange(0, len(df))
    y = df[col_name].values

    ########################### split data (70/30)
    split_idx = int(len(df) - (len(df)*30/100))

    train_X = np.array(X[0:split_idx]).reshape(-1, 1)
    train_Y = np.array(y[0:split_idx]).reshape(-1, 1)
    test_x = np.array(X[split_idx:]).reshape(-1, 1)
    test_y = np.array(y[split_idx:]).reshape(-1, 1)

    ####################### poly LSM
    poly = PolynomialFeatures(degree=order, interaction_only=False, include_bias=True)
    train_X_lsm = poly.fit_transform(train_X)
    test_x_lsm = poly.transform(test_x)
    w = np.linalg.lstsq(train_X_lsm, train_Y, rcond=None)

    Y_pred_lsm = np.dot(train_X_lsm, w[0])
    y_pred_lsm = np.dot(test_x_lsm, w[0])

    mae, rmse, r2 = view_score(test_y, y_pred_lsm, f'LSM Polynomial (order={order}) Regression')

    plot_reg(X, y, np.concatenate((Y_pred_lsm, y_pred_lsm)), f'LSM Polynomial (order={order}) Regression')
    plot_reg(test_x, test_y, y_pred_lsm, f'LSM Polynomial (order={order}) Regression')

    ############ FORECAST :D
    half_idx = int(len(df)*interval)
    new_x_data = np.arange(len(df), len(df)+half_idx+1, 1)
    prep_new_x_data = np.array(new_x_data).reshape(-1, 1)

    whole_x_data = np.concatenate((X, new_x_data))

    new_x_lsm = poly.transform(prep_new_x_data)
    new_y_pred_lsm = np.dot(new_x_lsm, w[0])
    list_new_y_pred_lsm = list(new_y_pred_lsm.ravel())

    plot_reg(whole_x_data, y, list_new_y_pred_lsm, f'LSM Polynomial (order={order}) Forecasting', True)

    return mae, rmse, r2


def check_anomalies(df, col_name, w, k, p):
    # w - sliding window size
    # k - sensitivity coefficient
    # p - base tolerance percentage

    l = len(df)
    X = df.index.tolist()
    y_orig = df[col_name].values
    y = df[col_name].tolist()

    anomalies = [False for i in range(l)]

    for i in range(2*w, l-1):
        curr_win = y[i-w : i-1]
        prev_win = y[i-2*w : i-w-1]

        curr_v = (curr_win[-1] - curr_win[0]) / w
        prev_v = (prev_win[-1] - prev_win[0]) / w
        a = curr_v - prev_v

        y_pred = y[i-1] + curr_v + (0.5*a)
        sum_diff = 0
        for j in range(i-w, i-1):
            sum_diff += abs(y[j]-y[j-1])

        # local turbulence index
        LTI = sum_diff / w
        if LTI == 0: LTI = 0.001

        threshold = y[i-1]*p + (k*LTI*(1+abs(a)))
        residual = abs(y[i]-y_pred)
        if residual > threshold:
            anomalies[i] = True
            y[i] = y_pred

    print(f'Anomalies found: {sum(anomalies)}')
    print(f'Date -- value -- predicted value')
    for i in range(l):
        if not anomalies[i]:
            continue
        date = X[i]
        value = round(y_orig[i], 2)
        value_pred = round(y[i], 2)
        print(f'{date} -- {value} -- {value_pred}')
    print()
    print(LINES)

    X_anomalies = [x for x, a in zip(X, anomalies) if a]
    y_anomalies = [y for y, a in zip(y_orig, anomalies) if a]

    plt.figure(figsize=(15, 6))
    plt.plot(df[col_name])
    plt.scatter(X_anomalies, y_anomalies, c='r')
    plt.title(f'Anomaly detection (w={w}, k={k}, p={p})')
    plt.xlabel('Date')
    plt.ylabel('Price index')
    plt.xticks(rotation=30, ha='right')
    plt.grid(True)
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

    data.lsm_optimization(col_name)

    data_anomaly = my_data()
    data_anomaly.add_df(add_anomalies(data.df.copy()))
    data_anomaly.add_title(TITLE+' (with anomalies)')
    show_plot(data_anomaly.df[col_name], col_name)

    params = {1: [3, 3, 0],
              2: [3, 3, 0.1],
              3: [3, 3, 0.5],
              4: [3, 1, 0.1],
              5: [3, 3, 0.1],
              6: [3, 7, 0.1],
              7: [3, 3, 0.1],
              8: [6, 3, 0.1],
              9: [12, 3, 0.1]}
    for i in params.keys():
        w, k, p = params[i]
        check_anomalies(data_anomaly.df, col_name, w, k, p)

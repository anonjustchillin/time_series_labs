import random
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from bs4 import BeautifulSoup
import requests
import os.path
from AlphaBetaGamma import AlphaBetaGammaFilter, Sample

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


def smoothing(df, col_name, alpha, beta, vel, gamma=0.0, acc=0.0, adapt=True):
    X = np.arange(0, len(df))
    Y = df[col_name].to_list()

    def plot_smooth(x, y_real, y_pred, title):
        plt.figure(figsize=(15, 6))
        plt.plot(x, y_real, color='blue', alpha=0.5, label='actual data')
        plt.plot(x, y_pred, color='red', label='smoothed data')
        plt.title(title)
        plt.xlabel('X')
        plt.ylabel('y')
        plt.legend()
        plt.grid(True)

        plt.show()

    samples = []
    for i in range(len(df)):
        x = X[i]
        y = Y[i]
        samples.append(Sample(y, x, 0))

    w=3
    filter = AlphaBetaGammaFilter(samples[0],
                                  w,
                                  alpha=alpha,
                                  beta=beta,
                                  gamma=gamma,
                                  velocity=vel,
                                  acceleration=acc,
                                  adapt=adapt) # results change with beta
    for sample in samples[1:]:
        filter.add_sample(sample)

    y_pred = filter.predictions
    y_pred.insert(0, Y[0])

    print('Alpha-Beta-Gamma Filter')
    print('Starting params:')
    print(f'alpha={alpha}, beta={beta}, gamma={gamma}')
    print(f'velocity={vel}, acceleration={acc}')
    print('Final params:')
    print(f'alpha={round(filter.alpha, 4)}, beta={round(filter.beta, 4)}, gamma={round(filter.gamma, 4)}')
    print(f'velocity={round(filter.last_velocity, 4)}, acceleration={round(filter.last_acceleration, 4)}')
    print()
    comp_df = pd.DataFrame({"y_real": Y, "y_pred": y_pred}, index=X)
    print(comp_df.head())
    print(comp_df.tail())
    plot_smooth(X, Y, y_pred, f'Smoothing by Alpha-Beta-Gamma Filter\n(alpha={round(filter.alpha, 4)}, beta={round(filter.beta, 4)}, gamma={round(filter.gamma, 4)}, velocity={round(filter.last_velocity, 4)}, acceleration={round(filter.last_acceleration, 4)})')

    print(LINES)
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
    #show_hist(data.df[col_name], col_name)

    print('No param adaptation')
    smoothing(data.df, col_name, 0.1, 0.1, 1.0, adapt=False)
    print('With param adaptation')
    smoothing(data.df, col_name, 0.1, 0.1, 1.0)
    print('No param adaptation')
    smoothing(data.df, col_name, 0.1, 0.1, 1.0, 0.1, 1.0, adapt=False)
    print('With param adaptation')
    smoothing(data.df, col_name, 0.1, 0.1, 1.0, 0.1)
    print('No param adaptation')
    smoothing(data.df, col_name, 0.9, 0.9, 1.0, 0.9, 1.0, adapt=False)
    print('With param adaptation')
    smoothing(data.df, col_name, 0.9, 0.9, 1.0, 0.9, 1.0)




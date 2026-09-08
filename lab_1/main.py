from unittest.mock import inplace

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from bs4 import BeautifulSoup
import requests
import os.path

URL_NAME = "https://statisticsoftheworld.com/country/ukraine/TX.VAL.TECH.CD"
FILENAME = 'data.csv'
SEP = '|'
LINES = '-----------------'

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

        plt.figure(figsize=(15, 6))
        plt.plot(self.df[col])
        plt.plot(self.df[col], 'bo')
        plt.title(col)
        plt.xlabel('Year')
        plt.ylabel(col)
        plt.xticks(rotation=30, ha='right')
        plt.grid(True)
        plt.show()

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

    # get title
    title = soup.find('h1').text
    # get data
    data_soup = soup.find('table', class_='w-full')
    rows = data_soup.find_all('tr')

    def get_row(row, tag):
        row_complete = ''

        cols = row.find_all(tag)
        for col in cols:
            col = col.text
            row_complete += col
            row_complete += SEP
        row_complete += '\n'
        return row_complete

    with open(FILENAME, 'w', encoding="utf-8") as csvfile:
        for row in rows:
            csvfile.write(get_row(row, 'th'))
        for row in rows:
            csvfile.write(get_row(row, 'td'))
    return title


def get_dataframe():
    df = pd.read_csv(FILENAME, encoding='utf-8', sep=SEP, index_col=0)
    df.drop(df.columns[len(df.columns)-1], axis=1, inplace=True)

    def remove_first_last(word):
        word = str(word)
        if not any(char.isdigit() for char in word):
            return np.nan
        else:
            word = word.replace(word[0], '', 1)

            last_char = word[-1]
            word = word.replace(word[-1], '', -1)
            word = float(word)
            if last_char == 'M':
                word *= 1_000_000
            elif last_char == 'B':
                word *= 1_000_000_000

        return word

    for col in df.columns:
        df[col] = df[col].apply(remove_first_last)
        df[col] = df[col].astype(float)

    df.to_csv('cleaned_'+FILENAME, encoding='utf-8', index=False)

    return df


def show_hist(col, col_name):
    plt.hist(col, density=True, edgecolor='black')
    plt.grid(True)
    plt.title(f'Histogram of {col_name}')
    plt.show()
    return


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


def arima_forecast(col, col_name):
    is_stat = check_stationarity(col)
    arima_params(col)
    if not is_stat:
        col2 = col.diff().fillna(0)
        is_stat = check_stationarity(col2)
        plot_stuff(col2, col_name)
        show_hist(col2.to_list(), col_name)
        arima_params(col2)

    p, d, q = int(input("p = ")), int(input("d = ")), int(input("q = "))
    step = 10
    n = len(col)

    model = ARIMA(col, order=(p, d, q))
    model_fit = model.fit()
    pred = model_fit.predict(start=n-1, end=n+step)

    plt.figure(figsize=(15, 6))
    plt.plot(col.to_list(), label='Actual data')
    plt.plot(pred, color='red', label='Forecasted data')
    plt.title(f'ARIMA forecast {col_name}')
    plt.ylabel(col_name)
    plt.grid(True)
    plt.legend()
    plt.show()

    return



if __name__ == '__main__':
    data = my_data()

    title = get_data()
    df = get_dataframe()

    data.add_title(title)
    data.add_df(df)

    data.view_df()
    data.show_stats()
    data.show_col('Value')
    data.show_col_stats('Value')

    pass

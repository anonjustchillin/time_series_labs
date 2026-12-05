import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import PolynomialFeatures, MinMaxScaler
from statsmodels.tsa.stattools import kpss
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from keras.models import Sequential
from keras.layers import LSTM
from keras.layers import Dense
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
    plt.ylabel('USD')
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
    sns.kdeplot(data=df,cumulative=True, common_norm=False, common_grid=True)
    plt.grid(alpha=0.5)
    plt.title(f'Cumulative distribution of Sales dataset')
    plt.show()
    return


def show_m_y_heatmap(df):
    df.index = range(1,13)
    df = df.T
    sns.heatmap(df, cmap="YlGnBu")
    plt.title('Heatmap by region')
    plt.xlabel('Month')
    plt.show()
    return


def lsm_optimization(df, col_name):
    def lsm(df, col_name, order=2):
        X = np.arange(0, len(df))
        y = df[col_name].values

        ########################### split data (70/30)
        split_idx = int(len(df) - (len(df) * 30 / 100))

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

        mae = round(mean_absolute_error(test_y, y_pred_lsm), 4)
        rmse = round(root_mean_squared_error(test_y, y_pred_lsm), 4)
        r2 = round(r2_score(test_y, y_pred_lsm), 4)

        return mae, rmse, r2

                # [mae, rmse, r2]
    orders = {1: {'mae': 0.0, 'rmse': 0.0, 'r2': 0.0},
            2: {'mae': 0.0, 'rmse': 0.0, 'r2': 0.0},
            3: {'mae': 0.0, 'rmse': 0.0, 'r2': 0.0}}

    curr_mae = None
    curr_order = 0
    for order in orders.keys():
        mae, rmse, r2 = lsm(df, col_name, order)
        orders[order]['mae'] = mae
        orders[order]['rmse'] = rmse
        orders[order]['r2'] = r2
        if curr_mae is None or curr_mae > mae:
            curr_mae = mae
            curr_order = order

    print('LSM optimization results')
    print(f'Polynomial order: {curr_order}')
    print(orders[curr_order])
    title = f'Polynomial LSM for {col_name} (order={curr_order})'
    print(LINES)
    return curr_order


def check_stationarity(col, col_name):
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

    rolmean = col.rolling(window=3).mean()
    rolstd = col.rolling(window=3).std()
    plt.figure(figsize=(12, 8))
    plt.plot(col, color='blue', label='Original')
    plt.plot(rolmean, color='red', linestyle='--', label='Rolling Mean')
    plt.plot(rolstd, color='black', linestyle='--', label='Rolling Std')
    plt.legend(loc='upper left')
    plt.title(f'Rolling Mean & Standard Deviation ({col_name})')
    plt.grid(alpha=0.5)
    plt.show()

    is_stat = KPSS()
    return is_stat


#TODO forecast
def ts_forecast(df, col_name):
    def prep_sample(x, n_steps, n_features):
        x = np.array(x)
        x = np.reshape(x, (1, n_steps, n_features))
        return x

    def split_sequence(sequence, n_steps):
        X, y = list(), list()
        for i in range(len(sequence)):
            end_ix = i + n_steps
            if end_ix > len(sequence) - 1:
                break
            seq_x, seq_y = sequence[i:end_ix], sequence[end_ix]
            X.append(seq_x)
            y.append(seq_y)
        return np.array(X), np.array(y)

    n_features = 1
    n_steps = 3
    # X,y = np.array(df[col_name]), np.array(df.index)
    X,y = split_sequence(df[col_name].to_list(), n_steps)
    X = X.reshape((X.shape[0], X.shape[1], n_features)) # from [samples, timesteps] into [samples, timesteps, features]

    model = Sequential()
    model.add(LSTM(50, activation='relu', input_shape=(n_steps, n_features)))
    model.add(Dense(1))
    model.compile(loss='mean_squared_error', optimizer='adam')
    model.fit(X, y, epochs=100, verbose=0)

    X_pred = [10000, 20000, 20000]
    y_pred = model.predict(prep_sample(X_pred, n_steps, n_features), verbose=0)
    print(y_pred)

    return
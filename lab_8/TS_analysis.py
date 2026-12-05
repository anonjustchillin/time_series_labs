import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import PolynomialFeatures, MinMaxScaler
from statsmodels.tsa.stattools import kpss
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from keras.models import Sequential
from keras.layers import Input, LSTM, Dense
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
    def plot_res(data, y_pred, split):
        valid = data.iloc[split:].copy()
        valid['Predictions'] = y_pred

        plt.figure(figsize=(12, 8))
        plt.axvline(x=data.index[split], color='red', linestyle='--')
        plt.plot(data, color='blue', label='Real data')
        plt.plot(valid[['Predictions']], color='orange', label='Predicted data')
        plt.title(f'Predictions vs Real data from {col_name}')
        plt.legend(loc='upper left')
        plt.xlabel('Date')
        plt.ylabel('Sales, USD')
        plt.grid(alpha=0.5)
        plt.show()

    def prep_data(values, n_steps=1):
        X, y = list(), list()
        for i in range(n_steps, len(values)):
            X.append(values[i-n_steps:i,0])
            y.append(values[i,0])
        return np.array(X), np.array(y)

    data = df[[col_name]]
    values = data.values

    split_point = int(len(values) * 0.8)
    n_steps = 3
    n_features = 1
    X_train, X_test = values[:split_point], values[split_point - n_steps:]

    scaler = MinMaxScaler(feature_range=(0,1))
    scaled_X_train = scaler.fit_transform(X_train)
    scaled_X_test = scaler.transform(X_test)

    x_train, y_train = prep_data(scaled_X_train, n_steps)
    x_train = x_train.reshape(x_train.shape[0], x_train.shape[1], 1)

    x_test, _ = prep_data(scaled_X_test, n_steps)
    x_test = x_test.reshape(x_test.shape[0], x_test.shape[1], 1)
    y_test = values[split_point:, :]

    model = Sequential([
        Input(shape=(n_steps, n_features)),
        LSTM(16, activation='relu'),
        Dense(1)
    ])
    model.compile(loss='mean_squared_error', optimizer='adam')
    model.fit(x_train, y_train, epochs=100, verbose=False)

    y_pred = model.predict(x_test, verbose=False)
    y_pred = scaler.inverse_transform(y_pred)
    rmse = round(root_mean_squared_error(y_test, y_pred), 4)
    print(f'RMSE = {rmse}')
    plot_res(data, y_pred, split_point)

    return
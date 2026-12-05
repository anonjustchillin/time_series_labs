import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.api import Holt
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, root_mean_squared_error, r2_score
from sklearn.preprocessing import PolynomialFeatures, MinMaxScaler
from statsmodels.tsa.stattools import kpss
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


def polynomials(ts):
    def plot_reg(x, y_real, y_pred, ax):
        ax.scatter(x, y_real, color='blue')
        ax.plot(x, y_pred, color='red')
        ax.grid(alpha=0.5)
        ax.set_title(f'Sales in {col_name}')
        ax.set_xlabel('Date')
        ax.set_ylabel('Sales, USD')
        return ax

    def lsm(df, col_name, order=2, do_plot=False, ax=None):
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

        if do_plot:
            ax = plot_reg(X, y, np.concatenate((Y_pred_lsm, y_pred_lsm)), ax)
            return ax

        mae = round(mean_absolute_error(test_y, y_pred_lsm), 4)
        rmse = round(root_mean_squared_error(test_y, y_pred_lsm), 4)
        r2 = round(r2_score(test_y, y_pred_lsm), 4)
        return mae, rmse, r2

    def lsm_optimization(df, col_name, ax):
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
        lsm(df, col_name, curr_order, do_plot=True, ax=ax)
        print(LINES)
        return curr_order, ax

    ncols = 2
    nrows = int(np.ceil(len(ts.df.columns) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 5 * nrows), squeeze=False)
    axes = axes.flatten()
    for ax, col_name in zip(axes, ts.df.columns):
        print(col_name)
        curr_order, ax = lsm_optimization(ts.df, col_name, ax)
        ts.add_best_pol_order(curr_order, col_name)
    for unused_ax in axes[len(ts.df.columns):]:
        unused_ax.set_visible(False)
    print('All polynomial orders')
    print(ts.best_pol_order)
    plt.suptitle(f'Polynomial LSM (order={ts.best_pol_order})\n', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()

    return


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

    is_stat = KPSS()
    return is_stat


def ts_forecast(ts):
    df = ts.df.copy()

    def kpis(x, y, verbose=False):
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

    def plot_subplot(x, y_pred, title, ax, split_date=None):
        if split_date is not None: ax.axvline(x=split_date, color='red', linestyle='--')
        ax.plot(x.index, x.values, color='blue',label='Real data')
        ax.plot(y_pred.index, y_pred.values, color='orange', label='Predicted data')
        ax.set_title(title)
        ax.set_xlabel('Date')
        ax.set_ylabel('Sales, USD')
        ax.grid(alpha=0.5)
        ax.legend(loc='upper left')
        return ax

    def holt_winters(col_name, ax):
        data = df[[col_name]].copy()
        data.index = pd.to_datetime(data.index)
        values = data.values
        split_point = int(len(values) * 0.8)
        X_train = values[:split_point]
        y_test = values[split_point:]
        test_index = df[[col_name]].index[split_point:]

        print("Holt’s Linear Trend Method")
        hw_model = Holt(X_train, initialization_method='estimated').fit()
        hw_pred = hw_model.forecast(steps=len(y_test))
        kpis(y_test, hw_pred, verbose=True)
        ax = plot_subplot(
            df[col_name],
            pd.Series(hw_pred, index=test_index),
            f'{col_name}',
            ax,
            data.index[split_point]
        )
        return ax

    def lstm(col_name, ax):
        def prep_data(values, n_steps=1):
            X, y = list(), list()
            for i in range(n_steps, len(values)):
                X.append(values[i - n_steps:i, 0])
                y.append(values[i, 0])
            return np.array(X), np.array(y)

        print('LSTM')
        data = df[[col_name]].copy()
        data.index = pd.to_datetime(data.index)
        values = data.values

        split_point = int(len(values) * 0.8)
        n_steps = 3
        n_features = 1
        X_train = values[:split_point]
        X_test = values[split_point - n_steps:]
        test_index = data.index[split_point:]

        scaler = MinMaxScaler(feature_range=(0, 1))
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
        y_pred = scaler.inverse_transform(y_pred).flatten()
        kpis(y_test, y_pred, verbose=True)

        ax = plot_subplot(
            df[col_name],
            pd.Series(y_pred.flatten(), index=test_index),
            f'{col_name}',
            ax,
            data.index[split_point]
        )
        return ax

    ncols = 2
    nrows = int(np.ceil(len(ts.df.columns) / ncols))
    num_cols = len(df.columns)

    fig_hw, axes_hw = plt.subplots(nrows, ncols, figsize=(15, 5 * nrows), squeeze=False)
    axes_hw = axes_hw.flatten()
    for col_name, ax in zip(df.columns, axes_hw):
        ax = holt_winters(col_name, ax)
    for unused_ax in axes_hw[num_cols:]:
        unused_ax.set_visible(False)
    fig_hw.suptitle('Predictions vs Real Data (Holt’s Linear Trend Method)\n', fontsize=14, fontweight='bold')
    fig_hw.tight_layout()
    plt.show()

    fig_lstm, axes_lstm = plt.subplots(nrows, ncols, figsize=(15, 5 * nrows), squeeze=False)
    axes_lstm = axes_lstm.flatten()
    for col_name, ax in zip(df.columns, axes_lstm):
        ax = lstm(col_name, ax)
    for unused_ax in axes_lstm[num_cols:]:
        unused_ax.set_visible(False)
    fig_lstm.suptitle('Predictions vs Real Data (LSTM)\n', fontsize=14, fontweight='bold')
    fig_lstm.tight_layout()
    plt.show()


    return
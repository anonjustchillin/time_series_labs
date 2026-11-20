import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from hurst import compute_Hc
from scipy.stats import ks_2samp, levene, ttest_ind, t
from tsfresh import extract_features
from tsfresh.utilities.dataframe_functions import impute
from sklearn.preprocessing import PolynomialFeatures
from sklearn.cluster import KMeans
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.metrics import silhouette_score, mean_absolute_error, root_mean_squared_error, r2_score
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

def lsm_optimization(df, col_name):
    def lsm(df, col_name, order=2, interval=0.5):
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
    print(LINES)
    return curr_order


def decompose_ts(col, period=1, sma_w=6, ema_w=6, is_norm='n'):
    def seasonal_decompose_ts(model):
        decomp = seasonal_decompose(col, model=model, period=period)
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

    def sma_ema():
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
        plt.title('R/S analysis')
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
    if is_norm == 'n':
        seasonal_decompose_ts('multiplicative')
    sma_ema()
    if len(col) >= 100:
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
    plt.figure(figsize=(12, 8))
    plt.plot(col, color='blue', label='Original')
    plt.plot(rolmean, color='red', linestyle='--', label='Rolling Mean')
    plt.plot(rolstd, color='black', linestyle='--', label='Rolling Std')
    plt.legend(loc='best')
    plt.title('Rolling Mean & Standard Deviation')
    plt.grid(alpha=0.5)
    plt.show()

    is_stat = ADF_test()
    is_stat = KPSS()
    return is_stat


def clustering(df, col_name):
    df = df.reset_index()
    df = df.rename(columns={'index': 'Date'})
    df['Year'] = df['Date'].dt.year
    df['Year'] = df['Year'].astype('category')
    year_count = len(pd.unique(df['Year']))
    df['Year'] = df['Year'].cat.rename_categories(range(0, year_count))
    df = df.reset_index()

    extracted_features = extract_features(df, column_id='index', column_sort='Year', column_value=col_name)
    impute(extracted_features)
    #print(extracted_features.head())

    print('Testing k from 2 to 9 using Silhouette score')
    cluster_range = range(2, 9)
    best_score = 0
    best_k = cluster_range[0]
    for n_cluster in cluster_range:
        kmeans = KMeans(n_clusters=n_cluster, random_state=42)
        cluster_labels = kmeans.fit_predict(extracted_features)

        sil_score = silhouette_score(extracted_features, cluster_labels)
        print(f'k={n_cluster}: sil_score = {sil_score:.4f}')
        if sil_score > best_score:
            best_score = sil_score
            best_k = n_cluster
    print(f'Best score: sil_score={best_score:.4f} at k={best_k}')
    print()

    kmeans = KMeans(n_clusters=best_k, random_state=42)
    kmeans.fit(extracted_features)

    n_clusters = kmeans.n_clusters
    df['Cluster'] = kmeans.labels_
    print(f'Number of clusters: {n_clusters}')
    print('Number of values in each cluster:')
    print(df['Cluster'].value_counts())
    print(df[['Date', col_name, 'Cluster']].head())
    print(df[['Date', col_name, 'Cluster']].tail())

    plt.figure(figsize=(12, 6))
    sns.scatterplot(x='Date', y=col_name, hue='Cluster', data=df)
    plt.title(f'K-means clustering ({n_clusters} clusters)')
    plt.grid(alpha=0.5)
    plt.show()

    sns.set_style("whitegrid")
    sns.relplot(x='Date', y=col_name, data=df, col='Cluster', col_wrap=2, kind='scatter')
    plt.show()

    print(LINES)

    return


def correlation(df, col_name, is_stat, w=12):
    col = df[col_name].copy()

    plot_acf(col)
    plot_pacf(col)
    plt.show()
    if not is_stat:
        col = col.diff().dropna()
        plot_acf(col, title='ACF (differentiated)')
        plot_pacf(col, title='PACF (differentiated)')
        plt.show()

    rolling_corr = col.rolling(window=w).apply(lambda x: x.autocorr(), raw=False)
    plt.figure(figsize=(12, 6))
    plt.plot(rolling_corr, color='blue')
    plt.axhline(y=0, color='red', linestyle='--', alpha=0.7)
    plt.title(f'Rolling Autocorrelation (window_size={w}, lag=1)')
    plt.grid(alpha=0.5)
    plt.show()

    print(LINES)

    return


def generate_synthetic_data(data, period=1):
    print('Generating a synthetic dataset...')
    # getting real data properties
    df = data.df.copy()
    length = len(df)
    col = df[data.value_col]
    col_orig = col.copy()
    order = data.best_pol_order

    coeffs = np.polyfit(np.arange(length), col.values, deg=order)
    trend = np.polyval(coeffs, np.arange(length))

    detrended = pd.Series(col.values - trend, index=col.index)
    monthly_seasonal = detrended.groupby(detrended.index.month).mean()
    seasonal = detrended.index.month.map(monthly_seasonal).values
    residual = detrended.values - seasonal

    phi_1 = pd.Series(residual).autocorr(lag=1)
    sigma_r = np.std(residual)

    # generating a synthetic time series
    sigma_eps = sigma_r * np.sqrt(1 - phi_1 ** 2)
    eps = np.random.normal(0, sigma_eps, size=length)
    residuals_2 = np.zeros(length)
    residuals_2[0] = np.random.normal(0, sigma_r)
    for i in range(1, length):
        residuals_2[i] = phi_1 * residuals_2[i-1] + eps[i]
    comp_2 = trend + seasonal + residuals_2
    col_2 = pd.Series(comp_2, index=col.index)
    col_2_orig = col_2.copy()

    print(col_2.head())
    print(col_2.tail())

    # verifying the new time series
    if not data.stationary:
        col_diff = col.diff().dropna()
        col_2_diff = col_2.diff().dropna()

        metrics = pd.DataFrame({
            'Original_ts': [col.mean(), col.std(), col.median(),
                            col_diff.mean(), col_diff.std(), col_diff.autocorr(1)],
            'Synthetic_ts': [col_2.mean(), col_2.std(), col_2.median(),
                             col_2_diff.mean(), col_2_diff.std(),col_2_diff.autocorr()]
        }, index=['Mean', 'Std', 'Median', 'Mean_diff', 'Std_diff', 'Autocorr'])

        col = col_diff
        col_2 = col_2_diff
    else:
        metrics = pd.DataFrame({
            'Original_ts': [col.mean(), col.std(), col.median()],
            'Synthetic_ts': [col_2.mean(), col_2.std(), col_2.median()]
        }, index=['Mean', 'Std', 'Median'])

    print(metrics.round(4))
    print(LINES)

    ks_stat, ks_p = ks_2samp(col, col_2)
    print(f"KS Statistic: {ks_stat:.4f}")
    print(f"P-value: {ks_p:.4f}")
    if ks_p < 0.05:
        print("The two samples come from different distributions.")
    else:
        print("No significant distributional difference detected.")

    plt.figure(figsize=(8, 5))
    plt.hist(col, bins=25, density=True, alpha=0.6, label="Original")
    plt.hist(col_2, bins=25, density=True, alpha=0.6, label="Synthetic")
    plt.title("Two-Sample Kolmogorov-Smirnov Test")
    plt.xlabel("Value")
    plt.ylabel("Density")
    plt.legend()
    plt.show()
    print(LINES)

    l_stat, l_p = levene(col, col_2, center='median')
    print(f"Levene's Statistic: {l_stat:.4f}")
    print(f"P-value: {l_p:.4f}")
    if l_p < 0.05:
        print("The variance among groups is not equal.")
    else:
        print("The variance among groups is equal.")
    print(LINES)

    t_stat, t_p = ttest_ind(col, col_2, equal_var=False)
    print(f"TTest Statistic: {t_stat:.4f}")
    print(f"P-value: {t_p:.4f}")
    if t_p < 0.05:
        print("2 independent samples do not have identical average (expected) values.")
    else:
        print("2 independent samples have identical average (expected) values.")
    print(LINES)

    # plots
    plt.figure(figsize=(12, 5))
    plt.plot(col_orig, label='Original', linestyle='--', alpha=0.85)
    plt.plot(col_2_orig, label='Synthetic', linewidth=2)
    plt.title('Original vs Synthetic time series')
    plt.legend()
    plt.grid(alpha=0.5)
    plt.show()

    if not data.stationary:
        plt.figure(figsize=(12, 5))
        plt.hist(col_diff, bins=15, alpha=0.5, density=True, label='Original')
        plt.hist(col_2_diff, bins=15, alpha=0.5, density=True, label='Synthetic')
        plt.title('Differentiated Original vs Synthetic time series')
        plt.legend()
        plt.grid(alpha=0.5)
        plt.show()

        plot_acf(col_diff, title='ACF (Differentiated Original time series)')
        plot_acf(col_2_diff, title='ACF (Differentiated Synthetic time series)')
        plt.show()

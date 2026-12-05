from TS_analysis import *
from TS import TS
from dataset_cleaning import get_data_xlsx
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

TITLE = "Sales Dataset"

if __name__ == '__main__':
    print(f'OPENING {TITLE.upper()}...')
    print()
    df = get_data_xlsx()
    print()

    ts = TS(df, TITLE)
    print(LINES)
    print('STATISTICS AND PLOTS')
    ts.view_df()
    ts.show_stats()
    ts.show_col_stats()
    show_plot(ts.df)
    for col_name in ts.df.columns:
        title = 'Sales in '+col_name
        show_hist(ts.df[col_name], title)
    show_m_y_heatmap(ts.df)

    print(LINES)
    print('FINDING THE BEST POLYNOMIAL ORDER WITH LSM')
    for col_name in ts.df.columns:
        print(col_name)
        curr_order = lsm_optimization(ts.df, col_name)
        ts.add_best_pol_order(curr_order, col_name)
    print('All polynomial orders')
    print(ts.best_pol_order)

    print(LINES)
    print("CHECKING STATIONARITY")
    for col_name in ts.df.columns:
        print(col_name)
        is_stat = check_stationarity(ts.df[col_name], col_name)
        ts.add_stationarity(is_stat, col_name)
    print('All stationarity results')
    print(ts.stationary)

    print(LINES)
    print("FORECASTING")
    #ts_forecast(ts.df)


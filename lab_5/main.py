from TS import TS
from TS_analysis import *
from dataset_1_cleaning import get_dataframe

TITLE = "Price indices - Consumer price indices in Ukraine"

if __name__ == '__main__':
    ts = TS()
    col_name = 'Value'

    print('PREPARING DATA')
    df = get_dataframe()

    ts.add_title(TITLE)
    ts.add_df(df)
    ts.add_col_name(col_name)

    print('STATISTICS AND PLOTS')
    ts.view_df()
    ts.show_stats()
    ts.show_col(ts.value_col)
    ts.show_col_stats(ts.value_col)
    show_plot(ts.df[ts.value_col], ts.value_col)
    show_hist(ts.df[ts.value_col], ts.value_col)

    print('TIME SERIES DECOMPOSITION')
    decompose_ts(ts.df[ts.value_col])

    print("CHECKING STATIONARITY")
    ts.stationary = check_stationarity(ts.df[ts.value_col])

    print("ARIMA, SMA/EMA")
    ep_intervals=[0.5, 1.0, 1.5, 2]
    compare_algos(ts, ep_intervals)


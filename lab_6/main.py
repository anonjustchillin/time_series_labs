from TS import TS
from TS_analysis import *
from dataset_cleaning import get_dataframe

TITLE = "Price indices - Consumer price indices in Ukraine"

if __name__ == '__main__':
    print('PREPARING DATA')
    df = get_dataframe()

    ts = TS(df, TITLE)
    col_name = 'Value'

    print(LINES)
    print('STATISTICS AND PLOTS')
    ts.view_df()
    ts.show_stats()
    ts.show_col_stats()
    show_plots(ts.df)
    show_m_y_heatmap(ts.df, col_name)

    print(LINES)
    print('TIME SERIES DECOMPOSITION')
    decompose_ts(ts.df[col_name])

    print(LINES)
    print("CHECKING STATIONARITY")
    ts.stationary = check_stationarity(ts.df[col_name])

    print(LINES)
    print("EXPONENTIAL SMOOTHING")
    exponential_smoothing()




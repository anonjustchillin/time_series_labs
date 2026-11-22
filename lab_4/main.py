from TS_analysis import *
from TS import TS
from dataset_1_cleaning import get_dataframe
from dataset_2_cleaning import get_data_xlsx
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

TITLE_1 = "Price indices - Consumer price indices in Ukraine"
TITLE_2 = "Sales Dataset"

if __name__ == '__main__':
    ts = TS()
    col_name = 'Value'

    print('PICKING A DATASET...')

    while True:
        mode = int(input("Enter mode (1 - Price Index Data in Ukraine, 2 - Data_Set_6): "))
        if mode == 1 or mode == 2:
            break
        print('Try again...')

    if mode == 2:
        while True:
            is_norm = input("Normalize data? (y/n): ")
            if is_norm == 'y' or is_norm == 'n':
                break
            print('Try again...')
    else:
        is_norm = 'n'

    print()
    df = get_dataframe() if mode == 1 else get_data_xlsx(is_norm=is_norm)
    print()

    ts.add_title(TITLE_1 if mode==1 else TITLE_2)
    ts.add_df(df)
    ts.add_col_name(col_name)

    print('STATISTICS AND PLOTS')
    ts.view_df()
    ts.show_stats()
    ts.show_col(ts.value_col)
    ts.show_col_stats(ts.value_col)
    show_plot(ts.df[ts.value_col], ts.value_col)
    show_hist(ts.df[ts.value_col], ts.value_col)
    if mode == 1:
        show_m_y_heatmap(ts.df, col_name)


    print('FINDING THE BEST POLYNOMIAL ORDER WITH LSM')
    curr_order = lsm_optimization(ts.df, ts.value_col)
    ts.add_best_pol_order(curr_order)

    print('TIME SERIES DECOMPOSITION')
    if mode == 1:
        period, sma_w, ema_w = None, 6, 6
    else:
        period, sma_w, ema_w = 4, 3, 3
    decompose_ts(ts.df[ts.value_col], period, sma_w, ema_w, is_norm)

    print("CHECKING STATIONARITY")
    ts.stationary = check_stationarity(ts.df[ts.value_col])

    print("CLUSTER ANALYSIS")
    clustering(ts.df, ts.value_col)

    print("ANALYZING AUTOCORRELATION")
    correlation(ts.df, ts.value_col, ts.stationary)

    print("GENERATING AND VERIFYING A SYNTHETIC DATASET")
    generate_synthetic_data(ts)

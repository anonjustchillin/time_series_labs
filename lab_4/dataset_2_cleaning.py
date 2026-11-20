import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

EXCEL_FILENAME = 'Data_Set_6.xlsx'

MONTH_DICT = {
    'JANUARY': 1,
    'FEBRUARY': 2,
    'MARCH': 3,
    'APRIL': 4,
    'MAY': 5,
    'JUNE': 6,
    'JULY': 7,
    'AUGUST': 8,
    'SEPTEMBER': 9,
    'OCTOBER': 10,
    'NOVEMBER': 11,
    'DECEMBER': 12
}



def get_data_xlsx(is_norm='n'):
    df = pd.read_excel(EXCEL_FILENAME)
    print(f'Dataset {EXCEL_FILENAME}')
    print(df.head())
    print(df.tail())
    print()
    print(df.info())
    print()
    print(df.describe())
    print()

    print('Checking for wrong category name formats')
    print(df.columns)
    months_cols = df.iloc[:, 2:-1].columns
    print(pd.unique(df.SALES_BY_REGION))
    print(df.SALES_BY_REGION.value_counts())
    df.SALES_BY_REGION = df.SALES_BY_REGION.str.strip()
    print(pd.unique(df.SALES_BY_REGION))
    print()

    print('Checking for non-numeric values')
    months_cols = df.iloc[:, 2:].columns
    for month in months_cols:
        print(month)
        subset_check = df[~df[month].apply(np.isreal)][month]
        if len(subset_check) > 0:
            print(subset_check)
    df = df.replace({'n.a.': np.nan, 'not avilable': np.nan})
    print()

    print('Changing column types')
    df.SALES_BY_REGION = df.SALES_BY_REGION.astype('category')
    for month in months_cols:
        df[month] = pd.to_numeric(df[month], errors='coerce')
    print(df.dtypes)
    print()

    print('Checking for negative values')
    for month in months_cols:
        print(month)
        subset_check = df[df[month].apply(lambda x: x<0)][month]
        if len(subset_check) > 0:
            print(subset_check)
    df = df.replace(-1, np.nan)
    print()

    print('Checking for NAN values')
    print(df.isna().sum())
    print(f'Overall NANs: {df.isna().sum().sum()}')
    #df.dropna(axis=0, inplace=True)
    df.bfill(inplace=True)
    print(f'Overall NANs (after bfill): {df.isna().sum().sum()}')
    print()

    print('Checking for duplicates')
    print(f'Overall duplicates in SALES_ID: {len(df[df.duplicated(subset=['SALES_ID'])])}')
    print(f'Overall duplicates in dataset: {len(df[df.duplicated()])}')
    print()

    df = df.sort_values(by=['SALES_ID'], ascending=True)

    print(df.head())
    print(df.tail())
    print()
    print(df.info())
    print()
    print(df.describe())
    print()

    print('Creating a new dataset')
    grouped_by_region = df.groupby(['SALES_BY_REGION'])[months_cols].sum()
    print(grouped_by_region.head())
    grouped = grouped_by_region.stack().reset_index().drop(['SALES_BY_REGION'], axis=1).rename(columns={'level_1': 'Month_name', 0: 'Value'})
    if is_norm == 'y':
        grouped['Value_norm'] = MinMaxScaler().fit_transform(np.array(grouped['Value']).reshape(-1, 1))
    grouped['Year_Month'] = pd.to_datetime('2000-'+grouped['Month_name'].apply(lambda x: MONTH_DICT[x]).astype(str))
    grouped = grouped.sort_values(by=['Year_Month'], ascending=True)
    def distribute_days(x):
        start = x['Year_Month'].iloc[0]
        end = start + pd.offsets.MonthEnd(0)
        x['Date'] = pd.date_range(start=start, end=end, periods=len(x)).strftime("%Y-%m-%d")
        return x
    grouped = grouped.groupby('Month_name', group_keys=False).apply(distribute_days)
    print(grouped.head(10))
    print(grouped.tail(10))

    new_df = pd.DataFrame({'Date': grouped['Date'], 'Value': grouped['Value_norm' if is_norm == 'y' else 'Value']})
    new_df.set_index(pd.DatetimeIndex(new_df['Date']), inplace=True)
    new_df.drop(['Date'], axis=1, inplace=True)
    print(new_df.head())
    print(new_df.tail())

    new_df.to_csv('cleaned_Data_Set_6.csv', encoding='utf-8', index=True)

    return new_df

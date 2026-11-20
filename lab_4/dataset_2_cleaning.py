import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

EXCEL_FILENAME = 'Data_Set_6.xlsx'


def get_data_xlsx():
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
    sum_by_month = []
    for month in months_cols:
        sum_by_month.append(df[month].sum())
    sum_by_month = MinMaxScaler().fit_transform(np.array(sum_by_month).reshape(-1, 1))
    date_col = pd.date_range(start='31-1-2000', periods=12, freq='ME').to_series()
    new_df = pd.DataFrame({'Dates': date_col, 'Value': sum_by_month.reshape(-1)})
    print(new_df.head())
    print(new_df.tail())

    #TODO somehow make more than 12 points (preferably 100)

    new_df.to_csv('cleaned_Data_Set_6.csv', encoding='utf-8', index=True)

    return new_df

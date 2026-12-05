import pandas as pd
import numpy as np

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

def get_data_xlsx():
    df = pd.read_excel(EXCEL_FILENAME)
    print(df.head())

    print('Checking for wrong category name formats')
    print(df.columns)
    months_cols = df.iloc[:, 2:-1].columns
    print(pd.unique(df.SALES_BY_REGION))
    print(df.SALES_BY_REGION.value_counts())
    df.SALES_BY_REGION = df.SALES_BY_REGION.str.strip()
    regions = pd.unique(df.SALES_BY_REGION)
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

    #print(df.head())
    #print(df.tail())
    #print()
    #print(df.info())
    #print()
    #print(df.describe())
    #print()

    grouped = df.groupby(['SALES_BY_REGION'])[months_cols].sum()
    grouped = grouped.T
    grouped = grouped.rename_axis(None, axis=1)
    grouped['Month_name'] = grouped.index
    grouped['Year_Month'] = pd.to_datetime('2000-' + grouped['Month_name'].apply(lambda x: MONTH_DICT[x]).astype(str))
    grouped.set_index('Year_Month', inplace=True)
    grouped = grouped.rename_axis(None, axis=0)

    new_df = grouped.loc[:, regions].copy()
    #print(new_df)
    new_df.to_csv('cleaned_Data_Set_6.csv', encoding='utf-8', index=True)

    return new_df


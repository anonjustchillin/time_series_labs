import numpy as np

LINES = '-----------------'


class TS:
    def __init__(self, title=None, df=None, col_name=None):
        self.title = title
        self.df = df
        self.value_col = col_name
        self.stationary = False
        self.best_pol_order = None
        self.pol_order_scores = None

    def add_df(self, df):
        self.df = df
        return

    def add_col_name(self, col_name):
        if self.df is not None:
            cols = self.df.columns
            if col_name in cols:
                self.value_col = col_name
                return
        print('Unable to add a default value column name')

    def add_col(self, col, col_name):
        self.df.insert(len(self.df.columns), col_name, col)
        return

    def add_title(self, title):
        self.title = title
        return

    def view_df(self):
        print(self.title)
        print(self.df)
        print(LINES)
        return

    def show_col(self, col):
        print(self.df[col])
        print(LINES)
        return

    def show_stats(self):
        print('STATS')
        print(self.df.describe())
        print(LINES)
        return

    def show_col_stats(self, col_name):
        print(f'Stats for {col_name}')
        col = self.df[col_name]

        mean_col = round(np.mean(col), 4)
        med_col = round(np.median(col), 4)
        var_col = round(np.var(col), 4)
        std_col = round(np.std(col), 4)

        print(f'Length = {len(col)}')
        print(f'Mean = {mean_col}')
        print(f'Median = {med_col}')
        print(f'Variance = {var_col}')
        print(f'Standard deviation = {std_col}')

        print(LINES)
        return

    def add_best_pol_order(self, curr_order):
        self.best_pol_order = curr_order
        return

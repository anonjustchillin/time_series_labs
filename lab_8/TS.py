import numpy as np

LINES = '-----------------'


class TS:
    def __init__(self, df, title=None):
        self.title = title
        self.df = df
        self.stationary = {}
        self.best_pol_order = {}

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

    def show_col_stats(self):
        for col_name in self.df.columns:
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

            print()
        return

    def add_stationarity(self, is_stat: bool, col_name: str):
        self.stationary[col_name] = is_stat
        return

    def add_best_pol_order(self, curr_order: int, col_name: str):
        self.best_pol_order[col_name] = curr_order
        return


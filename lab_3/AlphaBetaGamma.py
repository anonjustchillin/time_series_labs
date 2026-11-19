# Модифікувати скалярний фільтр: розробити алгоритм адаптивної модифікації рекурентного фільтра
# для подолання ефекту розходження.
# Рішення у емпірично підібраних константах в параметрах фільтрів
# лише для конкретної структури вхідних даних не вважається ефективним.
import math
import numpy as np


class Sample:
    def __init__(self, x, t, v):
        self.location = x
        self.velocity = v
        self.time = t

    def __repr__(self):
        return f"Sample({self.location}, {self.velocity}, {self.time})"


class AlphaBetaGammaFilter:
    def __init__(self, init_sample, w, alpha=1.0, beta=0.1, gamma=0.0, velocity=1.0, acceleration=0.0):
        # flexible alpha, beta, gamma
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

        # theta threshold
        self.theta_min = 0.5
        self.theta_max = 0.85

        self.velocity_list = [velocity]
        self.acceleration_list = [acceleration]
        self.sample_list = [init_sample]
        self.locations = [init_sample.location]
        self.errors = []
        self.predictions = []

        # window size for sliding window
        self.w = w

    @property
    def last_sample(self):
        return self.sample_list[-1]

    @property
    def last_location(self):
        return self.locations[-1]

    @property
    def last_velocity(self):
        return self.velocity_list[-1]

    @property
    def last_acceleration(self):
        return self.acceleration_list[-1]

    def add_sample(self, s: Sample):
        delta_t = s.time - self.last_sample.time
        expected_location, expected_velocity = self.predict(delta_t)
        error = s.location - expected_location

        # params adaptation
        if len(self.errors) >= self.w:
            error_window = self.errors[-self.w:]
            deviation = np.std(error_window)
            norm_error = abs(error)/deviation if deviation != 0 else abs(error)/1e-6

            theta = max(self.theta_min, self.theta_max * math.exp(-norm_error+1)) if norm_error > 1 else self.theta_max
            self.alpha = 1 - theta ** 3
            self.beta = 1.5 * ((1 - theta) ** 2) * (1 + theta)
            self.gamma = (1 - theta) ** 3

        # smoothing
        location = expected_location + self.alpha * error
        v = expected_velocity + (self.beta / delta_t) * error
        a = self.last_acceleration + (self.gamma * (error / delta_t**2))

        # updating lists
        self.velocity_list.append(v)
        self.acceleration_list.append(a)
        self.locations.append(location)
        self.sample_list.append(s)
        self.errors.append(error)

    def predict(self, t):
        # x+(t*v)
        prediction = self.last_location + (t * self.last_velocity) + (0.5 * t**2 * self.last_acceleration)
        # v+(t*a)
        prediction_v = self.last_velocity + (t * self.last_acceleration)

        # for debugging and results
        self.predictions.append(prediction)
        return prediction, prediction_v

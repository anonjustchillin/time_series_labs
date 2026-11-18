# Модифікувати скалярний фільтр: розробити алгоритм адаптивної модифікації рекурентного фільтра
# для подолання ефекту розходження.
# Рішення у емпірично підібраних константах в параметрах фільтрів
# лише для конкретної структури вхідних даних не вважається ефективним.


class Sample:
    def __init__(self, x, t, v):
        self.location = x
        self.velocity = v
        self.time = t

    def __repr__(self):
        return f"Sample({self.location}, {self.velocity}, {self.time})"


class AlphaBetaGammaFilter:
    def __init__(self, init_sample, alpha=1.0, beta=0.1, gamma=0.0, velocity=1.0, acceleration=0.0):
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.velocity_list = [velocity]
        self.acceleration_list = [acceleration]
        self.sample_list = [init_sample]
        self.locations = [init_sample.location]
        self.errors = []
        self.predictions = []

    @property
    def last_sample(self):
        return self.sample_list[-1]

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
        location = expected_location + self.alpha * error
        v = expected_velocity + (self.beta / delta_t) * error
        a = self.last_acceleration + (self.gamma * (error / delta_t**2))

        # for debugging and results
        self.velocity_list.append(v)
        self.acceleration_list.append(a)
        self.locations.append(location)
        self.sample_list.append(s)
        self.errors.append(error)

    def predict(self, t):
        # x+(t*v)
        prediction = self.last_sample.location + (t * self.last_velocity)
        # v+(t*a)
        prediction_v = self.last_velocity + (t * self.last_acceleration)

        # for debugging and results
        self.predictions.append(prediction)
        return prediction, prediction_v

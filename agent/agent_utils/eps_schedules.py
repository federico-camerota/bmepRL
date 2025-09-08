import math

class FixedEps:
    def __call__(self, eps):
        return eps

class EpisodeDecay:
    def __init__(self):
        self._ep_count = 0

    def __call__(self, eps):
        self._ep_count += 1
        return 1.0 / self._ep_count


class LinearDecay:
    def __init__(self, max_eps, min_eps, horizon):
        self._max_eps = max_eps
        self._min_eps = min_eps

        self._horizon = horizon
        self._step_count = 0

    def __call__(self, eps):
        self._step_count += 1
        return self._max_eps - (self._step_count / self._horizon) * (self._max_eps - self._min_eps)


class ExponentialDecay:
    def __init__(self, min_eps, exp_factor):
        self._min_eps = min_eps
        self._exp_factor = exp_factor

    def __call__(self, eps):
        return max(eps * self._exp_factor, self._min_eps)


class CycleScheduling:
    def __init__(self, min_eps, max_eps, cycle_steps):
        self._min_eps = min_eps
        self._max_eps = max_eps
        self._cycle_steps = cycle_steps

        self._n_steps = 0

    def __call__(self, eps):
        return self._min_eps + math.cos((self._n_steps / self._cycle_steps) * math.pi) * (self._max_eps - self._min_eps)

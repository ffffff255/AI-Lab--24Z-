import numpy as np

MAX_T = 10**5
LEARN_RATE = 10**-3
PRINT_STEP = 10**3


class Perceptron:
    def __init__(self, n, n_x=1, n_y=1):
        self.hidden_weights = np.random.uniform(-1, 1, (n, n_x + 1))
        self.output_weights = np.zeros((n_y, n + 1))

    def train(
        self,
        sampling_fun,
        iterations=MAX_T,
        learn_rate=LEARN_RATE,
        print_step=PRINT_STEP,
    ):
        for i in range(iterations):
            try:
                x, yd = sampling_fun()
                self.yd = yd
                self.y0 = np.append(x, [[1]], axis=0)
                self._calc_hidden_layer()
                self._calc_output_layer()
                if print_step and i % print_step == 0:
                    print(f"i={i}:\tdiff={self.y2 - self.yd}")
                self._calc_output_grad()
                self._calc_hidden_grad()
                self.output_weights -= learn_rate * self.output_grad
                self.hidden_weights -= learn_rate * self.hidden_grad
            except KeyboardInterrupt:
                return i
        return iterations

    def _psi(self, input: np.ndarray):
        return np.tanh(input)

    def _d_psi(self, input: np.ndarray):
        return 1 / np.cosh(input) ** 2

    def _calc_hidden_layer(self):
        self.s1 = self.hidden_weights @ self.y0
        self.y1 = np.append(self._psi(self.s1), [[1]], axis=0)

    def _calc_output_layer(self):
        self.y2 = self.output_weights @ self.y1

    def _calc_output_grad(self):
        self.output_grad = 2 * (self.y2 - self.yd) @ self.y1.T

    def _calc_hidden_grad(self):
        self.hidden_grad = (
            2
            * (
                np.delete(self.output_weights.T, -1, axis=0)
                @ (self.y2 - self.yd)
            )
            * (self._d_psi(self.s1) @ self.y0.T)
        )

    def output(self, input: np.ndarray):
        self.y0 = np.append(np.asarray(input).reshape(-1, 1), [[1]], axis=0)
        self._calc_hidden_layer()
        self._calc_output_layer()
        return self.y2

    def outputs(self, inputs: np.ndarray):
        n = len(inputs)
        Y = np.asarray([None] * n)
        for i in range(n):
            Y[i] = self.output(inputs[i])
        return Y

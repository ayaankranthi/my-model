import numpy

class Model:
    weights = [
        [4.6, 5.8, 3.0, 4.8, 2.5, 3.3],
        [2.4, 5.3, 3.4, 5.1],
        [6.8, 9.4]
    ]
    @staticmethod
    def neuron(inputs: list[float], ws: list[float]) -> float:
        inputs_array = numpy.asarray(inputs, dtype=float)
        weights_array = numpy.asarray(ws, dtype=float)
        return float(numpy.dot(inputs_array, weights_array))

    def neural_net(self, seeds: list[float], layer_neurons_at_inputs: int) -> list[float]:
        params = self.weights
        for li in range(len(params)):
            for i in range(0, len(params[li]), 2):
                w1 = params[li][i - 1]
                w2 = params[li][i]

if __name__ == "__main__":
    model = Model()
    model.neural_net(seeds=[2.5, 6.5, 5.5, 3.4, 5.4, 2.3])
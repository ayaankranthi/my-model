import numpy

class model:
    whs = [
        [4.6, 5.8, 3.0, 4.8, 2.5, 3.3],
        [2.4, 5.3, 3.4, 5.1],
        [6.8, 9.4]
    ]
    @staticmethod
    def neuron(inputs: list[float], ws: list[float]) -> float:
        inputs_array = numpy.asarray(inputs, dtype=float)
        weights_array = numpy.asarray(ws, dtype=float)
        return float(numpy.dot(inputs_array, weights_array))

    @staticmethod
    def neural_net(self, seeds: list(float), input_layer_neurons = 3, hedden_layer_neurons = 2, output_layer_neurons = 1) -> list(float):
        whs = self.whs
        for li in range(len(whs)):
            for i in range(len(whs[li]), 0, 2):
                w1 = whs[li][i - 1]
                w2 = whs[li][i]

if __name__ == "__main__":
    model.neural_net(seeds=[2.5, 6.5, 5.5, 3.4, 5.4, 2.3])

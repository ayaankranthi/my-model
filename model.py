import numpy


class model:
    @staticmethod
    def neuron(inputs: list[float], ws: list[float]) -> float:
        """Return the weighted sum for one neuron."""
        inputs_array = numpy.asarray(inputs, dtype=float)
        weights_array = numpy.asarray(ws, dtype=float)
        return float(numpy.dot(inputs_array, weights_array))

    @staticmethod
    def neural_net(
        inputs: list[float],
        layers: list[list[list[float]]],
    ) -> list[float]:
        """Run inputs through dense layers, using sigmoid activations.

        Each layer is a list of weight vectors, one vector per neuron.
        Every weight vector must have the same length as the previous layer's
        outputs.
        """
        activations = numpy.asarray(inputs, dtype=float)
        if activations.ndim != 1:
            raise ValueError("inputs must be a one-dimensional sequence")

        for layer in layers:
            if not layer:
                raise ValueError("layers must not be empty")
            weighted_sums = numpy.asarray(
                [model.neuron(activations, weights) for weights in layer],
                dtype=float,
            )
            # Clipping keeps exp() numerically stable for large values.
            clipped = numpy.clip(weighted_sums, -500, 500)
            activations = 1.0 / (1.0 + numpy.exp(-clipped))

        return activations.tolist()

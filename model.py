import numpy

class model:
    def neuron(inputs: list[float], ws: list[float]):
        inputs = numpy.array(inputs)
        ws = numpy.array(ws)
        output = ws * inputs
        return output
    def neural_net():
        passe
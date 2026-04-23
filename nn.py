import random
from engine import Value
class Neuron:
    def __init__(self, nin, nonlin=True):
        # nin = number of inputs
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(0.0)
        self.nonlin = nonlin

    def __call__(self, x):
        # x is a list of Value inputs
        act = self.b
        for wi, xi in zip(self.w, x):
            act = act + wi * xi

        return act.relu() if self.nonlin else act

    def parameters(self):
        return self.w + [self.b]
    
class Layer:
    def __init__(self, nin, nout, nonlin=True):
        # nin: number of inputs to the layer
        # nout: number of neurons (outputs) in this layer
        self.neurons = [Neuron(nin=nin, nonlin=nonlin) for _ in range(nout)]

    def __call__(self, x):
        # x is a list of Value inputs
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs

    def parameters(self):
        params = []
        for neuron in self.neurons:
            params.extend(neuron.parameters())
        return params  
class MLP:
    def __init__(self, nin, nouts):
        """
        nin   : number of inputs
        nouts : list like [16, 16, 1] meaning:
                - first layer: nin -> 16
                - second layer: 16 -> 16
                - third layer: 16 -> 1
        """
        sz = [nin] + nouts
        self.layers = []
        for i in range(len(nouts)):
            nin_layer = sz[i]
            nout_layer = sz[i + 1]
            # last layer typically without nonlinearity
            nonlin = (i != len(nouts) - 1)
            self.layers.append(Layer(nin_layer, nout_layer, nonlin=nonlin))

    def __call__(self, x):
        # x is a list of Value inputs
        for layer in self.layers:
            x = layer(x if isinstance(x, list) else [x])
        return x  # final x can be a Value or list of Values

    def parameters(self):
        params = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params

import math
class Value:
    def __init__(self, data, _children=(), _op=''):
        self.data = float(data)          # the scalar value
        self.grad = 0.0                  # gradient of this value
        self._prev = set(_children)      # parent nodes
        self._op = _op                   # operation that created this node
        self._backward = lambda: None    # function for backprop

    def __repr__(self):
        return f"Value(data={self.data}, grad={self.grad})"
    
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')

        def _backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad

        out._backward = _backward
        return out
    
    def __radd__(self, other):
        # for expressions like 3 + x
        return self + other
    
    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out
    
    def __rmul__(self, other):
        # for expressions like 3 * x
        return self * other

    def __neg__(self):
        # unary minus: -x
        return self * -1

    def __sub__(self, other):
        # x - y  ==  x + (-y)
        other = other if isinstance(other, Value) else Value(other)
        return self + (-other)

    def __rsub__(self, other):
        # for expressions like 2 - x
        other = other if isinstance(other, Value) else Value(other)
        return other + (-self)
    
    def __pow__(self, other):
        assert isinstance(other, (int, float)), "only supporting int/float powers for now"
        out = Value(self.data ** other, (self,), f'**{other}')

        def _backward():
            self.grad += (other * (self.data ** (other - 1))) * out.grad

        out._backward = _backward
        return out
    
    def __truediv__(self, other):
        # x / y  ==  x * (y ** -1)
        other = other if isinstance(other, Value) else Value(other)
        return self * (other ** -1)

    def __rtruediv__(self, other):
        # for expressions like 2 / x
        other = other if isinstance(other, Value) else Value(other)
        return other * (self ** -1)
    
    def exp(self):
        out = Value(math.exp(self.data), (self,), 'exp')

        def _backward():
            self.grad += out.data * out.grad  # derivative of exp is exp

        out._backward = _backward
        return out
    
    def log(self):
        assert self.data > 0, "log undefined for non-positive values"
        out = Value(math.log(self.data), (self,), 'log')

        def _backward():
            self.grad += (1 / self.data) * out.grad

        out._backward = _backward
        return out
    
    def relu(self):
        out = Value(self.data if self.data > 0 else 0.0, (self,), 'relu')

        def _backward():
            self.grad += (1.0 if out.data > 0 else 0.0) * out.grad

        out._backward = _backward
        return out
    
    def backward(self):
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)

        self.grad = 1.0
        for node in reversed(topo):
            node._backward()

def numerical_grad(f, x0, h=1e-6):
    """
    f: function that takes a Python float and returns a Python float
    x0: point where we estimate the derivative
    h: small step size
    """
    return (f(x0 + h) - f(x0 - h)) / (2 * h)

#Test Code
if __name__ == "__main__":
    def f_autograd(x_val):
        x = Value(x_val)
        y = (x * x) + 3 * x + 1
        y.backward()
        return y.data, x.grad

    x0 = 2.0
    y_val, grad_auto = f_autograd(x0)

    def f_plain(x):
        return x * x + 3 * x + 1

    grad_num = numerical_grad(f_plain, x0)

    print("y(x0)        =", y_val)
    print("autograd grad=", grad_auto)
    print("numeric grad =", grad_num)
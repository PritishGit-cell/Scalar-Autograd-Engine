# Scalar Autograd Engine

This project implements a scalar reverse-mode automatic differentiation engine in pure Python.

## Features
- Scalar `Value` class with overloaded operations
- Reverse topological `backward()` for gradient propagation
- Numerical gradient checking
- `Neuron`, `Layer`, and `MLP` built entirely using `Value`
- SGD training on a 2D binary classification dataset
- Decision boundary visualization across epochs

## Files
- `engine.py` : Implements the `Value` class, autodiff operations, and backward pass
- `nn.py` : Implements `Neuron`, `Layer`, and `MLP`
- `train.py` : Trains the MLP on a 2D binary dataset and visualizes the decision boundary
- `decision_boundary_epochs.png` : Saved plot of decision boundaries across epochs

## How to Run

Run the following commands in the project folder:

```bash
python engine.py
python train.py
```

## Expected Output
- `engine.py` prints autograd gradient and numerical gradient for comparison
- `train.py` prints training loss across epochs
- A plot window opens showing decision boundary snapshots
- The plot is saved as `decision_boundary_epochs.png`

## Submission
This project is prepared for submission as a public GitHub repository.
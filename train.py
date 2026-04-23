from engine import Value
from nn import MLP
import matplotlib.pyplot as plt
import copy

data = [
    ([-2.0, -1.0], 0),
    ([-1.0, -1.0], 0),
    ([-1.5, -0.5], 0),
    ([1.0, 1.0],   1),
    ([2.0, 1.0],   1),
    ([1.5, 1.5],   1),
]

model = MLP(nin=2, nouts=[4, 4, 1])

lr = 0.05
epochs = 50
snapshot_epochs = [0, 1, 2, 5, 10, 20, 49]
snapshots = {}

for epoch in range(epochs):
    losses = []

    for x_raw, y_raw in data:
        x_vals = [Value(x_raw[0]), Value(x_raw[1])]
        score = model(x_vals)
        if isinstance(score, list):
            score = score[0]

        target = Value(y_raw)
        losses.append((score - target) ** 2)

    loss = sum(losses[1:], losses[0]) if len(losses) > 1 else losses[0]

    for p in model.parameters():
        p.grad = 0.0

    loss.backward()

    for p in model.parameters():
        p.data -= lr * p.grad

    print(f"epoch {epoch}: loss = {loss.data}")

    if epoch in snapshot_epochs:
        snapshots[epoch] = copy.deepcopy(model)

def predict(model, x1, x2):
    out = model([Value(x1), Value(x2)])
    if isinstance(out, list):
        out = out[0]
    return out.data


fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.flatten()

x_vals_class0 = [x[0] for x, y in data if y == 0]
y_vals_class0 = [x[1] for x, y in data if y == 0]

x_vals_class1 = [x[0] for x, y in data if y == 1]
y_vals_class1 = [x[1] for x, y in data if y == 1]

grid_x = [i / 10.0 for i in range(-30, 31)]
grid_y = [i / 10.0 for i in range(-30, 31)]

for idx, epoch in enumerate(snapshot_epochs):
    ax = axes[idx]
    model_snap = snapshots[epoch]

    xs = []
    ys = []
    zs = []

    for gx in grid_x:
        for gy in grid_y:
            xs.append(gx)
            ys.append(gy)
            zs.append(predict(model_snap, gx, gy))

    ax.scatter(xs, ys, c=zs, cmap="coolwarm", alpha=0.25, s=20)
    ax.scatter(x_vals_class0, y_vals_class0, color="blue", label="Class 0")
    ax.scatter(x_vals_class1, y_vals_class1, color="red", label="Class 1")
    ax.set_title(f"Epoch {epoch}")
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)

axes[-1].axis("off")
plt.tight_layout()
plt.savefig("decision_boundary_epochs.png", dpi=200)
plt.show()

def predict(model, x1, x2):
    out = model([Value(x1), Value(x2)])
    if isinstance(out, list):
        out = out[0]
    return out.data


fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.flatten()

x_vals_class0 = [x[0] for x, y in data if y == 0]
y_vals_class0 = [x[1] for x, y in data if y == 0]

x_vals_class1 = [x[0] for x, y in data if y == 1]
y_vals_class1 = [x[1] for x, y in data if y == 1]

grid_x = [i / 10.0 for i in range(-30, 31)]
grid_y = [i / 10.0 for i in range(-30, 31)]

for idx, epoch in enumerate(snapshot_epochs):
    ax = axes[idx]
    model_snap = snapshots[epoch]

    xs = []
    ys = []
    zs = []

    for gx in grid_x:
        for gy in grid_y:
            xs.append(gx)
            ys.append(gy)
            zs.append(predict(model_snap, gx, gy))

    ax.scatter(xs, ys, c=zs, cmap="coolwarm", alpha=0.25, s=20)
    ax.scatter(x_vals_class0, y_vals_class0, color="blue", label="Class 0")
    ax.scatter(x_vals_class1, y_vals_class1, color="red", label="Class 1")
    ax.set_title(f"Epoch {epoch}")
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)

axes[-1].axis("off")
plt.tight_layout()
plt.show()
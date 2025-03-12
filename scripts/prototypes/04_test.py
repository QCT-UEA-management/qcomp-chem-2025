import pennylane as qml
from pennylane import numpy as np

dev = qml.device('default.qubit', wires=2)

@qml.qnode(dev)
def circuit(params):
    qml.RX(params[0], wires=0)
    qml.RY(params[1], wires=1)
    qml.CNOT(wires=[0, 1])
    return qml.expval(qml.PauliZ(0))

op = []
op.append(qml.RX(0.1, wires=0))

from pennylane.templates import StronglyEntanglingLayers

n_layers = 2
n_wires = 3
shape = StronglyEntanglingLayers.shape(n_layers=n_layers, n_wires=n_wires)
params = np.random.random(shape)


def cost(params):
    return circuit(params)

opt = qml.GradientDescentOptimizer(stepsize=0.1)
steps = 100
params = np.random.random(2)

for i in range(steps):
    params = opt.step(cost, params)
    if (i + 1) % 10 == 0:
        print(f"Step {i+1}, Cost: {cost(params)}")

print(qml.draw(circuit)(params))


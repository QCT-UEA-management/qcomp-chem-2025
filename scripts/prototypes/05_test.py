import pennylane as qml
from pennylane import numpy as np

# Define a PennyLane device
dev = qml.device("default.qubit", wires=2)

# Create an empty operation list
op_list = []

# Dynamically append operators (these will be stored, not executed immediately)
op_list.append(lambda params: qml.RX(params[0], wires=0))
op_list.append(lambda params: qml.RY(params[1], wires=1))
op_list.append(lambda params: qml.CNOT(wires=[0, 1]))  # CNOT has no parameters

# Define a QNode using dynamically generated operators
@qml.qnode(dev)
def circuit(params):
    for op in op_list:
        op(params)  # Call stored operation with parameters
    return qml.expval(qml.PauliZ(0))

# Define a cost function
def cost(params):
    return circuit(params)

# Initialize parameters randomly
params = np.random.random(2)

# Set up the optimizer
opt = qml.GradientDescentOptimizer(stepsize=0.1)
steps = 100  # Number of optimization steps

# Optimization loop
for i in range(steps):
    params = opt.step(cost, params)  # Update parameters
    if (i + 1) % 10 == 0:  # Print progress every 10 steps
        print(f"Step {i+1}, Cost: {cost(params)}")

# Print final circuit visualization
print(qml.draw(circuit)(params))


import functools
import warnings
import jax
from jax import numpy as jnp
import pennylane as qml

jax.config.update("jax_enable_x64", True)

dataset = qml.data.load("qchem", molname="H2", bondlength=0.7)[0]
H, num_qubits = dataset.hamiltonian, len(dataset.hamiltonian.wires)

print("Required number of qubits:", num_qubits)
print(H)

# Create a 4 qubit simulator
dev = qml.device("default.qubit", shots=1000, seed=904932)

# number of electrons
electrons = 2

# Define the Hartree-Fock initial state for our variational circuit
initial_state = qml.qchem.hf_state(electrons, num_qubits)

# Construct the UCCSD ansatz
singles, doubles = qml.qchem.excitations(electrons, num_qubits)
s_wires, d_wires = qml.qchem.excitations_to_wires(singles, doubles)
ansatz = functools.partial(
    qml.UCCSD, init_state=initial_state, s_wires=s_wires, d_wires=d_wires
)

# generate the cost function
@qml.qnode(dev, interface="jax")
def cost_circuit(params):
    ansatz(params, wires=range(num_qubits))
    return qml.expval(H)


from jax import random as random
key, scale = random.PRNGKey(0), jnp.pi
params = random.normal(key, shape=(len(singles) + len(doubles),)) * scale
with qml.Tracker(dev) as tracker:  # track the number of executions
    print("Cost function value:", cost_circuit(params))

print("Number of quantum evaluations:", tracker.totals['executions'])

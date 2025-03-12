import pennylane as qml
import functools
import jax
import numpy as np
import time
from pennylane import qchem
import pyscf
import pennylane.numpy as pnp  # Use PennyLane's NumPy for differentiability

jax.config.update("jax_enable_x64", True)

# -------------------------------------------------
# 0. FCI Classical Calculation for H2 using PySCF
# -------------------------------------------------------
re = 0.74
mol = pyscf.M(
    atom='H 0 0 0; H 0 0 0.74',  # in Angstrom
    basis='sto3g',
)

E_nuc = mol.energy_nuc()
myhf = mol.RHF().run()
cisolver = pyscf.fci.FCI(myhf)
E_HF = myhf.kernel()
E_FCI = cisolver.kernel()[0]
print('E(nuc) = %.12f' % E_nuc)
print('E(HF) = %.12f' % E_HF)
print('E(FCI) = %.12f' % E_FCI)

# -------------------------------
# 1. Define Molecular System for PennyLane lib.
# -------------------------------
symbols = ["H", "H"]
geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, re]])
molecule = qchem.Molecule(symbols, geometry, unit="angstrom")
H, num_qubits = qchem.molecular_hamiltonian(molecule)

# Create a simulator with analytical mode (shots=None for exact expectation values)
dev = qml.device("default.qubit", shots=None)
#dev = qml.device("default.qubit", shots=1000, seed=1000)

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

# Generate the cost function
@qml.qnode(dev)
def cost_circuit(params):
    ansatz(params, wires=range(num_qubits))
    return qml.expval(H)

# -------------------------------
# 2. VQE Optimization Loop
# -------------------------------

# Initialize trainable parameters
pnp.random.seed(42)  # Set seed for reproducibility
params = pnp.array(0.01 * pnp.random.normal(size=(len(singles) + len(doubles),)), requires_grad=True)

# Define the optimizer
optimizer = qml.AdamOptimizer(stepsize=0.1)  # Reduce step size for better convergence
max_iterations = 200  # Increase iterations for better accuracy
convergence_tol = 1e-5  # Tighter convergence criteria

# Optimization loop
prev_energy = 10.0
for n in range(max_iterations):
    params, energy = optimizer.step_and_cost(cost_circuit, params)
    
    if abs(prev_energy - energy) < convergence_tol:
        break
    prev_energy = energy
    
    #if n % 10 == 0:  # Print progress every 10 iterations
    print(f"Iteration {n+1}: Energy = {energy:.12f}")

print("Final optimized energy:", energy)
print("Error:", abs(E_FCI - energy))

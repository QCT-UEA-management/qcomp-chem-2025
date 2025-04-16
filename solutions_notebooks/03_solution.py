import pennylane as qml
import functools
import numpy as np
import time
from pennylane import qchem
import pyscf
import pennylane.numpy as pnp
import scipy.optimize  # Import SciPy optimizers


# -------------------------------------------------
# 0. FCI Classical Calculation for LiH using PySCF
# -------------------------------------------------------
mol = pyscf.M(
    atom = 'Li 0 0 0; H 0 0 1.5957',  # in Angstrom
    basis = 'sto3g',
    verbose = 0
)

E_nuc = mol.energy_nuc()
myhf = mol.RHF().run()
cisolver = pyscf.fci.FCI(myhf)
E_HF = myhf.kernel()
E_FCI = cisolver.kernel()[0]

# -------------------------------
# 1. Define Molecular System for PennyLane lib.
# -------------------------------
symbols = ["Li", "H"]
geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.5957]])
molecule = qchem.Molecule(symbols, geometry, unit="angstrom")
H, num_qubits = qchem.molecular_hamiltonian(
    molecule,
    active_electrons = 2,
    active_orbitals = 5,
    )

print(f"num_qubits = {num_qubits}")

dev = qml.device("default.qubit")

active_electrons = 2

initial_state = qml.qchem.hf_state(electrons = active_electrons, orbitals = num_qubits)

initial_state = qml.qchem.hf_state(electrons = active_electrons, orbitals = num_qubits)

singles, doubles = qml.qchem.excitations(electrons = active_electrons, orbitals = num_qubits)
s_wires, d_wires = qml.qchem.excitations_to_wires(singles, doubles)
ansatz = functools.partial(
    qml.UCCSD, init_state=initial_state, s_wires=s_wires, d_wires=d_wires
)

@qml.qnode(dev)
def cost_circuit(params):
    ansatz(params, wires=range(num_qubits))
    return qml.expval(H)


class ConvergenceTracker:
    def __init__(self, tol, patience):
        self.tol = tol
        self.patience = patience
        self.counter = 0

    def update(self, diff):
        if diff < self.tol:
            self.counter += 1
        else:
            self.counter = 0
        return self.counter >= self.patience
    

pnp.random.seed(42) 
params = pnp.array(0.01 * pnp.random.normal(size=(len(singles) + len(doubles),)), requires_grad=True)
optimizer = qml.AdamOptimizer(stepsize=0.1)  

convergence_tol = 1e-4
convergence_patience = 3
convergence = ConvergenceTracker(convergence_tol, convergence_patience)

max_iterations = 200  
energy_values = []
prev_energy = 10.0


for n in range(max_iterations):
    start_time = time.time()
    params, energy = optimizer.step_and_cost(cost_circuit, params)
    diff = abs(prev_energy - energy)
    prev_energy = energy
    energy_values.append(energy)
    end_time = time.time()
    
    if (n + 1) % 10 == 0: print(f"Iteration {n+1}: Energy = {energy:.12f} : diff = {diff} : wt = {end_time - start_time} s")

    if convergence.update(diff):
        print(f"Converged after {n+1} iterations with consistent energy difference.")
        break

print("E_VQE = ", energy)
print("E_FCI = ", E_FCI)
print("Error:", abs(E_FCI - energy))


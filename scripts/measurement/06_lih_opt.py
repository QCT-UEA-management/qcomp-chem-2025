import pennylane as qml
import functools
import jax
import numpy as np
import time
from pennylane import qchem
import pyscf
import scipy.optimize  # Import SciPy optimizers

jax.config.update("jax_enable_x64", True)

# -------------------------------------------------
# 0. FCI Classical Calculation for LiH using PySCF
# -------------------------------------------------------
conversion_factor = 1.8897259886  # value of 1 Angstrom in a.u
re = 1.5957
mol = pyscf.M(
    atom = 'Li 0 0 0; H 0 0 ' + str(re),  # in Angstrom
    basis = 'sto3g',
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
symbols = ["Li", "H"]
geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, re]])
molecule = qchem.Molecule(symbols, geometry, unit="angstrom")
H, num_qubits = qchem.molecular_hamiltonian(
    molecule,
    active_electrons = 2,
    active_orbitals = 5
    )


# Create a Hamiltonian for potential meassurement optimization:
cs = [c for c in H.terms()[0]]
H = qml.Hamiltonian(coeffs = cs, observables = H.terms()[1], grouping_type="commuting")


# Create a simulator with analytical mode (shots=None for exact expectation values)
dev = qml.device("default.qubit", shots=None)
dev = qml.device("default.qubit", shots=10000, seed=904932)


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
# 2. VQE Optimization with COBYLA
# -------------------------------

# Initialize parameters (NO requires_grad needed for COBYLA)
np.random.seed(42)
params = 0.01 * np.random.normal(size=(len(singles) + len(doubles),))

# Define the objective function for COBYLA
def objective(params):
    return cost_circuit(params)

# Use SciPy’s COBYLA optimizer
start_time = time.time()

result = scipy.optimize.minimize(objective, params, method="COBYLA", options={"maxiter": 50, "disp": True})

end_time = time.time()


# Extract the optimized energy and parameters
optimized_energy = result.fun
optimized_params = result.x

print("Final optimized energy:", optimized_energy)
print("Error:", abs(E_FCI - optimized_energy))
print(f'wall_time = {end_time - start_time} s')
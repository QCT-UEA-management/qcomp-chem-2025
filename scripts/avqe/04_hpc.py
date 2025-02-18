import pennylane as qml
import numpy as np
import time
import optax  # Optimizer
from jax import numpy as jnp
from pennylane import qchem  # Quantum chemistry module
from pennylane import transform
import random  # For random selection from top gradients
from adapt_vqe import JaxAdaptiveOptimizer
import pyscf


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
print(num_qubits)
# Get Hartree-Fock (HF) reference state
# If an active space is defined, electrons is the number of active electrons.
# If an active space is defined, orbitals is the number of active spin-orbitals.
hf_state = qchem.hf_state(electrons = 2, orbitals = num_qubits) 

# -------------------------------
# 2. Generate Excitation Operators
# -------------------------------
singles, doubles = qchem.excitations(electrons = 2, orbitals = num_qubits)
singles_excitations = [qml.SingleExcitation(0.0, x) for x in singles]
doubles_excitations = [qml.DoubleExcitation(0.0, x) for x in doubles]
doubles_excitations_extra = [qml.DoubleExcitation(0.0, x) for x in doubles]
operator_pool = doubles_excitations + singles_excitations
# print(f"Total number of excitations = {len(singles) + len(doubles)}")


# -------------------------------
# 3. Define Quantum Circuit and Optimizer.
# -------------------------------
dev = qml.device("default.qubit", wires = num_qubits)

@qml.qnode(dev)
def circuit():
    [qml.PauliX(i) for i in np.nonzero(hf_state)[0]]
    return qml.expval(H)

#opt = qml.optimize.AdaptiveOptimizer() 
opt = JaxAdaptiveOptimizer()
# -------------------------------------------------
# 4. Execute the main algorithm loop. 
# The goal is to reach good accuracy compared with FCI. 
# Chemical accuracy generally is associated with absolute errors 
# below 1 kcal/mole ( ≈ 1.59 * 10^-3 a.u).
# -------------------------------------------------
energy = 0.
gradient = 10.
ite = 0
max_iteration = 100  # Prevent infinite loop
start_time = time.time()

while gradient >= 3e-3 and ite < max_iteration:
    circuit, energy, gradient = opt.step_and_cost(circuit, operator_pool)  
    print("n = {:},  E = {:.8f} H, Largest Gradient = {:.4f}".format(ite, energy, gradient))
    ite += 1

end_time = time.time()

# Visualize the circuit
#circuit = qml.transforms.decompose(circuit, gate_set={qml.CNOT, qml.RX, qml.RY, qml.RZ})
print("n = {:},  E = {:.8f} H, Largest Gradient = {:.3f}".format(ite, energy, gradient))
print(qml.draw(circuit, decimals=None)())
print()

print(f'wall_time = {end_time - start_time} s')
print(f'E_AVQE = {energy}')
print(f'error = {abs(energy - E_FCI)}')

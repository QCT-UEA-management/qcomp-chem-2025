import pennylane as qml
import functools
import jax
import numpy as np
import time
from pennylane import qchem
import pyscf
jax.config.update("jax_enable_x64", True)


# -------------------------------------------------
# 0. FCI Classical Calculation for H2 using PySCF
# -------------------------------------------------------
conversion_factor = 1.8897259886  # value of 1 Angstrom in a.u
re = 0.74
mol = pyscf.M(
    atom = 'H 0 0 0; H 0 0 0.74',  # in Angstrom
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
symbols = ["H", "H"]
geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, conversion_factor*re]])
molecule = qchem.Molecule(symbols, geometry)
Ham, num_qubits = qchem.molecular_hamiltonian(molecule)


# Create a Hamiltonian for potential meassurement optimization:
cs = [c for c in Ham.terms()[0]]
H = qml.Hamiltonian(coeffs = cs, observables = Ham.terms()[1], grouping_type="qwc")
H = Ham
#print(f'H = {H.grouping_indices}')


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
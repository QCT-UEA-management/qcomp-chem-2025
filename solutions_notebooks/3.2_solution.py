import functools
import numpy as np
import pennylane as qml
from pennylane import qchem
from functools import partial
from pennylane.transforms import fold_global, poly_extrapolate, decompose, mitigate_with_zne

##############################################################################
# 1) H2 molecule (equilibrium distance ~0.74 Å) and Hamiltonian
##############################################################################
symbols = ["H", "H"]
geometry = np.array([[0.0, 0.0, 0.0],
                     [0.0, 0.0, 0.74]])  # Angstrom
electrons = 2

molecule = qchem.Molecule(symbols, geometry, charge=0, mult=1, unit="angstrom")
H, num_qubits = qchem.molecular_hamiltonian(molecule)
print("Number of qubits:", num_qubits)
print("Hamiltonian:\n", H)

##############################################################################
# 2) HF state and UCCSD ansatz
##############################################################################
hf_state = qchem.hf_state(electrons, num_qubits)
singles, doubles = qchem.excitations(electrons, num_qubits)
s_wires, d_wires = qchem.excitations_to_wires(singles, doubles)

ansatz = functools.partial(
    qml.UCCSD,
    init_state=hf_state,
    s_wires=s_wires,
    d_wires=d_wires,
)

##############################################################################
# 3) Load pre-optimized VQE parameters
##############################################################################
params = np.load("h2_vqe_optimized_params.npy")
print("Loaded optimized parameters from file.")

##############################################################################
# 4) Devices
##############################################################################
ideal_dev = qml.device("default.qubit", wires=num_qubits)

base_mixed = qml.device("default.mixed", wires=num_qubits)

# Add device-level noise model
fcond = qml.noise.wires_in(range(num_qubits))
noise = qml.noise.partial_wires(qml.AmplitudeDamping, 0.00001)  # adjust strength
noise_model = qml.NoiseModel({fcond: noise})
noisy_dev = qml.add_noise(base_mixed, noise_model=noise_model)

##############################################################################
# 5) QNodes (unitary-only, noise handled by the device)
##############################################################################
@qml.qnode(ideal_dev)
def energy_ideal(th):
    ansatz(th, wires=range(num_qubits))
    return qml.expval(H)

# Noisy QNode (unmitigated) with decomposition
@partial(qml.transforms.decompose, gate_set={"RY", "RX", "RZ", "CNOT"})
@qml.qnode(noisy_dev)
def energy_noisy(th):
    ansatz(th, wires=range(num_qubits))
    return qml.expval(H)

# Noisy QNode (mitigated with ZNE)
@partial(
    mitigate_with_zne,
    scale_factors=[1.0, 2.0, 3.0],
    folding=fold_global,
    extrapolate=poly_extrapolate,
    extrapolate_kwargs={"order": 2},
    reps_per_factor=5,
)
@partial(qml.transforms.decompose, gate_set={"RY", "RX", "RZ", "CNOT"})
@qml.qnode(noisy_dev)
def energy_mitigated(th):
    ansatz(th, wires=range(num_qubits))
    return qml.expval(H)

##############################################################################
# 6) Evaluate energies
##############################################################################
E_ideal = energy_ideal(params)
E_noisy = energy_noisy(params)
E_mitig = energy_mitigated(params)

##############################################################################
# 7) Print results
##############################################################################
print("\n=== Results for H2 at 0.74 Å ===")
print(f"Ideal VQE energy:      {E_ideal:.8f} Ha")
print(f"Noisy VQE energy:      {E_noisy:.8f} Ha")
print(f"ZNE-mitigated energy:  {E_mitig:.8f} Ha")

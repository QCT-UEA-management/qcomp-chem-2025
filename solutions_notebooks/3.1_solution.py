import functools
import numpy as np
import pennylane as qml
from pennylane import qchem
import pennylane.numpy as pnp  
from utils import format_statevector_ket

##############################################################################
# Define the molecular system (H2 molecule at equilibrium distance ~0.74 Å)
##############################################################################

symbols = ["H", "H"]  # Atoms
geometry = np.array([[0.0, 0.0, 0.0],   # Position of first H atom
                     [0.0, 0.0, 0.74]]) # Position of second H atom (Å)
electrons = 2

# Build the molecule and molecular Hamiltonian
molecule = qchem.Molecule(symbols, geometry, charge=0, mult=1, unit="angstrom")
H, num_qubits = qchem.molecular_hamiltonian(molecule)

# Use a simulator backend
dev = qml.device("default.qubit", wires=num_qubits)

##############################################################################
# Define reference Hartree–Fock (HF) state
##############################################################################

# Construct HF occupation vector (bitstring) for the given number of electrons
hf_state = qml.qchem.hf_state(electrons, num_qubits)

##############################################################################
# Define UCCSD ansatz
##############################################################################

# Generate single and double excitations
singles, doubles = qchem.excitations(electrons, num_qubits)
s_wires, d_wires = qchem.excitations_to_wires(singles, doubles)

# Wrap UCCSD ansatz with partial to fix HF state and excitation wires
ansatz = functools.partial(
    qml.UCCSD, init_state=hf_state, s_wires=s_wires, d_wires=d_wires
)

##############################################################################
# QNodes to prepare quantum states
##############################################################################

@qml.qnode(dev)
def prepare_hf_state():
    """Prepare the Hartree–Fock reference state."""
    qml.BasisState(hf_state, wires=range(num_qubits))
    return qml.state()

@qml.qnode(dev)
def prepare_uccsd_state(params):
    """Prepare the UCCSD state with given parameters."""
    ansatz(params, wires=range(num_qubits))
    return qml.state()

##############################################################################
# Load optimized VQE parameters and visualize states
##############################################################################

params = np.load("h2_vqe_optimized_params.npy")

# Compute both states
uccsd_state = prepare_uccsd_state(params)
hf_full_state = prepare_hf_state()

# Pretty-print the statevectors in ket notation
print(f"|Ψ⟩ (UCCSD state) = {format_statevector_ket(uccsd_state)}")
print(f"|HF⟩ (Hartree–Fock) = {format_statevector_ket(hf_state)}")

##############################################################################
# Overlap estimation using the Hadamard test
##############################################################################

# Select an ancillary qubit (use one beyond the system qubits)
ancilla_wire = num_qubits  

# Redefine device with ancilla included
dev_overlap = qml.device("default.qubit", wires=num_qubits + 1)

def hf_circuit():
    """Subcircuit preparing the HF state on the system qubits."""
    qml.BasisState(hf_state, wires=range(num_qubits))

def uccsd_circuit(params):
    """Subcircuit preparing the UCCSD state on the system qubits."""
    ansatz(params, wires=range(num_qubits))

@qml.qnode(dev_overlap)
def hadamard_test_overlap(params):
    """
    Estimate the overlap ⟨HF|Ψ⟩ using the Hadamard test.
    
    An ancilla qubit controls which state is prepared:
      |0⟩ → UCCSD state
      |1⟩ → HF state
    Interference on the ancilla encodes the real part of ⟨HF|Ψ⟩.
    """
    # Put ancilla in superposition
    qml.H(wires=ancilla_wire)

    # Controlled preparation of |Ψ⟩ and |HF⟩
    qml.ctrl(uccsd_circuit, control=ancilla_wire, control_values=0)(params)
    qml.ctrl(hf_circuit, control=ancilla_wire, control_values=1)()

    # Interference step
    qml.H(wires=ancilla_wire)

    # Measure ancilla probabilities
    return qml.probs(wires=ancilla_wire)

# Run the Hadamard test
probs = hadamard_test_overlap(params)

# Extract overlap: p(0) - p(1) gives Re⟨HF|Ψ⟩
overlap = probs[0] - probs[1]
print(f"⟨HF|Ψ⟩ = {overlap:.6f}")
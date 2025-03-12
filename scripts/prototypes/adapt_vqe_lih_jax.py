"""
Quantum Chemistry with Adaptive Circuits

Examples adapted from:
https://pennylane.ai/qml/demos/tutorial_adaptive_circuits


"""

import pennylane as qml
import numpy as np
import time
import optax  # Optimizer
from jax import numpy as jnp
from pennylane import qchem  # Quantum chemistry module
import jax
import pyscf



# -------------------------------
# 0. FCI Classical Calculation for LiH
# -------------------------------
conversion_factor = 1.8897259886  # value of 1 Angstrom in a.u
re = 1.5957 
mol = pyscf.M(
    atom = 'Li 0 0 0; H 0 0 1.5957',  # in Angstrom
    basis = 'sto3g',
    spin=0,
    charge=0
)
E_nuc = mol.energy_nuc()
myhf = mol.RHF().run()
cisolver = pyscf.fci.FCI(myhf)

# Perform CASSCF (Complete Active Space SCF) calculation
ncas = 5  # Number of active orbitals
nelecas = (1, 1)  # (n_alpha, n_beta) electrons → total = 2
mc = myhf.CASSCF(ncas, nelecas)
E_CASSCF = mc.kernel()[0]  # Get CASSCF energy
E_HF = myhf.kernel()
E_FCI = cisolver.kernel()[0]

print('E(HF) = %.12f' % E_HF)
print('E(FCI) = %.12f' % E_FCI)
print('E_CASSCF = %.12f' % E_CASSCF)



# -------------------------------
# 1. Define Molecular System for PennyLane lib.
# -------------------------------
symbols = ["Li", "H"]
geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, conversion_factor*re]])  # in atomic units !! 

# Define molecule and generate Hamiltonian
molecule = qchem.Molecule(symbols, geometry)
H, qubits = qchem.molecular_hamiltonian(molecule, active_electrons=2, active_orbitals=5)

# Get Hartree-Fock (HF) reference state
active_electrons=2
hf_state = qchem.hf_state(active_electrons, qubits)

# -------------------------------
# 2. Generate Excitation Operators
# -------------------------------
singles, doubles = qchem.excitations(active_electrons, qubits)
print(f"Total number of excitations = {len(singles) + len(doubles)}")

# Create excitation operators (initializing them with zero parameters)
single_excitation_ops = [qml.SingleExcitation(0.0, wires=exc) for exc in singles]
double_excitation_ops = [qml.DoubleExcitation(0.0, wires=exc) for exc in doubles]

# Operator pool: Start with double excitations, then add singles
operator_pool = doubles + singles  # Store only the wire indices
print(f'operator_pool: {operator_pool}')

# -------------------------------
# 3. Define Quantum Circuit
# -------------------------------
dev = qml.device("lightning.qubit", wires=qubits)  # Use PennyLane's fast simulator

@qml.qnode(dev)
def vqe_circuit(params, excitations):
    """Quantum circuit that applies selected excitations to the HF state."""
    qml.BasisState(np.array(hf_state), wires = range(qubits))  # Initialize HF state

    for i, exc in enumerate(excitations):
        if len(exc) == 4:
            qml.DoubleExcitation(params[i], wires=exc)
        else:
            qml.SingleExcitation(params[i], wires=exc)

    return qml.expval(H)  # Measure expectation value of Hamiltonian!

# -------------------------------
# 4. Compute Gradients (Adaptive Selection)
# -------------------------------
# Function assignments for cost function and computation of gradients.
# Note that cost_fn is simply vqe_circuit wrapped inside a PennyLane QNode.
# It requires also two arguments: params and excitations.
cost_fn = qml.QNode(vqe_circuit, dev, interface="autograd")
compute_gradient = qml.grad(cost_fn, argnum = 0) # grad is intended to be used with the Autograd interface only.

# Initialize parameters to zero (for double excitations only)
# Note that qml.grad() differentiates cost_fn only with respect to the first argument (params).
# The second argument (excitations) is not differentiated, but it still needs to be provided 
# because cost_fn depends on it.
params = np.zeros(len(operator_pool))
grads = compute_gradient(params, excitations = operator_pool) # params, excitations are the argument of cost_fn

# Select most relevant double excitations based on gradient magnitude
selected_excitations = [operator_pool[i] for i in range(len(operator_pool)) if abs(grads[i]) > 1.0e-5]
print(f'selected_excitations: {selected_excitations}')
params_doubles = np.zeros(len(selected_excitations))

# -------------------------------
# 5. Optimization Setup
# -------------------------------
opt = optax.sgd(learning_rate=0.5)
opt_state = opt.init(jnp.array(params_doubles))  # Convert to JAX array

# -------------------------------
# 6. Optimization Loop (Adapt-VQE)
# -------------------------------
tick = time.time()
num_iterations = 10
for step in range(num_iterations):
    start_time = time.time()

    # Compute gradients for selected excitations
    grads_np = compute_gradient(np.array(params_doubles), excitations = selected_excitations)

    # Update parameters using stochastic gradient descent
    # Optax (which is built on top of JAX) expects JAX arrays 
    # Note that opt_state is the updated optimizer state (SGD may track momentum, learning rate scheduling, etc.).
    grads_jax = jnp.array(grads_np)  # Convert to JAX array for optax
    updates, opt_state = opt.update(grads_jax, opt_state)
    params_doubles = np.array(optax.apply_updates(jnp.array(params_doubles), updates))

    # Compute new energy estimate
    energy = cost_fn(params_doubles, excitations = selected_excitations)
    
    end_time = time.time()
    print(f"Iteration {step+1}: Energy = {energy:.8f} Ha, Time = {end_time - start_time:.2f} s")

tack = time.time()
# -------------------------------
# 7. Compare with True Ground State Energy
# -------------------------------
print("\nComparison with reference ground-state energy of LiH:")
#print(f'Exact ground-state energy: {E_FCI} Ha')
print(f'hf_error = {abs(E_HF - E_FCI)}')
print(f'avqe_error = {abs(energy - E_FCI)}')
print(f'wall_time = {tack-tick} s')



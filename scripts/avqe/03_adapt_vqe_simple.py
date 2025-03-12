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
conversion_factor = 1.8897259886  # value of 1 Angstrom in a.u.
re = 1.5957 
mol = pyscf.M(
    atom='Li 0 0 0; H 0 0 1.5957',  # in Angstrom
    basis='sto3g',
    spin=0,
    charge=0
)
E_nuc = mol.energy_nuc()
myhf = mol.RHF().run()
cisolver = pyscf.fci.FCI(myhf)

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
geometry = np.array([[0.0, 0.0, 0.0],
                     [0.0, 0.0, conversion_factor * re]])  # in atomic units
molecule = qchem.Molecule(symbols, geometry)
H, qubits = qchem.molecular_hamiltonian(molecule, active_electrons=2, active_orbitals=5)

active_electrons = 2
hf_state = qchem.hf_state(active_electrons, qubits)




# -------------------------------
# 2. Generate Excitation Operators
# -------------------------------
singles, doubles = qchem.excitations(active_electrons, qubits)
print(f"Total number of excitations = {len(singles) + len(doubles)}")

# Convert excitation lists to tuples (hashable)
single_excitation_ops = [qml.SingleExcitation(0.0, wires=tuple(exc)) for exc in singles]
double_excitation_ops = [qml.DoubleExcitation(0.0, wires=tuple(exc)) for exc in doubles]

# Create a pool of excitations as tuples
operator_pool = [tuple(op) for op in doubles + singles]
print(f'operator_pool: {operator_pool}')



# -------------------------------
# 3. Define Quantum Circuit
# -------------------------------
dev = qml.device("lightning.qubit", wires=qubits)  # Use PennyLane's fast simulator

@qml.qnode(dev)
def vqe_circuit(params, excitations):
    """Quantum circuit that applies selected excitations to the HF state."""
    qml.BasisState(np.array(hf_state), wires=range(qubits))
    for i, exc in enumerate(excitations):
        if len(exc) == 4:
            qml.DoubleExcitation(params[i], wires=exc)
        elif len(exc) == 2:
            qml.SingleExcitation(params[i], wires=exc)
        else:
            raise ValueError("Unexpected excitation operator length.")
    return qml.expval(H)




# -------------------------------
# 4. Cost Function and Gradient for the Ansatz
# -------------------------------
# Use Autograd interface for differentiation
cost_fn = qml.QNode(vqe_circuit, dev, interface="autograd")
compute_gradient = qml.grad(cost_fn, argnum=0)




# -------------------------------
# 5. Optimization Setup
# -------------------------------
selected_excitations = []    # Start with an empty list for selected excitations.
params_adapt = np.array([])  # Initialize parameters for the adaptive circuit as an empty list.
learning_rate = 0.1          # Experiment with learning rate
opt = optax.sgd(learning_rate = learning_rate)
opt_state = opt.init(jnp.array(params_adapt))
gradient_threshold = 3e-3




# -------------------------------
# 6. Main Optimization Loop for Adapt-VQE
# -------------------------------
num_iterations = 20
max_inner_steps = 50 
full_params = np.zeros(len(operator_pool)) 
full_pool_grad = compute_gradient(full_params, excitations=operator_pool)
print("Initial full pool gradients:", full_pool_grad)

for step in range(num_iterations):
    start_time = time.time()

    # Update the full pool gradient with the current ansatz parameters.
    # In a full adapt-VQE, you would re-optimize the ansatz fully and then compute the gradients
    # for the operators not yet included. Here, for simplicity, we compute on the full pool.
    full_pool_grad = compute_gradient(np.zeros(len(operator_pool)), excitations=operator_pool)
    # Select the operator with the largest gradient magnitude (from those not yet selected)
    gradients_abs = np.abs(full_pool_grad)
    candidate_indices = [i for i, op in enumerate(operator_pool) if op not in selected_excitations]

    
    # If no more candidates, break out.
    if not candidate_indices:
        print("All operators selected.")
        break

    idx = candidate_indices[np.argmax(gradients_abs[candidate_indices])]
    selected_operator = operator_pool[idx]

    # Check if the maximum gradient is below the threshold.
    if gradients_abs[idx] < gradient_threshold:
        print("Gradient threshold met; breaking out of the loop.")
        break

    # Add the newly selected operator.
    selected_excitations.append(selected_operator)
    print(f"Iteration {step+1}: Selected operator {selected_operator} with gradient {gradients_abs[idx]:.4f}")

    # Extend the ansatz parameters: retain existing optimized parameters and add a new parameter (initialized at 0).
    if params_adapt.size == 0:
        params_adapt = np.zeros(1)
    else:
        params_adapt = np.concatenate([params_adapt, np.zeros(1)])

    # Reinitialize optimizer state for the new parameter vector.
    opt_state = opt.init(jnp.array(params_adapt))

    # Inner optimization loop: optimize the ansatz parameters until convergence (or up to max_inner_steps)
    for inner_step in range(max_inner_steps):
        grads_inner = compute_gradient(np.array(params_adapt), excitations = selected_excitations)
        grads_jax = jnp.array(grads_inner)
        updates, opt_state = opt.update(grads_jax, opt_state)
        params_adapt = np.array(optax.apply_updates(jnp.array(params_adapt), updates))
        energy = cost_fn(params_adapt, excitations = selected_excitations)
        # Check if inner loop gradients are sufficiently small.
        if np.max(np.abs(qml.math.toarray(grads_inner))) < gradient_threshold:
            break

    energy = cost_fn(params_adapt, excitations=selected_excitations)
    end_time = time.time()

    print(f"Iteration {step+1}  |  Energy = {energy:.8f} Ha  |  Time = {end_time - start_time:.2f} s")

# -------------------------------
# 7. Compare with True Ground State Energy
# -------------------------------
print("\nComparison with reference ground-state energy of LiH:")
print(f"E_FCI) = {E_FCI:.12f} Ha")
print(f"Adapt-VQE error = {abs(energy - E_FCI):.12f} Ha")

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
    # Initialize HF state
    qml.BasisState(np.array(hf_state), wires=range(qubits))
    
    for i, exc in enumerate(excitations):
        # Use the length of the excitation tuple to decide between single and double excitation.
        if len(exc) == 4:
            qml.DoubleExcitation(params[i], wires=exc)
        elif len(exc) == 2:
            qml.SingleExcitation(params[i], wires=exc)
        else:
            raise ValueError("Unexpected excitation operator length.")
    
    return qml.expval(H)

# -------------------------------
# 4. Compute Gradients (Adaptive Selection)
# -------------------------------
cost_fn = qml.QNode(vqe_circuit, dev, interface="autograd")
compute_gradient = qml.grad(cost_fn, argnum=0)  # using Autograd interface

# Initialize parameters for the full pool (not used directly in adapt loop)
params = np.zeros(len(operator_pool))
grads = compute_gradient(params, excitations=operator_pool)

# -------------------------------
# 5. Optimization Setup
# -------------------------------
# Start with an empty list for selected excitations.
selected_excitations = []
# We initialize the parameters for the adaptive circuit with size 0.
params_adapt = np.zeros(0)
opt = optax.sgd(learning_rate=0.5)
opt_state = opt.init(jnp.array(params_adapt))

# -------------------------------
# 6. Main Optimization Loop (Adapt-VQE)
# -------------------------------
num_iterations = 20
gradient = 10
for step in range(num_iterations):
    start_time = time.time()
    
    if gradient < 3e-3: break

    
    # Select the operator with the largest gradient magnitude from the full pool.
    idx = np.argmax(np.abs(grads))
    selected_operator = operator_pool[idx]
    # Avoid re-selecting the same operator.
    #if selected_operator not in selected_excitations:
    #    selected_excitations.append(selected_operator)

    selected_excitations.append(selected_operator)

    # Reinitialize the adaptive parameters to match the number of selected excitations.
    params_adapt = np.zeros(len(selected_excitations))
    
    # Compute the gradient for the adaptive circuit.
    grads_np = compute_gradient(np.array(params_adapt), excitations = selected_excitations)

    gradient = max(abs(qml.math.toarray(grads_np)))

    grads_jax = jnp.array(grads_np)
    updates, opt_state = opt.update(grads_jax, opt_state)
    params_adapt = np.array(optax.apply_updates(jnp.array(params_adapt), updates))
    
    energy = cost_fn(params_adapt, excitations=selected_excitations)

    grads = grads_np
    end_time = time.time()
    
    print(f"Iteration {step+1}  |  Gradient = {gradient:.4f}  |  Energy = {energy:.8f} Ha  |  Time = {end_time - start_time:.2f} s")

    


    #print("n = {:},  E = {:.8f} H, Largest Gradient = {:.4f}".format(ite, energy, gradient))

# -------------------------------
# 7. Compare with True Ground State Energy
# -------------------------------
print("\nComparison with reference ground-state energy of LiH:")
print(f"Exact ground-state energy (FCI): {E_FCI:.12f} Ha")
print(f"HF error = {abs(E_HF - E_FCI):.12f} Ha")
print(f"Adapt-VQE error = {abs(energy - E_FCI):.12f} Ha")

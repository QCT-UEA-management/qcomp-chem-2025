'''

Solution of exrcise 2.1
TODO
1. Use the workflow provided above to compute the Adapt-VQE Pennylane implementation for LiH. Follow previous notebooks to set proper number of active electrons and active orbitals. 
2. Reduce computation time from the previous code by changing to the GPU backend simulator. 
3. Add optimization in the computation of the expectation values. 
'''

import pennylane as qml
import numpy as np
import time
from pennylane import qchem
from adaptive_optimizer import AdaptiveOptimizer   # our canonical ADAPT-VQE optimizer
import pyscf


'''
Classical reference with PySCF
------------------------------
Before running any quantum algorithm, it is useful to compute classical
reference energies for comparison. Here we use PySCF to calculate:
  - the Hartree–Fock (HF) energy, a mean-field approximation
  - the Full Configuration Interaction (FCI) energy, which is exact within
    the chosen basis set
These serve as reference points: HF is the starting guess, and FCI is the
target we want to approach with ADAPT-VQE.
'''
mol = pyscf.M(
    atom = 'Li 0 0 0; H 0 0 1.5957',  # Li–H bond length = 1.5957 Å
    basis = 'sto3g',
    verbose = 0
)
E_nuc = mol.energy_nuc()
myhf = mol.RHF().run()
cisolver = pyscf.fci.FCI(myhf)
E_HF = myhf.kernel()
E_FCI = cisolver.kernel()[0]


'''
Define the molecule for PennyLane QChem
---------------------------------------
PennyLane needs the molecular structure to build a qubit Hamiltonian.
We define the geometry, select an active space (subset of electrons/orbitals),
and map the molecular Hamiltonian to qubits.
'''
symbols = ["Li", "H"]
geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.5957]])
molecule = qchem.Molecule(symbols, geometry, unit="angstrom")

# Active space: here we keep 2 electrons in 5 orbitals.
# This reduces the size of the Hilbert space while retaining the important physics.
active_electrons = 2
active_orbitals = 5

H, num_qubits = qchem.molecular_hamiltonian(
    molecule,
    active_electrons=active_electrons,
    active_orbitals=active_orbitals
)


# Set the optimization of measurements by grouping the permutation terms of H.
coeffs, ops = H.terms()
H = qml.Hamiltonian(coeffs, ops, grouping_type="qwc")

'''
Hartree–Fock state and excitation pool
--------------------------------------
To start ADAPT-VQE we need two ingredients:
  1. The reference Hartree–Fock state |HF⟩
  2. An operator pool containing all single and double excitations

Important detail: qchem.hf_state and qchem.excitations expect the number of
spin orbitals (2 × spatial orbitals). Hence we pass 2*active_orbitals.
'''
hf_state = qchem.hf_state(electrons=active_electrons, orbitals=2*active_orbitals)
singles, doubles = qchem.excitations(electrons=active_electrons, orbitals=2*active_orbitals)

# Convert excitation indices into PennyLane parametrized gates.
singles_excitations = [qml.SingleExcitation(0.0, x) for x in singles]
doubles_excitations = [qml.DoubleExcitation(0.0, x) for x in doubles]
operator_pool = doubles_excitations + singles_excitations


'''
Define the quantum circuit
--------------------------
The circuit is built adaptively: we start from the Hartree–Fock state and
iteratively add new excitation gates chosen by the optimizer.
At each step we measure the expectation value of the Hamiltonian ⟨H⟩.
Use a simulator with GPUs support 🚀
'''

''' 💡 Please, follow always the following pattern to use the lightning.gpu device! '''
import setup_gpu
setup_gpu.assign_gpu()
dev = qml.device("lightning.gpu", wires=num_qubits)


@qml.qnode(dev)
def circuit():
    # Initialize the HF state by applying X gates to occupied orbitals
    [qml.PauliX(i) for i in np.nonzero(hf_state)[0]]
    return qml.expval(H)

'''
Adaptive optimizer
------------------
PennyLane provides a greedy AdaptiveOptimizer (optimizes only the newly added
parameter). We also implemented a canonical AdaptiveOptimizer that re-optimizes
all parameters each time a new operator is added. Students can switch between
the two by commenting/uncommenting below.
'''
opt = qml.optimize.AdaptiveOptimizer(param_steps=2) 
# opt = AdaptiveOptimizer(param_steps=2)


'''
ADAPT-VQE optimization loop
---------------------------
The loop continues until the gradient norm falls below a threshold (convergence)
or the maximum number of iterations is reached.
At each iteration:
  1. The optimizer selects the operator with the largest gradient
  2. That operator is added to the circuit
  3. Circuit parameters are optimized
  4. Energy and gradient are logged
'''
energy = 0.0
gradient = 10.0
ite = 0
max_iteration = 20
start_time = time.time()

while gradient >= 3e-4 and ite < max_iteration:
    circuit, energy, gradient = opt.step_and_cost(circuit, operator_pool)

    print(f"[Iteration {ite+1}]")
    print(f"  Energy    : {energy:.6f}")
    print(f"  Gradient  : {gradient:.6f}")
    print(f"  ΔE        : {abs(energy - E_FCI):.6f}")  # difference from FCI
    print(f"  Elapsed   : {time.time() - start_time:.2f}s")
    #print(qml.draw(circuit, decimals=None)())       # show circuit diagram
    print("-" * 40)

    ite += 1

end_time = time.time()


'''
Final report
------------
After the optimization finishes, we report:
  - Number of iterations performed
  - Final energy and gradient
  - Total runtime
  - Comparison with FCI energy
Optionally, the circuit can be decomposed into a universal gate set (CNOT + rotations).
'''
# circuit = qml.transforms.decompose(circuit, gate_set={qml.CNOT, qml.RX, qml.RY, qml.RZ})
# print(qml.draw(circuit, decimals=None)())

print("n = {:},  E = {:.8f} H, Largest Gradient = {:.4f}".format(ite, energy, gradient))
print(f"time = {end_time - start_time} s")
print("E_AVQE = ", energy)
print("E_FCI  = ", E_FCI)
print("Error  :", abs(E_FCI - energy))
import numpy as np

class ConvergenceTracker:
    def __init__(self, tol=1e-6, patience=5):
        self.tol = tol
        self.patience = patience
        self.counter = 0

    def update(self, diff):
        if diff < self.tol:
            self.counter += 1
        else:
            self.counter = 0
        return self.counter >= self.patience
    

class ConvergenceCallback:
    def __init__(self, cost_fn, tol=1e-6, patience=5):
        self.cost_fn = cost_fn
        self.tol = tol
        self.patience = patience
        self.prev_energy = None
        self.counter = 0
        self.num_iterations = 0

    def __call__(self, xk):
        current_energy = self.cost_fn(xk)
        self.num_iterations += 1
        if self.prev_energy is not None:
            diff = abs(current_energy - self.prev_energy)
            if diff < self.tol:
                self.counter += 1
            else:
                self.counter = 0
            if self.counter >= self.patience:
                print(f"Converged: energy diff < {self.tol} for {self.patience} steps.")
                #raise StopIteration
        self.prev_energy = current_energy
    

def plot_energy_convergence(energy_values, E_FCI):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(6, 4))
    plt.plot(range(1, len(energy_values) + 1), energy_values, marker='o', linestyle='-', color='b', label='VQE Energy')
    chem_accuracy = 0.001
    plt.axhspan(E_FCI - chem_accuracy, E_FCI + chem_accuracy, color='darkgray', alpha=0.1, label='Chemical Accuracy')
    plt.xlabel("Iteration", fontsize=10)
    plt.ylabel("Energy (Hartree)", fontsize=10)
    plt.title("Energy Convergence in VQE Optimization", fontsize=11)
    plt.legend(fontsize=9)
    plt.tick_params(axis='both', labelsize=9)  # Reduce tick size here
    plt.tight_layout()
    plt.savefig("../images/01_vqe_h2.pdf", dpi=300, bbox_inches='tight')
    plt.close()



def format_statevector_ket(state, tol=1e-6):
    """
    Convert a statevector into a readable string in Dirac (ket) notation.
    
    Args:
        state (array-like): A quantum statevector (complex amplitudes).
        tol (float): Threshold below which amplitudes are considered zero.
        
    Returns:
        str: Human-readable representation in the form "a|000⟩ + b|101⟩ + ..."
    """
    num_qubits = int(np.log2(len(state)))
    terms = []

    for i, amp in enumerate(state):
        if np.abs(amp) > tol:
            # Format the binary basis state (e.g., 3 → '11' for 2 qubits)
            basis = format(i, f"0{num_qubits}b")
            
            # Format complex amplitudes nicely
            amp_str = ""
            if np.isclose(amp.imag, 0, atol=tol):
                amp_str = f"{amp.real:.3f}"
            elif np.isclose(amp.real, 0, atol=tol):
                amp_str = f"{amp.imag:.3f}j"
            else:
                amp_str = f"({amp.real:.3f}{amp.imag:+.3f}j)"

            terms.append(f"{amp_str}|{basis}⟩")

    return " + ".join(terms)
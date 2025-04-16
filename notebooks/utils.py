

class ConvergenceTracker:
    def __init__(self, tol, patience):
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

    def __call__(self, xk):
        current_energy = self.cost_fn(xk)
        if self.prev_energy is not None:
            diff = abs(current_energy - self.prev_energy)
            if diff < self.tol:
                self.counter += 1
            else:
                self.counter = 0
            if self.counter >= self.patience:
                print(f"Converged: energy diff < {self.tol} for {self.patience} steps.")
                raise StopIteration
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
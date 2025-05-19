from mpi4py import MPI
import pennylane as qml
from pennylane import numpy as np
from mitiq.zne.scaling import fold_global
from mitiq.zne.inference import RichardsonFactory

# Initialize MPI
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

local_start = MPI.Wtime()

# Setup
n_wires = 8
fcond = qml.noise.wires_in(range(n_wires))
noise = qml.noise.partial_wires(qml.PhaseDamping, 0.05)
noise_model = qml.NoiseModel({fcond: noise})
dev_ideal = qml.device("default.mixed", wires=n_wires)
dev_noisy = qml.add_noise(dev_ideal, noise_model=noise_model)

np.random.seed(1967)
n_layers = 3
template = qml.SimplifiedTwoDesign
weights_shape = template.shape(n_layers, n_wires)
w1, w2 = [2 * np.pi * np.random.random(s) for s in weights_shape]

# Build base circuit
base_circuit = qml.tape.QuantumTape(
    [
        template(w1, w2, wires=range(n_wires)),
        qml.adjoint(template(w1, w2, wires=range(n_wires))),
    ]
)

# Create folded circuits
scale_factors = [1, 2, 4, 8]
folded_circuits = [fold_global(base_circuit, scale_factor=s) for s in scale_factors]

# Split the folded circuits among MPI processes
chunk = len(scale_factors) // size
remainder = len(scale_factors) % size
start = rank * chunk + min(rank, remainder)
end = start + chunk + (1 if rank < remainder else 0)

local_folded = folded_circuits[start:end]
local_factors = scale_factors[start:end]

# Executor function
def executor(circuits, dev=dev_noisy):
    circuits = [circuits] if isinstance(circuits, qml.tape.QuantumTape) else circuits
    circuits_with_meas = [
        qml.tape.QuantumTape(c.operations, [qml.expval(qml.PauliZ(0))])
        for c in circuits
    ]
    return qml.execute(circuits_with_meas, dev, diff_method=None)

# Compute local results
local_results = executor(local_folded, dev=dev_noisy)

# Gather results on rank 0
all_results = comm.gather(local_results, root=0)
all_factors = comm.gather(local_factors, root=0)

# Perform ZNE extrapolation on master node
if rank == 0:
    # Flatten lists
    all_results = [item for sublist in all_results for item in sublist]
    all_factors = [item for sublist in all_factors for item in sublist]

    # Richardson extrapolation
    fac = RichardsonFactory(all_factors)
    for s, val in zip(all_factors, all_results):
        fac.push({"scale_factor": s}, val)
    zero_noise = fac.reduce()
    print(f"ZNE result: {zero_noise}")

    local_end = MPI.Wtime()
    print(f"Rank {rank} execution time: {local_end - local_start:.4f} seconds")

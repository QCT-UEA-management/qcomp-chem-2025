from qiskit import QuantumCircuit
from mqp.qiskit_provider import MQPProvider

# instantiate the MQP provider with your api token
provider = MQPProvider(token="eGUF8MvMrcGh6LHClPaqouOoDJqASw4wtt6kbwR647p7qT4rS1ulV8WQZtKhHoM9")
# get a list of all backends you have access to
all_backends = provider.backends()
# get a specific backend by its name
backend = provider.get_backend("AQT20")

# create a circuit
circuit = QuantumCircuit(2, 2)
circuit.z(0)
circuit.h(0)
circuit.z(0)
circuit.measure_all()


# create a job and get the results
# (currently one one circuit per job)
job = backend.run(circuit, shots=100)

# query the status of the job
# status = job.status()

# cancel the job
# job.cancel()

# get the result of the job
result = job.result()

# get the job's resulting counts
counts = result.get_counts()

print(result.data)
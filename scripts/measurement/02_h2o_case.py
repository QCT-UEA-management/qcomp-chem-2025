import functools
import warnings
import jax
from jax import numpy as jnp
import pennylane as qml

jax.config.update("jax_enable_x64", True)

from jax import random as random
key, scale = random.PRNGKey(0), jnp.pi



dataset = qml.data.load('qchem', molname="H2O")[0]
H, num_qubits = dataset.hamiltonian, len(dataset.hamiltonian.wires)

print("Required number of qubits:", num_qubits)
print("Number of Hamiltonian terms/required measurements:", len(H.terms()[0]))

#print("\n", H)
obs = [
    qml.PauliX(0) @ qml.PauliY(1),
    qml.PauliX(0) @ qml.PauliZ(2)
]

dev = qml.device("default.qubit", wires=3)

@qml.qnode(dev, interface="jax")
def circuit1(weights):
    qml.StronglyEntanglingLayers(weights, wires=range(3))
    return qml.expval(obs[0])


@qml.qnode(dev, interface="jax")
def circuit2(weights):
    qml.StronglyEntanglingLayers(weights, wires=range(3))
    return qml.expval(obs[1])

param_shape = qml.templates.StronglyEntanglingLayers.shape(n_layers=3, n_wires=3)
key, scale = random.PRNGKey(192933), 0.1
weights = scale * random.normal(key, shape=param_shape)

print("Expectation value of XYI = ", circuit1(weights))
print("Expectation value of XIZ = ", circuit2(weights))


@qml.qnode(dev, interface="jax")
def circuit_qwc(weights):
    qml.StronglyEntanglingLayers(weights, wires=range(3))

    # rotate wire 0 into the shared eigenbasis
    qml.RY(-jnp.pi / 2, wires=0)

    # rotate wire 1 into the shared eigenbasis
    qml.RX(jnp.pi / 2, wires=1)

    # wire 2 does not require a rotation

    # measure probabilities in the computational basis
    return qml.probs(wires=range(3))


rotated_probs = circuit_qwc(weights)
print(rotated_probs)


eigenvalues_XYI = jnp.kron(jnp.kron(jnp.array([1, -1]), jnp.array([1, -1])), jnp.array([1, 1]))
eigenvalues_XIZ = jnp.kron(jnp.kron(jnp.array([1, -1]), jnp.array([1, 1])), jnp.array([1, -1]))

# Taking the linear combination of the eigenvalues and the probabilities
print("Expectation value of XYI = ", jnp.dot(eigenvalues_XYI, rotated_probs))
print("Expectation value of XIZ = ", jnp.dot(eigenvalues_XIZ, rotated_probs))

@qml.qnode(dev, interface="jax")
def circuit(weights):
    qml.StronglyEntanglingLayers(weights, wires=range(3))
    return [
        qml.expval(qml.PauliX(0) @ qml.PauliY(1)),
        qml.expval(qml.PauliX(0) @ qml.PauliZ(2))
    ]


print(circuit(weights))

rotations, new_obs = qml.pauli.diagonalize_qwc_pauli_words(obs)

print(rotations)
print(new_obs)


import networkx as nx
from matplotlib import pyplot as plt

terms = [
    qml.PauliZ(0),
    qml.PauliZ(0) @ qml.PauliZ(1),
    qml.PauliZ(0) @ qml.PauliZ(1) @ qml.PauliZ(2),
    qml.PauliZ(0) @ qml.PauliZ(1) @ qml.PauliZ(2) @ qml.PauliZ(3),
    qml.PauliX(2) @ qml.PauliX(3),
    qml.PauliY(0) @ qml.PauliX(2) @ qml.PauliX(3),
    qml.PauliY(0) @ qml.PauliY(1) @ qml.PauliX(2) @ qml.PauliX(3)
]

def format_pauli_word(term):
    """Convenience function that nicely formats a PennyLane
    tensor observable as a Pauli word"""
    if isinstance(term, qml.ops.Prod):
        return " ".join([format_pauli_word(t) for t in term])

    return f"{term.name[-1]}{term.wires.tolist()[0]}"

G = nx.Graph()

with warnings.catch_warnings():
    # Muting irrelevant warnings
    warnings.filterwarnings(
        "ignore",
        message="The behaviour of operator ",
        category=UserWarning,
    )

    # add the terms to the graph
    G.add_nodes_from(terms)

    # add QWC edges
    G.add_edges_from([
        [terms[0], terms[1]],  # Z0 <--> Z0 Z1
        [terms[0], terms[2]],  # Z0 <--> Z0 Z1 Z2
        [terms[0], terms[3]],  # Z0 <--> Z0 Z1 Z2 Z3
        [terms[1], terms[2]],  # Z0 Z1 <--> Z0 Z1 Z2
        [terms[2], terms[3]],  # Z0 Z1 Z2 <--> Z0 Z1 Z2 Z3
        [terms[1], terms[3]],  # Z0 Z1 <--> Z0 Z1 Z2 Z3
        [terms[0], terms[4]],  # Z0 <--> X2 X3
        [terms[1], terms[4]],  # Z0 Z1 <--> X2 X3
        [terms[4], terms[5]],  # X2 X3 <--> Y0 X2 X3
        [terms[4], terms[6]],  # X2 X3 <--> Y0 Y1 X2 X3
        [terms[5], terms[6]],  # Y0 X2 X3 <--> Y0 Y1 X2 X3
    ])

    plt.margins(x=0.1)
    coords = nx.spring_layout(G, seed=1)
    nx.draw(
        G,
        coords,
        labels={node: format_pauli_word(node) for node in terms},
        with_labels=True,
        node_size=500,
        font_size=8,
        node_color="#9eded1",
        edge_color="#c1c1c1",
    )

    ##############################################################################
    # We can now generate the complement graph (compare this to our handdrawn
    # version above!):

    C = nx.complement(G)
    coords = nx.spring_layout(C, seed=1)

    nx.draw(
        C,
        coords,
        labels={node: format_pauli_word(node) for node in terms},
        with_labels=True,
        node_size=500,
        font_size=8,
        node_color="#9eded1",
        edge_color="#c1c1c1"
    )

    ##############################################################################
    # Now that we have the complement graph, we can perform a greedy coloring to
    # determine the minimum number of QWC groups:

    groups = nx.coloring.greedy_color(C, strategy="largest_first")

    # plot the complement graph with the greedy colouring
    nx.draw(
        C,
        coords,
        labels={node: format_pauli_word(node) for node in terms},
        with_labels=True,
        node_size=500,
        font_size=8,
        node_color=[("#9eded1", "#aad4f0")[groups[node]] for node in C],
        edge_color="#c1c1c1"
    )


num_groups = len(set(groups.values()))
print("Minimum number of QWC groupings found:", num_groups)


for i in range(num_groups):
    print(f"\nGroup {i}:")

    for term, group_id in groups.items():
        if group_id == i:
            print(format_pauli_word(term))

obs_groupings = qml.pauli.group_observables(terms, grouping_type='qwc', method='rlf')

rotations, measurements = qml.pauli.diagonalize_qwc_groupings(obs_groupings)


dev = qml.device("lightning.qubit", wires=4)

@qml.qnode(dev, interface="jax")
def circuit(weights, group=None, **kwargs):
    qml.StronglyEntanglingLayers(weights, wires=range(4))
    return [qml.expval(o) for o in group]

param_shape = qml.templates.StronglyEntanglingLayers.shape(n_layers=3, n_wires=4)
key = random.PRNGKey(1)
weights = random.normal(key, shape=param_shape) * 0.1
result = [jnp.array(circuit(weights, group=g)) for g in obs_groupings]

print("Term expectation values:")
for group, expvals in enumerate(result):
    print(f"Group {group} expectation values:", expvals)

# Since all the coefficients of the Hamiltonian are unity,
# we can simply sum the expectation values.
print("<H> = ", jnp.sum(jnp.hstack(result)))


H = qml.Hamiltonian(coeffs=jnp.ones(len(terms)), observables=terms, grouping_type="qwc")
_, H_ops = H.terms()
@qml.qnode(dev, interface="jax")
def cost_fn(weights):
    qml.StronglyEntanglingLayers(weights, wires=range(4))
    return qml.expval(H)
print(cost_fn(weights))


dataset = qml.data.load('qchem', molname="H2O")[0]
H, num_qubits = dataset.hamiltonian, len(dataset.hamiltonian.wires)
print("Number of Hamiltonian terms/required measurements:", len(H_ops))

# grouping
groups = qml.pauli.group_observables(H_ops, grouping_type='qwc', method='rlf')
print("Number of required measurements after optimization:", len(groups))

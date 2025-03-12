
"""Adaptive optimizer"""
import copy

# pylint: disable= no-value-for-parameter, protected-access, not-callable
import pennylane as qml
from pennylane import numpy as pnp
from pennylane import transform
from pennylane.tape import QuantumScript, QuantumScriptBatch
from pennylane.typing import PostprocessingFn

"""
@transform
def my_append_gate(tape, params, gates):
    new_operations = []
    for i, g in enumerate(gates):
        g = copy.copy(g)
        # Replace the first parameter of the gate by the optimized one
        new_params = (params[i], *g.data[1:])
        g.data = new_params
        new_operations.append(g)
    new_tape = tape.copy(operations=tape.operations + new_operations)

    def null_postprocessing(results):
        return results[0]

    return [new_tape], null_postprocessing
"""

'''
@transform
def get_params(tape: QuantumScript) -> tuple[list, PostprocessingFn]:
    """Extract all gate parameters from the circuit."""
    params = []

    for op in tape.operations:
        if hasattr(op, "parameters") and op.parameters:  # ✅ Check if gate has parameters
            params.append(op.parameters)

    def postprocessing(results):  # Required transformation return format
        return params  # Ensures we return a PennyLane-compatible format

    return [tape], postprocessing
'''

@transform
def get_gates(tape: QuantumScript) -> tuple[list, PostprocessingFn]:
    """Extract all gate names and parameters from the circuit."""
    gates_and_params = []

    for op in tape.operations:
        if hasattr(op, "parameters") and op.parameters:  # ✅ Check if gate has parameters
            gates_and_params.append((op.name, op.parameters))  # Collect gate name and parameters

    def postprocessing(results):  # Required transformation return format
        return gates_and_params

    return [tape], postprocessing





@transform
def my_append_gate(tape: QuantumScript, params, gates) -> tuple[QuantumScriptBatch, PostprocessingFn]:
    """Append parametrized gates to an existing tape."""
    new_operations = []

    for i, g in enumerate(gates):
        g = copy.copy(g)
        new_params = (params[i], *g.data[1:])
        g.data = new_params
        new_operations.append(g)

    new_tape = tape.copy(operations=tape.operations + new_operations)

    def null_postprocessing(results):
        return results[0]  # pragma: no cover

    return [new_tape], null_postprocessing


class JaxAdaptiveOptimizer:

    def __init__(self, param_steps=10, stepsize=0.5):

        self.param_steps = param_steps

        self.stepsize = stepsize

    
    @staticmethod
    def _circuit(params, gates, initial_circuit):
        """ This will enlarge the circuit """

        final_circuit = my_append_gate(initial_circuit, params, gates)

        return final_circuit()
    
    
    

    def step_and_cost(self, circuit, operator_pool, drain_pool=False, params_zero=True):
        """Update the circuit with one step of the optimizer, return the corresponding
        objective function value prior to the step, and return the maximum gradient """

        cost = circuit()
        qnode = copy.copy(circuit)
        tape = qml.workflow.construct_tape(qnode)()

        if drain_pool:
            operator_pool = [
                gate
                for gate in operator_pool
                if all(
                    gate.name != operation.name or gate.wires != operation.wires
                    for operation in tape.operations
                )
            ]

        params = pnp.array([gate.parameters[0] for gate in operator_pool], requires_grad=True)

        qnode.func = self._circuit
        #qnode.func = self.circuit

        #my_qnode = copy.copy(circuit)
        #print("-------")
        #my_qnode = copy.copy(circuit)
        #my_params_qnode = get_params(my_qnode)  # Returns a QNode
        #my_params = [float(p) for sublist in my_params_qnode() for p in sublist]
        #print(f"Extracted Parameters: {my_params}")  # ✅ Now prints a clean Python list
        #my_qnode = copy.copy(circuit)
        #gates_params_qnode = get_gates(my_qnode)  # Returns a QNode
        #gates_and_params = gates_params_qnode()  # Execute QNode to get gate names and parameters
        #print("Extracted Gates and Parameters:")
        #for gate_name, param in gates_and_params:
        #    print(f"Gate: {gate_name}, Parameters: {[float(p) for p in param]}")  # ✅ Print gate and parameters

        grads = qml.grad(qnode)(params, gates=operator_pool, initial_circuit=circuit.func)

        selected_gates = [operator_pool[pnp.argmax(abs(grads))]]

        optimizer = qml.GradientDescentOptimizer(stepsize=self.stepsize)

        if params_zero:
            params = pnp.zeros(len(selected_gates))
        else:
            params = pnp.array([gate.parameters[0] for gate in selected_gates], requires_grad=True)


        qnode.func = my_append_gate(circuit.func, params, selected_gates)

        for j in range(self.param_steps):
            params, _ = optimizer.step_and_cost(qnode)
        

            #tape = qml.workflow.construct_tape(qnode)(params, gates = selected_gates, initial_circuit=circuit.func)  # Get the full quantum tape
            # Demonstrate that only one parameter is updated at a time. 
            #print(f"{j} ===================")
            #for op in tape.operations:
            #    if hasattr(op, "parameters") and op.parameters:  # ✅ Check if gate has parameters
            #        print(f"{op.name} - Parameters: {op.parameters}")
            #    else:
            #        print(f"{op.name} - No parameters (Non-parametric gate)")

            
        qnode.func = my_append_gate(circuit.func, params, selected_gates)

        return qnode, cost, max(abs(qml.math.toarray(grads)))
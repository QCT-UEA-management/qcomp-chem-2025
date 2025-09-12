# adapt_utils.py
import pennylane as qml
from pennylane import numpy as pnp

def gradient_screening(pool, current_excs, params, compute_gradient):
    """Compute |gradient| of the *new* parameter if we add each candidate excitation."""
    candidate_gradients = []
    for candidate in pool:
        # Try the ansatz with this candidate appended and a fresh zero parameter
        trial_excs = current_excs + [candidate]
        trial_params = pnp.concatenate([params, pnp.zeros(1, requires_grad=True)])
        grad_trial = compute_gradient(trial_params, excitations=trial_excs)
        candidate_gradients.append((candidate, abs(grad_trial[-1])))
    return candidate_gradients


def adapt_step(
    params,
    excitations,
    operator_pool,
    optimizer,           # e.g. qml.AdamOptimizer(...)
    cost_fn,             # callable: cost_fn(params, excitations)
    compute_gradient,    # callable: grads wrt params: compute_gradient(params, excitations=...)
    gradient_threshold=3e-3,
    max_inner_steps=50,
):
    """
    One ADAPT-VQE step:
      1) Screen pool, pick operator with largest gradient
      2) Append it (new param starts at 0)
      3) Re-optimize all params jointly with the given optimizer
    """
    converged = False
    energy = None

    # 1) Gradient screening
    # Exclude already-selected excitations from screening (cheap pruning)
    unused_pool = [op for op in operator_pool if op not in excitations]
    if not unused_pool:
        return True, params, excitations, energy, 0.0  # nothing left to add

    candidate_gradients = gradient_screening(unused_pool, excitations, params, compute_gradient)
    candidate, max_grad = max(candidate_gradients, key=lambda x: x[1])

    if max_grad < gradient_threshold:
        return True, params, excitations, energy, max_grad

    # 2) Append selected operator with a new zero param
    excitations = excitations + [candidate]
    params = pnp.concatenate([params, pnp.zeros(1, requires_grad=True)])

    # 3) Optimize all parameters together
    # Use energy-based early stopping + gradient threshold
    prev_E = pnp.inf
    for _ in range(max_inner_steps):
        params, energy = optimizer.step_and_cost(lambda p: cost_fn(p, excitations), params)
        grads_inner = compute_gradient(params, excitations=excitations)
        if pnp.max(pnp.abs(grads_inner)) < gradient_threshold:
            break
        if pnp.abs(energy - prev_E) < 1e-6:
            break
        prev_E = energy

    # Final energy after inner loop
    energy = cost_fn(params, excitations=excitations)
    return converged, params, excitations, energy, max_grad

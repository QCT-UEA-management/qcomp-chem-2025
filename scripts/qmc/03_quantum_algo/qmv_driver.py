
"""Notebooks outlining how to reproduce the results of Unbiasing fermionic 
quantum Monte Carlo with a quantum computer. Quantum Monte Carlo methods 
are a class of classical algorithms that can offer an efficient solution 
to the many-electron schroedinger equation but are plagued by the fermion 
sign problem. Typically, a constraint is introduced to overcome this problem 
at the cost of introducing an uncontrolled bias in the results. In this paper, 
it was shown that a quantum computer could be used to prepare complicated trial 
wavefunctions in order to unbias the classical results. """

from recirq.qcqmc.hamiltonian import PyscfHamiltonianParams, HamiltonianData

# Define an SCF Job

pyscf_params = PyscfHamiltonianParams(
    name="TEST_square_H4",
    n_orb=4,
    n_elec=4,
    geometry=(("H", (0, 0, 0)), ("H", (0, 0, 1.23)), ("H", (1.23, 0, 0)), ("H", (1.23, 0, 1.23))),
    basis="sto3g",
    multiplicity=1,
    charge=0,
    save_chkfile=True,
    overwrite_chk_file=True,
)
pyscf_hamiltonian = HamiltonianData.build_hamiltonian_from_pyscf(pyscf_params)
chk_path = pyscf_params.base_path.with_suffix(".chk")



# Build Perfect Pairing Wavefunction

import numpy as np
from recirq.qcqmc.trial_wf import (
    PerfectPairingPlusTrialWavefunctionParams,
    TrialWavefunctionData
)

pp_params = PerfectPairingPlusTrialWavefunctionParams(
    'pp_plus_test',
    hamiltonian_params=pyscf_params,
    heuristic_layers=tuple(),
    do_pp=True,
    restricted=False,
    initial_orbital_rotation=None,
    initial_two_body_qchem_amplitudes=np.asarray([0.3, 0.4]),
    do_optimization=True,
    use_fast_gradients=True
)

trial_wf = TrialWavefunctionData.build_pp_plus_trial_from_dependencies(
    pp_params, dependencies={pyscf_params: pyscf_hamiltonian}, do_print=True
)

print(f"Trial wavefunction energy: {trial_wf.ansatz_energy}")
print(f"Exact ground state energy: {trial_wf.fci_energy}")


# Next, we build an experiment which will combine the trial wavefunction circuit 
# with that required for shadow tomography. In this case the experiment 
# will be simulated using a statevector simulator.

from recirq.qcqmc.blueprint import BlueprintParamsTrialWf, BlueprintData
from recirq.qcqmc.experiment import SimulatedExperimentParams, ExperimentData

blueprint_params = BlueprintParamsTrialWf(
    name="blueprint_test_medium",
    trial_wf_params=pp_params,
    n_cliffords=100,
    qubit_partition=(tuple(qubit for qubit in pp_params.qubits_jordan_wigner_ordered),),
    seed=1,
)

blueprint = BlueprintData.build_blueprint_from_dependencies(blueprint_params, dependencies={pp_params: trial_wf})

simulated_experiment_params = SimulatedExperimentParams(
    name="test_1",
    blueprint_params=blueprint.params,
    noise_model_name="None",
    noise_model_params=(0,),
    n_samples_per_clifford=31,
    seed=1,
)
experiment = ExperimentData.build_experiment_from_dependencies(
    params=simulated_experiment_params, dependencies={blueprint.params: blueprint}
)

# The experimental output is post-processed to extract 
# the reconstructed trial wavefunction:

from typing import Dict
from recirq.qcqmc.data import Params, Data
from recirq.qcqmc.analysis import OverlapAnalysisData, OverlapAnalysisParams

analysis_params = OverlapAnalysisParams(
    "TEST_analysis", experiment_params=experiment.params, k_to_calculate=(1,)
)
all_dependencies: Dict[Params, Data] = {
    pyscf_params: pyscf_hamiltonian,
    pp_params: trial_wf,
    blueprint_params: blueprint,
    simulated_experiment_params: experiment,
}
analysis = OverlapAnalysisData.build_analysis_from_dependencies(
    analysis_params, dependencies=all_dependencies
)

# Finally, we save the wavefunction in a format that is acceptable for ipie.

from recirq.qcqmc.convert_to_ipie import save_wavefunction_for_ipie
ipie_data = save_wavefunction_for_ipie(
    hamiltonian_data=pyscf_hamiltonian, trial_wf_data=trial_wf, overlap_analysis_data=analysis, do_print=False
)
print(f"Reconstructed shadow wavefunction energy: {ipie_data.variational_energy}")
print(f"Ideal trial wavefunction energy: {trial_wf.ansatz_energy}")
print(f"FCI energy: {trial_wf.fci_energy}")



# Run AFQMC

from ipie.systems.generic import Generic
from ipie.utils.from_pyscf import generate_hamiltonian_from_chk

num_elec = (pyscf_params.n_elec // 2,) * 2
system = Generic(num_elec)
chk_path = pyscf_params.base_path.with_suffix(".chk")
ham = generate_hamiltonian_from_chk(str(chk_path))
assert ham.H1.shape == (2, pyscf_params.n_orb, pyscf_params.n_orb)
assert ham.chol.shape[0] == pyscf_params.n_orb * pyscf_params.n_orb


"""
Next, we need to build a trial wavefunction from quantum wavefunction. 
In practice, the quantum trial is expanded as a linear combination of 
(orthogonal) Slater Determinants. Within ipie, this style of trial wavefunction 
is defined as a ParticleHole trial wavefunction. 
"""

import h5py
from ipie.trial_wavefunction.particle_hole import ParticleHole
# Read quantum wavefunction from file. 
with h5py.File(ipie_data.path, 'r') as fh5:
    coeffs = fh5["coeffs_rotated"][:]
    occa = fh5["occa_rotated"][:]
    occb = fh5["occb_rotated"][:]
wfn = ParticleHole((coeffs, occa, occb), num_elec, pyscf_params.n_orb)
wfn.half_rotate(ham)

wfn.calculate_energy(system, ham)
print(f"Trial wavefunction variational energy in ipie: {wfn.energy.real}")
assert np.isclose(wfn.energy.real, ipie_data.variational_energy)

""" 
At this point, we are ready to run AFQMC. 
We need to build an AFQMC driver class which takes as input 
the factorized Hamiltonian and our ParticleHole trial wavefunction.
"""

from ipie.qmc.afqmc import AFQMC
qmc_driver = AFQMC.build(num_elec, ham, wfn, num_blocks=300, num_walkers=50, seed=7)

from recirq.qcqmc.config import OUTDIRS
import pathlib
ipie_path = pathlib.Path(pyscf_hamiltonian.params.path_prefix + OUTDIRS.DEFAULT_QMC_DIRECTORY)
if not ipie_path.is_dir():
    ipie_path.mkdir(parents=True)
qmc_driver.run(estimator_filename=f'{ipie_path}/estimates.h5')

from ipie.analysis.extraction import extract_observable
import matplotlib.pyplot as plt
data = extract_observable(qmc_driver.estimators.filename)
plt.plot(data.ETotal, marker='o', label="AFQMC", color="C0")
plt.axhline(-1.969512, label="Exact Result", color="C1")
plt.legend()
plt.xlabel("Block number")
plt.ylabel("Total Energy (Ha)")
plt.savefig("02_results_qmc.pdf", dpi=300, format="pdf")


from ipie.analysis.blocking import reblock_minimal 
reblock_minimal(qmc_driver.estimators.filename, start_block=20)




# Quantum Simulation of Fermions 


## Goals 

This training aims to equip students with the knowledge and 
practical skills necessary to apply quantum computing (QC) and 
high-performance computing (HPC) techniques to problems in 
chemistry and physics, with a special focus on quantum chemistry 
simulations and variational algorithms.


## Training Roadmap

#### Who are we? 
- LRZ and QCT in a nutshell

#### Quantum Computing
- Why Quantum Computing? Introduction to key concepts

#### Variational Quantum Algorithms (VQA)
- **VQA Introduction**
  - Theory (20 mins)
  - Brief hands-on example

- **Adaptive VQE (AVQE)**
  - Theory introduction (20 mins)
  - Detailed hands-on example with a simple 1D Hamiltonian

- **Execute AVQE on LRZ high-performance systems**

- **Benchmarking and optimization of AVQE on quantum simulators**

#### Measurement Optimization
- Introduction to measurement optimization
- Optimize and benchmark AVQE with measurement optimization techniques


## Software Tools

The primary software tools used in this training include 
the PennyLane library for variational quantum algorithms and Lightning-PennyLane for 
high-performance classical simulations.

## Package Installation 


### Pennylane and Lightning-GPU:

To install Lightning-GPU with NVIDIA CUDA support, 
using Python@3.11.0 the following packages need to be 
installed in a virtuan environment for the students.


```
pip install nvidia-cuda-runtime-cu12
pip install custatevec_cu12
pip install pennylane-lightning-gpu 
```


## Getting started

To make it easy for you to get started with GitLab, here's a list of recommended next steps.

Already a pro? Just edit this README.md and make it your own. Want to make it easy? [Use the template at the bottom](#editing-this-readme)!



## 📘 About This Training

This training has been prepared by **Mario Hernandez Vera** and **Tobias Bauer** from the **Quantum Computing and Technologies (QCT)** team at **Leibniz Supercomputing Centre (LRZ)**.

We welcome questions, feedback, and contributions. Feel free to reach out to us via email:

- 📧 Mario Hernandez Vera — [Mario.HernandezVera@lrz.de](mailto:Mario.HernandezVera@lrz.de)  
- 📧 Tobias Bauer — [Tobias.Bauer@lrz.de](mailto:Tobias.Bauer@lrz.de)



## License
For open source projects, say how it is licensed.






## References 


MPI

[1] https://mpi4py.readthedocs.io/en/stable/

Error mitigation:

[2] https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.119.180509

[3] https://journals.aps.org/prx/abstract/10.1103/PhysRevX.7.021050

[4] https://quantum-journal.org/papers/q-2022-08-11-774/


Active-Space reduction:

[5] https://arxiv.org/abs/2009.01872
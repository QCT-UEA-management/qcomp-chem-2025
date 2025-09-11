# Quantum Simulation of Fermions 


## Goals 

This training aims to equip students with the knowledge and 
practical skills necessary to apply quantum computing (QC) and 
high-performance computing (HPC) techniques to problems in 
chemistry and physics, with a special focus on quantum chemistry 
simulations and variational algorithms.


## Python environment

You can reproduce the environment used for this training in a Mac or QLM2 cluster.
We have used ```uv``` project manager.

For QLM2: 

```bash
uv venv --python python@3.11
source .venv/bin/activate
uv pip sync requirements_qlm.lock
```

For MAC

```bash
uv venv --python python@3.11
source .venv/bin/activate
uv pip sync requirements_mac.lock
```

If you are contributing and add a new package, please update the requirements:

```bash
uv pip freeze --python 3.11 > requirements_qlm.lock
```



## Training Roadmap




## 📘 About This Training

This training has been prepared by **Mario Hernandez Vera** and **Tobias Bauer** from the **Quantum Computing and Technologies (QCT)** team at **Leibniz Supercomputing Centre (LRZ)**.

We welcome questions, feedback, and contributions. Feel free to reach out to us via email:

- 📧 Mario Hernandez Vera — [Mario.HernandezVera@lrz.de](mailto:Mario.HernandezVera@lrz.de)  
- 📧 Tobias Bauer — [Tobias.Bauer@lrz.de](mailto:Tobias.Bauer@lrz.de)


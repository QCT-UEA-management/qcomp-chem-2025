#!/bin/bash

: '
--mca
MCA = Modular Component Architecture, OpenMPI’s way of configuring runtime parameters.
With --mca <param> <value>, you override a setting just for this run.

btl
BTL = Byte Transfer Layer = the low-level transport engines OpenMPI uses to send data between processes.
Common BTL modules include:

tcp (regular Ethernet / TCP sockets)

sm or vader (shared memory on the same node)

openib (InfiniBand / RDMA)

^openib
The ^ means “exclude this component”.
So btl ^openib tells OpenMPI:

"Use all available transports except the openib InfiniBand one."
'

/usr/local/lib64/openmpi/bin/mpirun --mca btl ^openib -n 4 python znm_mpi.py
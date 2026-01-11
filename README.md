### Report
This is the report for the hpcai lab, by Benjelloun Otman.

## Environment
The showcased environment is Acrobot. Inspiration for the code was taken from the tutorial provided by gymnasium for blackjack: [Gymnasium doc - Training an agent](https://gymnasium.farama.org/introduction/train_agent/).

## Implementation
Q-Learning with the epsilon-greedy strategy is used, where the continuous observation space is divided into discrete segments. I attempted to use SAC, but it proved daunting to install the required dependencies on the cluster, as all assume that the CPUs were AVX-enabled, and the cluster's are not for some reason, the only viable workaround would be recompiling from source without AVX, which frankly seemed more trouble than anything. Thus Q-Learning was chosen.

For the epsilon-greedy strategy, we choose a learning_rate (0.1 in this case), a discount_factor (0.9 in this case), we start epsilon at 1 with an epsilon_decay_rate of 0.0005 and an epsilon_min of 0.05. 

The continuous space is divided into 16ths, thus transforming it into a discrete problem.


The scripts can be run either to train the agent, or to dispolay the problem being solved graphically (this does not work on the cluster, as it is headless, but does on a machine with a display server). Each mode can be selected by uncommenting the corresponding line (and commenting the other) at the end of the python file concerned. The training mode produces a .pkl file to be used for the showcase mode.
The .pkl files are not included in this repository as they are too large. The scripts are in showcase mode by default.

I wish to note that the training takes significantly longer on the cluster than on my personal machine (Ryzen 7600x3D, 32Gb of ddr5 RAM). I do not know if it is due to me misusing the cluster or not.

## 2 nodes implementation
The 2 nodes implementation is done using the mpi2py package, where the issue becomes that of partially processing the Q-Table and preserving coherence. The Q-tables are synced every 10 episodes (sync_interval variable), this is done through an Allreduce call, where previously buffered data is synced up across all workers. This design is actually valid for any number of nodes.

Similarily, the best reward from all worker nodes is chosen and propagated using another Allreduce call.

This can be found in the parallel directory, and can be launched using `oarsub --project lab-2025-uga-mosig-hpcai -l host=1/core=2 "mpirun -np 2 python acrobot-distrib.py"`, or through interactive mode using -I, which was used for the performance test.

## Test performance
The performance tests were done using the time command, in the Grenoble region.

Running the model without parallelisation takes 11m6.27s (real), 10m51.493 (user), 0m7.713s (sys), whereas running the 2 nodes version takes 11m21.274s (real),  11m6.493s (user), 0m7.872 (sys). The difference seems to be negative, though very slight. This probably stems from the fact that the problem is not complex, and thus such an optimisation only adds overhead.

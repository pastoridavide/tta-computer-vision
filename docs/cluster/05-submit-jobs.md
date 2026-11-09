---
title: Submit Jobs
source: https://bocconi.sharepoint.com/sites/BocconiStudentsHPC/SitePages/Submit-Jobs.aspx
last_modified: 2026-10-13
retrieved: 2026-11-08
---

# Submit Jobs

A job is a unit of computation that a user submits through a job script. The [Slurm workload manager](https://slurm.schedmd.com/overview.html) schedules and allocates resources on the cluster, reporting the job status. You can submit a Slurm job writing a script (e.g.: **slurm_script.sh**) and submitting it with the command **sbatch**:

```bash
sbatch slurm_script.sh
```

A template Slurm batch script is provided below:

```bash
#!/bin/bash

#SBATCH --job-name="slurm_template"
#SBATCH --account=<account_name>
#SBATCH --partition=<partition_name>
#SBATCH --output=out/%x_%j.out # %x stands for jobname and %j for jobid
#SBATCH --error=err/%x_%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=<name.surname>@studbocconi.it

echo -e "\nWho am I? Your username is $(whoami)"
sleep 5

echo -e "\nJob ${SLURM_JOB_ID} is allocated on compute node $(hostname)\n"
sleep 5
```

The first line is always the same and it is needed to specify the command interpreter: the Bash shell environment.

Then we provide the Slurm directives, that start with the keyword **#SBATCH** followed by the Slurm option that you want to set. The description of the Slurm options can be found in the manual page of **sbatch** (command: **man sbatch**) or searching the [Slurm online documentation](https://slurm.schedmd.com/documentation.html). Here we provide a short description of the options used in the template above, based on the documentation available in the manual page of **sbatch**:

- **--job-name=\<jobname\>** Specify a name for the job allocation
- **--account=\<account\>** Charge resources used by this job to specified account (your username is currently your default account)
- **--partition=\<partition_name\>** Request a specific partition for the resource allocation
- **--output=\<filename_pattern\>** Redirect standard output to the file name specified (default file name is **slurm-%j.out**, **%j** is the jobID)
- **--error=\<filename_pattern\>** Redirect standard error to the file name specified (default file name is **slurm-%j.err**, **%j** is the jobID)
- **--mail-type=\<type\>** Notify user by email when certain event types occur. **ALL** will notify the **BEGIN**, **END**, **FAIL** and other events of the job
- **--mail-user=\<user\>** User (may be a full email address) to receive email notification of state changes as defined by **--mail-type**

Finally we provide the commands to be executed on the allocated compute node(s), referencing the environment variable **${SLURM_JOB_ID}** that reports the **JobID**. You can find more information in the [Slurm online documentation](https://slurm.schedmd.com/documentation.html), that features a [Quick Start User Guide](https://slurm.schedmd.com/quickstart.html) as well.

## Useful SLURM directives

### PARTITIONS

Users can select a partition with the Slurm directive **#SBATCH --partition=\<partition_name\>** in their Slurm batch scripts.

If you do not specify a partition in your Slurm script, then you get an error on the Student HPC cluster.

You can check the partitions to specify in your script with the Slurm command **sinfo -s**: as a general rule, if you see a partition listed in the output of the command, it usually means that you have access to the partition. The command **scontrol show partition \<partition_name\>** will give additional details on restrictions based on Unix groups or accounts to access the partition (fields **AllowGroups** and **AllowAccounts**).

Here follows the list of partitions currently available on the system as reported by **sinfo -s** with a brief description of their purpose. Please note that a partition with a shorter time limit will contribute with a larger factor to the priority of the corresponding job.

| PARTITION NAME | TIME LIMIT ([D-]HH:MM:SS) | NODELIST | DESCRIPTION |
| --- | --- | --- | --- |
| stud | 1-00:10:00 | gnode[01-04] (Nvidia A100 GPUs) | Student partition (use --qos=stud) |

Please check the section Compute nodes of the [System Description](02-system-description.md) to get more details on the hardware of selected Slurm node names.

More details on the state of the nodes in the system can be retrieved using the command **sinfo -l**, which will return current reservations too.

### ALLOWED GROUPS, ACCOUNTS, QOS

You can check which groups, accounts and QOS are allowed to use selected partitions with the command below:

```
$ scontrol show partition <partition_name> | grep Allow

AllowGroups=grp_hpcclusterbocconiadmins,grp_hpcclusterstudentsbocconiusers AllowAccounts=ALL AllowQos=stud
```

The groups of your username can be viewed with the command **groups**; your default account is your username, that for students corresponds to the **Student ID** ("**matricola**").

### CPUS-PER-TASK

You can request multiple CPUs for a single task with:

```bash
#SBATCH --cpus-per-task=<num_cpus>
```

Please make sure that your program uses the allocated CPUs correctly and efficiently. Avoid both of the following situations:

- **Underuse**: requesting many CPUs for a sequential program that uses only one CPU
- **Oversubscription**: requesting N CPUs but launching more than N CPU-intensive processes or threads

Oversubscription can create a high load on the compute node and can make your own job, and possibly other jobs, run inefficiently.

Slurm provides the number of allocated CPUs through the environment variable: **$SLURM_CPUS_PER_TASK**.

Use this variable in your batch scripts instead of hard-coding the number of threads or workers.

**Example: one multithreaded program**

Use this pattern when the program itself uses multiple threads, for example OpenMP, MKL, OpenBLAS, NumPy, R, Julia, or similar threaded libraries:

```bash
#!/bin/bash
#SBATCH --job-name=multithread_job
#SBATCH --cpus-per-task=<num_cpus>
#SBATCH --mem=<memory>
#SBATCH --time=<time>

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

./multithread_program
```

**Example: program using worker processes**

Use this pattern when your program launches multiple worker processes, for example Python scripts using options such as **--workers**, **--n_jobs**, **--processes**, or similar:

```bash
#!/bin/bash
#SBATCH --job-name=multiple_workers_job
#SBATCH --cpus-per-task=<num_cpus>
#SBATCH --mem=<memory>
#SBATCH --time=<time>

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

python production_script.py --workers "${SLURM_CPUS_PER_TASK:-1}"
```

For example, if you submit a job with `#SBATCH --cpus-per-task=4` then you should normally run:

```bash
python my_script.py --workers "${SLURM_CPUS_PER_TASK}"
```

and not `python my_script.py --workers 10`, unless you also request 10 CPUs (`#SBATCH --cpus-per-task=10`).

As a rule of thumb, the number of CPU-intensive threads or workers should not exceed the number of CPUs requested from Slurm.

### MEMORY

The default value for memory per CPU is **DefMemPerCPU=8000** on the partitions, as shown by the command below:

```
$ scontrol show partition | grep Mem
DefMemPerCPU=8000 MaxMemPerNode=UNLIMITED
…
```

If you exceed the default, you get an error message by the Slurm scheduler, since the memory required cannot be allocated.

You can select a higher value in Megabyte (MB) in your Slurm batch script:

```bash
#SBATCH --mem-per-cpu=<value>   # amount of real memory per allocated CPU required by the job
```

or

```bash
#SBATCH --mem=<value>           # maximum amount of real memory per node required by the job
```

The maximum memory that you can request on a node is given by RealMemory, as shown below for the available nodes:

```
$ scontrol show nodes | grep Memory
RealMemory=500000 AllocMem=0 FreeMem=322895 Sockets=2 Boards=1
…
```

You can request a maximum of 500000 MB on GPU nodes **gnode[01-04]** (partition **stud**). Please optimize your code for memory usage and always request the memory that you really need, to avoid a waste of resources.

## Job submission using GPUs

In the following example, we use additional Slurm directives to allocate a GPU device:

- Select the partition featuring GPU nodes (currently **stud**, using **--qos=stud**)
- Optionally, you can choose to allocate a specific node (e.g.: **gnode02**) with the Slurm option **--nodelist**. Please note that your job might wait longer in the queue in order to get the selected node, if the node is fully allocated by other jobs in the system
- Finally, we select the number of GPU devices (**1**) using the Slurm option **--gpus**. An optional GPU type specification can be supplied: for example, **--gpus=4g.40gb:1** will look for compute nodes featuring the selected devices. You can check the device type of a GPU compute node by inspecting the field **Gres** in the output of the command **scontrol show node \<nodename\>** (e.g. **Gres=gpu:4g.40gb:4,gpu:3g.40gb:4** for **gnode02**)

```bash
#!/bin/bash
#SBATCH --job-name=gputest
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --nodelist=gnode01
#SBATCH --gpus=1
```

Please note that currently only **gnode02** and **gnode04** feature GPU device 0 configured with 7g.80gb:1(S:0), that allows the allocation of the whole device and the corresponding memory for computational workflows that require more GPU memory to complete:

```
Gres=gpu:7g.80gb:1(S:0),gpu:4g.40gb:3(S:0-1),gpu:3g.40gb:3(S:0-1)
```

In order to allocate that specific GPU device, you need to add the Slurm option **--gpus=7g.80gb:1** to your submission script or command line.

> **Nota (mia interpretazione):** i nomi `3g.40gb` / `4g.40gb` / `7g.80gb` indicano che le A100 sono divise in "fette" (MIG).
> Con `--gpus=1` probabilmente ottieni una fetta da circa 40 GB, non l'intera GPU da 80 GB. Per la GPU intera serve
> `--gpus=7g.80gb:1` (solo gnode02/gnode04). Puoi verificarlo dentro un job con `nvidia-smi`.

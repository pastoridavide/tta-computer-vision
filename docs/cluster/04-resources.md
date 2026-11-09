---
title: Resources
source: https://bocconi.sharepoint.com/sites/BocconiStudentsHPC/SitePages/Resources.aspx
last_modified: 2026-10-23
retrieved: 2026-11-08
---

# Resources

## User space in home directory

The home directory has a storage limit of **50 GB**. You can check your storage usage with the command **`lquota`**: please note that quota usage information is fetched from the BeeGFS server nodes periodically, therefore the displayed values might be slightly out of date.

## Compute resources

The compute resources dedicated to students in the Slurm partition **stud** can be visualised with the Slurm command **`sinfo`** on the system:

```
$ sinfo -sp stud

PARTITION AVAIL TIMELIMIT  NODES(A/I/O/T) NODELIST
stud      up    1-00:10:00 1/3/0/4        gnode[01-04]
```

The state of the compute nodes can be retrieved using the Slurm command **`scontrol`** as in the example below:

```
$ scontrol show nodes gnode[01-04] | grep State=

State=ALLOCATED ThreadsPerCore=1 TmpDisk=0 Weight=1 Owner=N/A MCS_label=N/A
State=IDLE ThreadsPerCore=1 TmpDisk=0 Weight=1 Owner=N/A MCS_label=N/A
State=IDLE ThreadsPerCore=1 TmpDisk=0 Weight=1 Owner=N/A MCS_label=N/A
State=MIXED ThreadsPerCore=1 TmpDisk=0 Weight=1 Owner=N/A MCS_label=N/A
```

The jobs scheduled on the partition **stud** can be viewed using the command **`squeue -p stud`**.

In order to check the jobs on a set of nodes, you can use the option **`-w`** of the command **`squeue`** (e.g. `squeue -w gnode[01-02]`).

## Resources limit

The Slurm [Quality of Service (QOS)](https://slurm.schedmd.com/qos.html) is a set of rules and limits that govern how your jobs are scheduled. The QOS will affect the job in three key ways: scheduling priority, preemption, and resource limits. The student QOS is named **stud** and needs to be specified at job submission using the **`--qos=stud`** option to the `sbatch`, `salloc`, and `srun` commands.

The main limitations per user with the student QOS **stud** are currently set on the maximum number of CPUs (**12**) and GPUs (**2**) that can be allocated, the jobs running (**2**) and submitted (**4**).

> **Nota:** la pagina [Best Practices](07-best-practices.md) (più vecchia) riporta limiti diversi (8 CPU, 1 job in esecuzione, 2 in coda).
> Per vedere i limiti attuali sul cluster: `sacctmgr show qos stud format=Name,Flags,MaxTRESPU,MaxJobsPU,MaxSubmitPU`

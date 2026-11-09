---
title: Best Practices
source: https://bocconi.sharepoint.com/sites/BocconiStudentsHPC/SitePages/Cancelling-Jobs.aspx
last_modified: 2026-09-29
retrieved: 2026-11-08
---

# Best Practices

Best Practices for Efficient Job Scheduling and Data Management in HPC Systems.

## Best Practices for Efficient Job Scheduling

The Bocconi HPC Cluster is a shared resource used by many students simultaneously. Following the recommendations below helps Slurm schedule jobs more efficiently, reduces queue waiting times, and improves overall cluster utilization.

### 1. Request Realistic Wall-Clock Time

Estimate the job duration as accurately as possible using previous executions, test runs, or benchmarking and set the `--time` parameter close to the actual runtime required.

Before launching a large production workload, test the application on a smaller dataset or with a reduced number of iterations. This helps estimate runtime and resource consumption more accurately.

Excessively large time requests:
- Reduce scheduling opportunities
- May increase queue waiting times
- Make it more difficult for Slurm to backfill jobs efficiently

A job that normally runs for 45 minutes should not request 24 hours.

### 2. Request Only the Resources You Need

Request CPUs, memory, and GPUs carefully:
- Use only the number of CPU cores actually used by the application
- Request only the memory required by the workload
- Request GPU devices only when the application can effectively utilize them

Overestimating resource requirements:
- Reduces the number of jobs that can run simultaneously
- Increases resource fragmentation
- May increase queue waiting times
- Can make it more difficult for Slurm to place your job on available resources

Monitor completed jobs and adjust future submissions accordingly.

### 3. Split Workloads Whenever Possible

Prefer multiple smaller jobs over a single very long job:
- Break large parameter sweeps or simulations into independent tasks whenever feasible
- Smaller jobs are generally scheduled more quickly and fit more easily into available resources
- Shorter jobs also benefit more from Slurm's backfill scheduling capabilities

### 4. Use Job Arrays Responsibly

Use Slurm job arrays when running many similar jobs, but be considerate with the number of array tasks.

Job arrays are generally more efficient than submitting large numbers of individual jobs and simplify job management.

When appropriate, limit the number of concurrently running tasks. For instance the directive `#SBATCH --array=0-10%3` limits the number of simultaneously running tasks from the array to 3.

For large workloads:
- Use job arrays rather than many individual submissions
- Limit concurrent tasks using the `%` modifier
- Consider job dependencies to create structured workflows

### 5. Implement Checkpointing

Where supported by the application, use checkpointing to save progress periodically.

Checkpointing:
- Allows long computations to be split into multiple shorter jobs
- Provides protection against unexpected interruptions
- Improves scheduling flexibility

### 6. Understand Scheduling Priority

Requesting realistic resources can improve scheduling opportunities. However, job priority is also influenced by Slurm's fair-share scheduling policy, which ensures equitable access to cluster resources among all users and research groups.

As a result:
- Short jobs often start sooner
- Accurate resource requests improve scheduling efficiency
- No job is guaranteed immediate execution

### 7. Understand the Default Quality of Service (QOS) Limits

To ensure fair access to cluster resources, the default Slurm Quality of Service imposes per-user limits.

The current limits for the stud QOS can be displayed using the following command:

```
$ sacctmgr show qos stud format=Name,Flags,MaxTRESPU,MaxJobsPU,MaxSubmitPU

QOS Name Flags       MaxTRESPU MaxJobsPU MaxSubmitPU
stud     DenyOnLimit cpu=8     1         2
```

The stud QOS currently limits each student to:
- A maximum of 1 running job (MaxJobsPU=1)
- A maximum of 2 jobs submitted to the scheduler (MaxSubmitPU=2)
- A maximum of 8 allocated CPUs (cpu=8)

These limits are designed to ensure fair resource sharing across the students community.

> **Nota:** la pagina [Resources](04-resources.md), aggiornata più di recente, riporta limiti più alti
> (12 CPU, 2 GPU, 2 job in esecuzione, 4 in coda). Usa il comando `sacctmgr` qui sopra per vedere quelli attuali.

### 8. Avoid Excessive Job Submission

Slurm is designed to manage a large workload, but the scheduler itself is a shared resource.

Please:
- Avoid submitting hundreds or thousands of jobs simultaneously
- Avoid repeatedly executing commands such as `squeue`, `sacct`, or `scontrol` in tight loops
- Use job arrays and dependencies instead of large bursts of independent jobs

Excessive scheduler activity can affect responsiveness for all users.

### 9. Use Interactive Allocations Responsibly

Interactive jobs with `salloc` or `srun` are intended for:
- Debugging
- Testing
- Exploratory analysis
- Software development

Request only the resources needed and terminate interactive sessions when they are no longer in use: interactive allocations consume compute resources just like batch jobs submitted with `sbatch`.

### 10. Use Login Nodes Appropriately

Login nodes are intended for:
- Editing files
- Compiling software
- Transferring data
- Preparing and monitoring jobs

Login nodes must not be used for:
- Computationally intensive workloads
- Memory-intensive data processing
- Long-running analyses
- Machine learning training
- Large-scale data processing

### 11. Submit Compute Workloads Through Slurm

All compute-intensive work must run on resources allocated by Slurm. Please always use:
- `sbatch` for batch jobs
- `srun` within `salloc` allocations
- Interactive allocations when interactive access to compute resources is required

Never start computationally intensive applications directly on the login nodes. Processes that consume significant CPU, GPU, or memory resources on login nodes negatively affect other users and may be terminated without warning by the HPC administrators.

### 12. Monitor and Optimize Your Jobs

Regularly review the resource utilization of completed jobs using the Slurm accounting tool (`sacct`). Check:
- Elapsed runtime versus requested runtime
- CPU utilization
- Memory consumption
- GPU utilization (where applicable)

Use this information to refine future resource requests and improve scheduling efficiency.

### 13. Be Considerate of the Shared Environment

The HPC cluster is a community resource. Accurate resource requests, efficient job design, responsible use of Slurm, and respectful sharing of resources help ensure fair access and optimal performance for all users. Efficient use of the cluster benefits both your own research and the entire Bocconi HPC community. Thank you for your kind cooperation!

## Best Practices for Efficient Data Management in HPC Systems

> **Nota:** al momento del download (2026-11-08) questa sezione sulla pagina originale era vuota.

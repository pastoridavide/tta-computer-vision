---
title: Manage Jobs
source: https://bocconi.sharepoint.com/sites/BocconiStudentsHPC/SitePages/Monitor-Jobs.aspx
last_modified: 2026-07-15
retrieved: 2026-11-08
---

# Manage Jobs

## Monitor Jobs

After submitting the job using the SLURM command **sbatch** you can check the status of your job in the queue by typing:

```bash
squeue -u <username>
```

More information are displayed using the option **-l**:

```
$ squeue -lu $USER
JOBID PARTITION NAME     USER     STATE   TIME TIME_LIMIT NODES NODELIST(REASON)
51455 stud      job_name username PENDING 0:00 12:00:00   1     (QOSMaxJobsPerUserLimit)
```

The status **PD** (**PENDING**) or **R** (**RUNNING**) are two of the most common [Slurm Job State Codes](https://slurm.schedmd.com/squeue.html) that you will see in the output of the command **squeue**. To get all the details about a specific job:

```bash
scontrol show job <jobID>
```

The jobID is displayed when you use the **squeue** command, this is an example of output you see:

```
$ squeue -u <username>
JOBID PARTITION NAME     USER     ST TIME       NODES NODELIST(REASON)
92125 stud      job_name username R  1-00:20:13 1     gnode03
```

In order to check the jobs in a specific partition, please use the option **-p** of the command **squeue** as in the example below:

```bash
squeue -p <partition>
```

The information on the nodes available in a partition can be visualized with the command:

```bash
scontrol show partition <partition>
```

## Cancel Jobs

The command **scancel** will cancel the job selected with the jobID: only the user owning the job and the administrator can cancel it.

```bash
scancel <jobID>
```

The jobID is displayed by the command **squeue**.

You can cancel **all your jobs in the queue** with the command below:

```bash
scancel -u $USER
```

The environment variable **$USER** contains the current username.

## Update Jobs

Some parameters of a **PENDING** job can be adjusted while the job is not yet **RUNNING**. In particular, you can change the time limit using the command:

```bash
scontrol update JobId=<jobid> TimeLimit=<time_limit>
```

that will update the time limit of the selected JobId.

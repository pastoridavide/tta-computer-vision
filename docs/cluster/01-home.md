---
title: Bocconi HPC for students
source: https://bocconi.sharepoint.com/sites/BocconiStudentsHPC/SitePages/Home.aspx
last_modified: 2026-09-29
retrieved: 2026-11-08
---

# Bocconi HPC for students

Bocconi University offers state-of-the-art **High Performance Computing (HPC)** resources to support cutting-edge research across all disciplines. These capabilities are available to students within the Bocconi University: the impatient can jump directly to [Submit Jobs](05-submit-jobs.md) to learn how to use the HPC Cluster to run computer simulations.

Our advanced compute cluster features:

- Four GPU-based compute nodes in the Slurm partition **stud**
- High-speed Infiniband network interconnection

Computations on the cluster are executed through a **batch system**. You **submit jobs to a scheduler,** which optimizes the availability of computer resources. The dedicated section provides **examples** of how to write a job script.

## Best Practices and Guidelines

To maintain system integrity and ensure fair usage for all researchers, we ask that you adhere to the following guidelines:

- Never run computational tasks on the login node
- Always use SLURM job submission to execute computations on the compute nodes
- Follow our recommended [Best Practices](07-best-practices.md) for efficient job scheduling and data management in HPC systems

You can start an interactive session on a compute node with:

```bash
srun --partition=stud --qos=stud --pty bash -l
```

without impacting the login node.

## Training and Support

We offer regular online tutorials throughout the year to help you make the most of our HPC resources. These sessions cover topics such as job submission, optimization techniques, and advanced computing strategies. Can't attend live? Recorded versions of all tutorials are available in our Help section for on-demand viewing.

By leveraging Bocconi's HPC resources and following these guidelines, you'll be well-equipped to accelerate your research and tackle complex computational challenges. For further assistance, please don't hesitate to contact our dedicated HPC support team.

## Don't have HPC access yet?

If you haven't already been granted access to the HPC cluster, you can request it by contacting **hpc@unibocconi.it**.

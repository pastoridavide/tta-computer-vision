---
title: System Description
source: https://bocconi.sharepoint.com/sites/BocconiStudentsHPC/SitePages/System-Description.aspx
last_modified: 2026-10-02
retrieved: 2026-11-08
---

# System Description

The system consists of 4 compute nodes and one login (frontend) node dedicated to student access.

The Operating System is [Red Hat Enterprise Linux release 9.6 (Plow)](https://docs.redhat.com/en/documentation/red_hat_enterprise_linux/9/html/9.6_release_notes/index), the workload manager (scheduler) is [Slurm](https://slurm.schedmd.com/documentation.html).

## Compute nodes

**2 × Dell PowerEdge R750XA**
- 2 × Intel Xeon 6326 (16 cores each)
- 1024 GB DDR4-3200 RAM
- 4 × NVIDIA A100 GPUs (80 GB memory each)
- **Slurm node names:** `gnode01`, `gnode03` (partition `stud` dedicated to student access)

**2 × Dell PowerEdge R750XA**
- 2 × Intel Xeon 5317 (12 cores each)
- 512 GB DDR4-3200 RAM
- 4 × NVIDIA A100 GPUs (80 GB memory each)
- **Slurm node names:** `gnode02`, `gnode04` (partition `stud` dedicated to student access)

## Frontend Nodes

- **Login node:** `slnode01`

## Network

- **Interconnect:** InfiniBand
- **Bandwidth:** 200 Gbps

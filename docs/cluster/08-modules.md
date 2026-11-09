---
title: Modules
source: https://bocconi.sharepoint.com/sites/BocconiStudentsHPC/SitePages/Modules.aspx
last_modified: 2026-07-15
retrieved: 2026-11-08
---

# Modules

## Environment Modules

The Environment Modules package is a tool that simplifies shell initialization and lets users easily modify their environment during the session with modulefiles. You can use the following commands to list and find the modules that you need to load.

```bash
module avail                 # List available modules
module load <module_name>    # Load a module in the current shell
module list                  # List loaded modules
module unload <module_name>  # Unload a module previously loaded in the current shell
module purge                 # Unload all modules in the current shell
```

For further information, please refer to the [online documentation](https://modules.readthedocs.io/en/latest/module.html).

## Miniconda3 module: conda environment

How to create a **conda** virtual environment:

```bash
module load miniconda3                                    # Load the miniconda3 module
conda create --name <envName> <desiredPackage>=<version> <otherDesiredPackage>=<version>   # Create an env
conda info --envs                                         # List available envs
conda activate <envName>                                  # Activate the env
conda deactivate                                          # Stop the env
```

**NOTE**: If you are a Mac user you need to set in your `.bashrc`:

```bash
export LC_CTYPE=""
```

The shell on MacOS might set this value, and then (if you have the option enabled in Terminal, or etc) your local instruction `export LC …` get exported to the remote system that you access via ssh.

### Creating a virtual env from a yml file

```bash
conda env create -f environment.yml
```

The command is described in the dedicated section of the [Conda online documentation](https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html).

## Python

```
$ module load miniconda3
$ conda create --name pydata numpy=1.26
$ conda info --envs
$ conda activate pydata
$ python
>>> import numpy
>>> numpy.pi
3.141592653589793
$ conda deactivate
```

The templates below assume that you have already created an environment called **pydata**, as described in the previous section and that you have created a Python script, that will be run by the Python interpreter in the batch job.

### Template Python script (pyhello.py)

```python
import numpy as np
print("numpy version is")
print(np.__version__)
```

### Template Slurm batch script

```bash
#!/bin/bash
#SBATCH --account=account_name
#SBATCH --partition=partition_name
#SBATCH --gpus=1
#SBATCH --job-name="test_conda_activate"
#SBATCH --time=00:01:00
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err

module load miniconda3
eval "$(conda shell.bash hook)"

rm -fr OUTpy
conda activate pydata

python --version
python pyhello.py > OUTpy

sleep 10
module purge
echo "This is the end"
```

The batch script above makes the following assumptions:
- You have already created the **pydata** environment
- You have the Python script file **pyhello.py** in the folder where you submit the batch script

Please adjust your account and partition in the batch script before submission.

> **Nota:** per gli studenti l'account è la matricola, la partizione è `stud` e serve anche `--qos=stud` (vedi [Submit Jobs](05-submit-jobs.md)).

## R

You can create an environment in a script as in the example below:

```bash
module load miniconda3
conda create --name <envName> <desiredPackage> <otherDesiredPackage>
```

Example:

```bash
conda create --name Renv r-base
```

You can specify a package version with `<desiredPackage>=<version>` and list the envs with the command `conda info --envs`.

Activate an environment:

```bash
conda activate <envName>
```

### Template R script (rhello.r)

```r
print("Hello World!")
```

### Template Slurm batch script

```bash
#!/bin/bash
#SBATCH --account=<your_username>
#SBATCH --partition=<partition_name>
#SBATCH --job-name="test_conda_activate"
#SBATCH --ntasks=1
#SBATCH --time=00:05:00
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err

module load miniconda3
eval "$(conda shell.bash hook)"

rm -f rhello.r OUTr
echo 'print("Hello World!")' > rhello.r

conda activate Renv
R --no-save < rhello.r > OUTr

echo "This is the end"
```

The batch script above makes the following assumptions:
- You have already created the Renv environment
- You have a R script file **rhello.r** in the folder where you submit the batch script

Please adjust your account and partition in the batch script before submission.

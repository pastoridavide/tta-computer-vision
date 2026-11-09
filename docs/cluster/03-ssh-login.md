---
title: SSH Login
source: https://bocconi.sharepoint.com/sites/BocconiStudentsHPC/SitePages/SSH-Login.aspx
last_modified: 2026-07-30
retrieved: 2026-11-08
---

# SSH Login

## Connecting to the system

After your account has been created on the system, you are ready to log in via SSH:

```bash
ssh <username>@slogin.hpc.unibocconi.it
```

There are two ways to access the cluster:

- **On campus:** If you are connected to the "bocconi-studenti" network, you can access the cluster directly.
- **Remotely:** If you are off campus, you will need to connect to the VPN first (see `GlobalProtect-Students-HowTo.pdf` in the project root).

In either case, you will need to open a terminal on your personal computer to establish the SSH connection.

## SSH Host Key

If you see an SSH warning related to the login node host key, it might be due to an update of the login nodes after a maintenance, and their SSH host keys have changed. In this case, the warning might be similar to the following one:

```
WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!
```

Please remove the old host-key entry from your local **known_hosts** file and reconnect to the login node with the commands below:

```bash
ssh-keygen -R slogin.hpc.unibocconi.it
ssh-keygen -R lsnode01-da.hpc.unibocconi.it
ssh <username>@lsogin.hpc.unibocconi.it
```

> **Nota:** `lsogin` è un refuso della pagina originale, va scritto `slogin`.

When reconnecting, SSH may ask you to confirm the new host key. The current fingerprints are:

```
ED25519 SHA256:RQisl4fcaLpgkQG/aDgnozu/WjfUWPo6tKs54z9X/5c
ECDSA   SHA256:hjV1+hYg6HZrACAMZhQzvL8GZmzYOq/sFOZH4AYBCXI
RSA     SHA256:bFFvNdsi1NW30BeIRbHr6HyfZmNbzCrrcUKBInz+Za4
```

Please do not disable SSH host-key checking. If you experience login problems, please contact the HPC team.

## Securely Copying Files Between Bocconi HPC student and Your PC

How to securely copy files between your Bocconi HPC student cluster account and your personal computer using the `scp` command.

### Bocconi HPC student to PC

To copy a file from your Bocconi HPC student cluster account to your personal computer, use the following command from your PC's terminal:

```bash
scp <username>@slogin.hpc.unibocconi.it:<absolutePATHtoFILE> .
```

Replace:
- `<username>` with your Bocconi HPC username.
- `<absolutePATHtoFILE>` with the complete path to the file on the cluster. You can find this path using the `realpath file_to_be_copied` command on the cluster.

`scp` requires two arguments:
- **Source file (or directory):** In this case, the source is the file on the cluster.
- **Destination:** The destination is represented by the single dot (`.`) at the end of the command.

### PC to Bocconi HPC student

To copy a file from your personal computer to your Bocconi HPC student cluster account, use the following command from your PC's terminal:

```bash
scp file_to_be_copied <username>@slogin.hpc.unibocconi.it:<absolutePATHtoDESTINATIONdirectory>
```

Replace:
- `file_to_be_copied` with the filename of the file on your PC.
- `<username>` with your Bocconi HPC username.
- `<absolutePATHtoDESTINATIONdirectory>` with the complete path to the destination directory on the cluster. You can find this path using the `pwd` command (which prints the working directory) on the cluster after navigating to the desired destination directory.

Once you enter the command and press enter, you'll see the filename followed by a progress percentage. The transfer is complete when the percentage reaches 100%.

**Note:** To copy an entire directory, add the `-r` flag after `scp`. The `-r` flag stands for "recursive".

## Password-less SSH using public-private key pairs

You may find convenient using a key pair instead of passwords, especially if you connect to the cluster regularly with SSH.

On your local pc, from your home directory list the content of the following directory:

```bash
ls .ssh/
```

If you have a file which ends with `.pub` you can move to the `scp` command below. If you don't have a file which ends with `.pub` you need to do:

```bash
cd .ssh
ssh-keygen
```

You will be asked to insert the name of the file, you can type `id_rsa`. You will be asked to enter a passphrase and you can also leave it empty for no passphrase.

Now you need to copy the file from your computer to the cluster:

```bash
scp id_rsa.pub <username>@slogin.unibocconi.it:/home/<YourHomeDirectory>/.ssh/authorized_keys
```

The file with your public key must be in the folder `.ssh` and must have the name `authorized_keys`.

> **Nota:** qui la pagina usa ancora il vecchio hostname `slogin.unibocconi.it`, quello giusto è `slogin.hpc.unibocconi.it`.
> In alternativa basta un solo comando: `ssh-copy-id <username>@slogin.hpc.unibocconi.it`.

## How to edit files on the cluster (3 ways)

0. You can use the **nano** editor as explained during the tutorial.
1. If you want to learn using a command line text editor (which is hard but might be very useful in the future) try to read here: [Master the Vi Text Editor - Linux Tutorial](https://ryanstutorials.net/linuxtutorial/vi.php).
2. You can also use the editor you want on your PC and then copy files with the `scp` command (see above). This would be the easiest option to follow.

## Documents

- `GlobalProtect-Students-HowTo.pdf` (VPN setup), also saved in the project root.

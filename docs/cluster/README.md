# Documentazione cluster HPC Bocconi (studenti)

Copia in Markdown di tutte le pagine del sito SharePoint
[Bocconi Students HPC](https://bocconi.sharepoint.com/sites/BocconiStudentsHPC/SitePages/Home.aspx),
scaricata il 2026-11-08. Il testo è quello originale (in inglese). Le note in italiano, in blocchi `> **Nota:**`,
sono aggiunte mie e segnalano refusi o informazioni in conflitto.

**Guida pratica in italiano:** [`../../CLUSTER.md`](../../CLUSTER.md). Si parte da lì; queste pagine servono come riferimento.

| # | Pagina | Contenuto |
|---|---|---|
| 01 | [Home](01-home.md) | panoramica, regole base, sessione interattiva con `srun`, richiesta accesso |
| 02 | [System Description](02-system-description.md) | hardware: 4 nodi con 4× A100 80 GB, login node |
| 03 | [SSH Login](03-ssh-login.md) | connessione `ssh`, impronte del server, `scp`, chiavi SSH, editor |
| 04 | [Resources](04-resources.md) | **quota home 50 GB** (`lquota`), `sinfo`, limiti QOS `stud` |
| 05 | [Submit Jobs](05-submit-jobs.md) | job script, partizione `stud`, `--qos=stud`, CPU, memoria, GPU |
| 06 | [Manage Jobs](06-manage-jobs.md) | `squeue`, `scontrol`, `scancel`, cambiare il time limit |
| 07 | [Best Practices](07-best-practices.md) | regole d'uso: tempi realistici, niente training sul login node, checkpointing |
| 08 | [Modules](08-modules.md) | `module load`, ambienti conda, template Python/R |
| 09 | [Help](09-help.md) | tutorial PDF, tutorial Linux, contatti |

Altri file nella root del progetto:
- `studentClusterTutorial.pdf`: appunti del tutorial (usa il vecchio hostname, vedi la nota in 09)
- `GlobalProtect-Students-HowTo.pdf`: installazione e uso della VPN

Ultima modifica delle pagine originali: luglio–ottobre 2026. Se qualcosa non torna, ricontrolla il sito.

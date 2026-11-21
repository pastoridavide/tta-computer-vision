# Registro dei job sul cluster

Un blocco per ogni job sottomesso (`sbatch`), dal più recente. Serve a sapere **cosa** è stato
lanciato, **perché**, **con quale codice e quali variabili**, e cosa è uscito.

## Come risalire a come girava un job

1. **Commit.** In cima a ogni `results/<job>_<id>.out` c'è la riga `commit:` (hash del codice usato
   dal job, preso con `git rev-parse` sul cluster al momento del lancio). Per vedere il codice di
   allora: `git show <hash>:drift-adapter/drift_adapter_runner.py`, oppure `git checkout <hash>`.
   Ricavarlo dalla data (`git log --before="<data>" -1`) funziona solo se sul cluster era stato
   fatto `git pull` subito prima: l'hash nel `.out` invece è certo.
2. **Argomenti.** La riga `args:` del `.out` (solo drift-adapter) contiene gli override passati a
   `sbatch` (vuota = tutti i valori di default).
3. **Config completa.** Ogni metodo stampa nel `.out` la config effettiva per dataset
   (`Running dataset configurations` seguito dal dict).
4. **Ambiente.** Nodo e GPU nell'header del `.out`; versioni dei pacchetti nella tabella "Cluster
   state" di `CLAUDE.md`.

## Formato standard dei risultati

- Ogni job produce **solo** `results/<metodo>_<jobID>.out` (header + risultati) e `.err`
  (barre di avanzamento, warning, errori). Uguale per TDA, DOTA e drift-adapter.
- **Cartelle.** I job scrivono in `results/` (`#SBATCH --output`). Quando sono finiti si spostano dal
  Mac con `git mv`: in `drift-adapter/calibration/imagenetc/<metodo>/calibration_output/` i job di
  `drift-adapter/calibration_jobs.txt` (da 773769; `baseline/` = i job clip/tda/dota; i log di Anna
  tengono il nome `tda_adaptive_<jobID>`),
  in `results/archive/` quelli precedenti (fino a 761780) con il loro `summary.csv`. **Mai spostare i
  file di un job ancora in corso**: il `git pull` sul cluster scollegherebbe il file su cui scrive.
  La cartella non cambia la tabella in cui finisce un job.
- `results/archive/summary.csv` (prima `results/summary.csv`) è il riepilogo dei job, **generato** dai `.out` con
  `python docs/results_report/collect_results.py` (pipeline locale sul Mac, fuori da git). Una riga per job × dataset (drift-adapter:
  job × dataset × metodo, metodo `drift-<m>`), colonne:
  `job_id, method, date, node, commit, args, dataset, accuracy, clip_same_stream,
  dota_same_stream, config, protocol, recovery`. Le colonne `*_same_stream` valgono solo per drift-adapter
  (i metodi `clip` e `dota` dello stesso job); `protocol` e `recovery` solo per drift-adapter. Non si modifica a mano: si rigenera.
- Dal 2026-11-20 `archive/summary.csv` contiene solo le run **precedenti alla calibrazione**. I job drift-adapter
  con righe `run record:` nel `.out` (runner dal commit 3420cac: i job di `drift-adapter/calibration_jobs.txt`
  e i successivi) finiscono, sempre via `collect_results.py`, in tre tabelle dettagliate in
  `docs/results_report/` (solo locali, fuori da git):
  - `runs.csv`: una riga per run (job × dataset × protocollo × seed × variante). Stream (seed, protocollo,
    `sample_sha256`, `stream_sha256`, immagini), parametri provati (`lam0`, `kappa`, `delta`, `momentum`,
    `memory`, `center` = valore di retention.yaml), `accuracy`, `recovery`, `per_round`, `stale_cache`,
    `trust_weight`, `c_fit_mean`, statistiche di retention (cache positiva/negativa), `seconds`,
    `ms_per_image`, `time_vs_clip`, config completa. Più clip/tda/dota **dello stesso stream**
    (`<b>_accuracy`, `<b>_recovery`, `delta_vs_<b>`), presi dallo stesso job se c'è, altrimenti da un
    altro: `<b>_job` dice quale, `<b>_same_node` se il nodo è lo stesso (tra nodi c'è rumore).
  - `runs_segments.csv`: una riga per run × segmento (corruzione@severità, round), con accuratezza e
    retention del segmento.
  - `runs_series.csv`: una riga per run × punto di `acc_series` (accuratezza per blocchi di immagini,
    `--acc-every`, default 500).
- Dopo `collect_results.py`, rigenerare anche la dashboard (`docs/results_report/`, solo locale):
  `python docs/results_report/build_results_report.py` → `results_dashboard.html/.pdf/.tex` e
  `results_catalog.csv`; l'HTML viene copiato in `drift-adapter/calibration/imagenetc/results_dashboard.html`,
  l'unica tabella dei risultati committata insieme a `archive/summary.csv`.
- Questo file (`JOBS.md`) si modifica solo dal Mac. Dal cluster si committano solo `.out`/`.err`
  (`git add results`), così non ci sono conflitti.

## Riepilogo

| Job ID | Data | Metodo | Commit | Variante | Dataset | Stato |
|---|---|---|---|---|---|---|
| 773760–778899 | 2026-11-18/20 | drift-adapter | 3420cac / 1067343 / 2652053 | calibrazione ImageNet-C (`calibration_jobs.txt`), 18 job su tre account | imagenetc | completata (vedi blocco) |
| 761780 | 2026-11-13 | drift-adapter | e1fffbc | `clip,dota,dota-decay`, single-domain | 10 CoOp/OOD | completato (gnode01) |
| 761779 | 2026-11-13 | drift-adapter | e1fffbc | `tda,fifo,decay,adaptive`, single-domain | 10 CoOp/OOD | completato (gnode01) |
| 760644 | 2026-11-13 | drift-adapter | 4e09ebd | famiglia DOTA, recurring ×3, 2000/dominio | imagenetc | completato (gnode01) |
| 760643 | 2026-11-13 | drift-adapter | 4e09ebd | famiglia DOTA, continual | imagenetc | completato (gnode04) |
| 760642 | 2026-11-13 | drift-adapter | 4e09ebd | tutti i 9 metodi, recurring ×3, 2000/dominio | cifar10c/cifar100c | completato (gnode01) |
| 760641 | 2026-11-13 | drift-adapter | 4e09ebd | tutti i 9 metodi, continual | cifar10c/cifar100c | completato (gnode01) |
| 755664 | 2026-11-11 | drift-adapter | a8449f3 | famiglia TDA, recurring ×3, 2000/dominio | 3 CTTA | completato (gnode04) |
| 755663 | 2026-11-11 | drift-adapter | a8449f3 | famiglia TDA, continual | 3 CTTA | completato (gnode01) |
| 749619 | 2026-11-09 | DOTA | c1cab9b | ufficiale | 4 | completato |
| 749583 | 2026-11-09 | TDA | c1cab9b | ufficiale | 4 | completato |
| 749477 | 2026-11-09 | TDA | 0a8da26 | ufficiale | 4 | fallito (`gdown` mancante) |

"4" = caltech101/dtd/eurosat/ucf101. "3 CTTA" = cifar10c/cifar100c/imagenetc (severità 5,
ordine CoTTA, 5000 immagini per dominio in continual). "10 CoOp/OOD" = i 4 + oxford_flowers/oxford_pets/fgvc/
food101/A/R (stanford_cars escluso: split mancante sul cluster). Famiglia TDA = `clip,tda,fifo,decay,adaptive,oracle`; famiglia DOTA =
`clip,dota,dota-decay,dota-oracle`; retention non tarata (`drift-adapter/configs/retention.yaml`:
decay λ₀=1e-3, adaptive λ₀=1e-4 κ=0.1 δ=0.05, dota-decay memoria 5000).

**Riproducibilità tra nodi.** Lo stesso metodo ricalcolato sullo **stesso nodo** coincide con il run
ufficiale; tra nodi diversi gli scarti arrivano a 0.4 e cambia perfino CLIP zero-shot: è
non-determinismo hardware/driver tra nodi, non il nostro codice (l'ipotesi fp16 vs fp32 era
sbagliata; verificato su job ora in `legacy`). Conseguenza: confrontare metodi
**solo sullo stesso job** (le colonne `*_same_stream`) o sullo stesso nodo; differenze < 0.5 tra
job diversi non sono significative. Un ambiente diverso (conda env / copia dei dati di un altro
account) sposta tutto di circa 1 pp anche sugli stessi stream: vedi la calibrazione qui sotto.

**Metodi rinominati (2026-11-17).** `decay` → `tda-decay`, `adaptive` → `tda-adaptive`; `fifo`,
`oracle` e `dota-oracle` tolti dalla pipeline. I `.out` dei job qui sotto restano invariati con i nomi
vecchi; `collect_results.py` scrive `drift-decay`/`drift-adaptive` come `drift-tda-decay`/`drift-tda-adaptive`
in `summary.csv`, mentre le righe `drift-fifo`/`drift-oracle`/`drift-dota-oracle` restano come storico.

---

## 773760–778899 — calibrazione ImageNet-C (`drift-adapter/calibration_jobs.txt`)

- **Comandi:** le righe di `drift-adapter/calibration_jobs.txt` (non i 30 job di `calibration_plan.py`):
  ImageNet-C, stream seed 0–4, 5000 immagini per segmento, continual (severità 5) e gradual
  `--gradual-steps 5` (1,3,5,3,1), un parametro per metodo con `--grid-mode oat`, job raggruppati per
  protocollo e seed, clip/tda/dota in job baseline separati sugli stessi stream. Tre account:
  Davide (tda-decay + baseline), Anna (tda-adaptive), Sara (dota-decay).
- **Log:** `drift-adapter/calibration/imagenetc/<metodo>/calibration_output/` (`tda-decay`, `tda-adaptive`,
  `dota-decay`, `baseline`); tabelle `docs/results_report/runs*.csv` (locali), dashboard
  `drift-adapter/calibration/imagenetc/results_dashboard.html`. I riepiloghi
  `CALIBRATION_SUMMARY.md` / `calibration_*.csv` delle cartelle sono delle colleghe (loro script, non nel repo).
- **Job:**

  | Job | Chi | Commit | Nodo | Protocollo | Seed | Metodi / griglia | Esito |
  |---|---|---|---|---|---|---|---|
  | 773769 | Davide | 3420cac | gnode04 | continual | 0–4 | tda-decay lam0 [1e-4…1e-2] | 25/25 |
  | 773771 | Davide | 3420cac | gnode02 | gradual | 0,1 | tda-decay | 10/10 |
  | 773774 | Davide | 3420cac | gnode04 | gradual | 2,3 | tda-decay | 10/10 |
  | 773770 | Davide | 3420cac | gnode04 | gradual | 4 | clip, tda, tda-decay | 7/7 |
  | 774724 | Davide | 3420cac | gnode02 | continual | 0–4 | baseline clip, tda, dota | 15/15 |
  | 775525 | Davide | 3420cac | gnode02 | gradual | 0–4 | baseline clip, tda, dota | 14/15 (manca dota seed 4: limite di tempo) |
  | 778899 | Davide | 2652053 | gnode02 | gradual | 4 | baseline clip, tda, dota | 3/3 (completa 775525) |
  | 774600 | Anna | 1067343 | gnode01 | continual | 0–4 | clip, tda, tda-adaptive delta [0.01…0.2] | 35/35 |
  | 773760 | Anna | 1067343 | gnode03 | gradual | 2,3 | tda-adaptive | 5/10 (RAM esaurita durante il seed 3) |
  | 775211, 775840 | Anna | 1067343 | ? | gradual | 3 | tda-adaptive, rilancio con `workers=0` | 1 + 4 |
  | 776616, 776617 | Anna | 1067343 | gnode01 | gradual | 0 / 1 | tda-adaptive, rilancio `workers=0` | 5 + 5 |
  | 778330 | Anna | 1067343 | gnode01 | gradual | 4 | tda-adaptive, loader "bounded" | 5/5 |
  | 775880 | Sara | 1067343 | gnode02 | continual | 0–4 | clip, tda, dota-decay memory [1000…20000] | 35/35 |
  | 775881 | Sara | 1067343 | gnode03 | gradual | 0,1 | dota-decay | 10/10 |
  | 775882 | Sara | 1067343 | gnode02 | gradual | 2,3 | dota-decay | 10/10 |
  | 775883 | Sara | 1067343 | gnode03 | gradual | 4 | dota-decay | 5/5 |

  I rilanci di Anna usano i suoi script (`cluster/calibration/tda-adaptive/`, sbatch dei rilanci non
  committati) e hanno header incompleti (775211 senza header, 775840 senza data/nodo). Sara cita anche
  dei tentativi falliti 775675–775678, senza log. Il codice in `drift-adapter/` è lo stesso nei tre commit.
- **Controlli:** `sample_sha256` / `stream_sha256` uguali per lo stesso (protocollo, seed) in tutti i job.
  Nel nostro ambiente CLIP/TDA coincidono tra job di Davide e Sara sullo stesso nodo. **L'ambiente di
  Anna** (suo conda env e sua copia dei dati) dà CLIP/TDA ≈ +0.9 pp sugli stessi stream e CLIP ≈ 4×
  più lento: i suoi numeri vanno confrontati solo tra loro (le colonne `delta_vs_*` di runs.csv per le
  sue run gradual usano le nostre baseline e non sono valide).
- **Risultati** (media dei 5 seed per protocollo, %; criterio = media dei due protocolli):

  | | continual | gradual | media |
  |---|---|---|---|
  | clip (774724 / 775525+778899) | 26.68 | 47.52 | 37.10 |
  | tda (idem) | 27.57 | 48.52 | 38.05 |
  | dota (idem) | 27.69 | 50.80 | 39.25 |
  | tda-decay lam0=1e-4 (migliore) | 27.62 | 48.64 | 38.13 |
  | tda-decay lam0=1e-3 (default) | 27.41 | 48.25 | 37.83 |
  | dota-decay memory=20000 (migliore) | 28.01 | 50.77 | 39.39 |
  | dota-decay memory=10000 | 28.05 | 50.47 | 39.26 |
  | dota-decay memory=5000 (default) | 27.83 | 49.79 | 38.81 |
  | tda-adaptive delta=0.2 (migliore, ambiente di Anna) | 28.49 | 49.30 | 38.90 |
  | tda-adaptive delta=0.05 (default, ambiente di Anna) | 28.42 | 49.22 | 38.82 |
  | *riferimento Anna: tda continual* | *28.47* | — | — |

- **Lettura:**
  - I migliori sono tutti **sul bordo della griglia** (lam0 minimo, memory e delta massimi): la
    curva dice "dimenticare meno", e il valore ottimo potrebbe stare fuori griglia.
  - **tda-decay** supera tda di poco (+0.08 in media) solo con lam0=1e-4; il default 1e-3 è sotto tda.
  - **dota-decay** batte dota in continual (+0.3) ma non in gradual (50.77 contro 50.80).
  - **tda-adaptive**: ranking piatto (0.1 e 0.2 a pari merito) e non confrontabile con tda/tda-decay
    del nostro ambiente; nel suo ambiente in continual è pari al suo tda (28.49 contro 28.47, il default
    0.05 sotto: 28.42).
- **Aperto:** griglie da allargare o valore di bordo; tda-adaptive da rifare nel nostro ambiente o
  baseline nel suo; selezione da `runs.csv` (dashboard) invece di `calibration_report.py`.

---

## Archivio — risultati fuori dai job del cluster (`results/archive/`)

- **Cosa:** due file prodotti fuori dal formato standard, conservati invariati e letti anche da
  `collect_results.py` (`job_id` = percorso del file, campi mancanti vuoti). Dettagli, origine e
  mappatura dei nomi in `results/archive/README.md`.
  - `benchmark_results.json` (Sara, commit 7e0beb7, Colab 2026-11-10/11): TDA e DOTA originali sui
    10 Cross-Domain + I/A/V/R/S. Spostato da `results/` con `git mv`. Nodo `colab`, niente commit né config.
  - `gradual_cifar.csv` (runner separato di Sara su `main`, caricato da Anna nel commit aaba7f4,
    2026-11-17): gradual CIFAR-10-C/100-C, 2000 immagini per blocco, seed 0, 7 metodi; `decay-slow`
    = `drift-tda-decay[lam0=0.0001]`. Niente nodo, commit, `recovery`; nodo e processo unico non
    documentati, quindi le colonne `*_same_stream` valgono solo come "stesso stream".
- **Lettura:** in gradual, sia su CIFAR-10-C sia su CIFAR-100-C, `tda-decay` / `tda-adaptive` battono
  `tda` (+1,0 / +0,6 su CIFAR-10-C, +1,3 / +1,4 su CIFAR-100-C) e `tda-adaptive` ≈ `tda-decay[lam0=1e-4]`
  (su questo stream il termine di drift non aggiunge nulla rispetto alla decay fissa con lo stesso λ₀).

---

## 761779 / 761780 — drift-adapter senza drift (CoOp/OOD, un solo dominio)

- **Comandi:** `sbatch cluster/run_drift_adapter.sh --datasets caltech101/dtd/eurosat/oxford_flowers/ucf101/oxford_pets/fgvc/food101/A/R --methods tda,fifo,decay,adaptive`
  (761779) e `... --methods clip,dota,dota-decay` (761780), lanciati insieme, entrambi su gnode01.
- **Scopo:** controllo negativo. Senza cambio di dominio dimenticare non serve: quanto costano
  le politiche di retention dove TDA/DOTA sono tarati? Gli oracle non hanno senso (nessun cambio).
- **Variabili:** config TDA (`tda/configs`) e DOTA (`dota/configs/vit`) per dataset + `retention.yaml`
  non tarato; ordine dello stream = loader di TDA, seed 1. stanford_cars escluso (split mancante).
- **Controllo:** `dota` coincide con DOTA ufficiale 749619 (gnode04) entro 0.08.
  `tda` vs TDA ufficiale 749583 (gnode04): caltech uguale, dtd +0.1, eurosat −0.7, ucf −0.5 (nodo).
- **Risultati:**

  | | caltech | dtd | eurosat | flowers | ucf | pets | fgvc | food | A | R | media |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | clip | 94.16 | 44.44 | 47.57 | 71.30 | 66.77 | 89.10 | 24.84 | 86.10 | 59.82 | 80.48 | 66.46 |
  | tda | 94.16 | 45.09 | 62.10 | 71.50 | 70.47 | 89.56 | 25.35 | 86.15 | 60.65 | 80.84 | 68.59 |
  | fifo | 94.16 | 44.44 | 48.70 | 71.42 | 67.14 | 89.21 | 25.47 | 86.07 | 59.94 | 80.68 | 66.72 |
  | decay | 94.28 | 45.33 | 61.59 | 71.74 | 67.72 | 89.42 | 25.68 | 86.04 | 60.11 | 80.73 | 68.26 |
  | adaptive | 94.24 | 45.51 | 61.27 | 71.82 | 68.70 | 89.42 | 25.32 | 86.06 | 60.33 | 80.85 | 68.35 |
  | dota | 94.16 | 47.75 | 62.98 | 75.15 | 72.61 | 92.01 | 26.01 | 87.08 | 61.56 | 81.27 | 70.06 |
  | dota-decay | 94.16 | 47.70 | 62.73 | 75.36 | 72.59 | 91.96 | 25.86 | 87.04 | 61.64 | 81.07 | 70.01 |

- **Lettura:**
  - **decay e adaptive costano poco senza drift** (−0.33 / −0.24 su TDA in media), quasi tutto su
    ucf (−2.8 / −1.8); altrove entro ±0.55 (tranne adaptive eurosat −0.8) e su dtd/flowers perfino sopra.
  - **fifo è da scartare:** eurosat 48.70 contro 62.10 (−13.4, praticamente CLIP), ucf −3.3. Con
    10 classi e 3 slot, il rimpiazzo per età butta via le voci sicure: è l'entropia a fare il
    lavoro in TDA.
  - **dota-decay ≈ dota** (−0.05 in media, tutto entro 0.25): con memoria 5000 e stream di
    2–30 k immagini dimenticare è innocuo dove non c'è drift.

## 760641–760644 — drift-adapter, famiglia DOTA aggiunta su CTTA

- **Comandi:** `sbatch cluster/run_drift_adapter.sh --datasets cifar10c/cifar100c` (760641) e
  `... --protocol recurring --rounds 3 --n-per-domain 2000` (760642), poi su imagenetc solo la
  famiglia DOTA: `--datasets imagenetc --methods clip,dota,dota-decay,dota-oracle` (760643, gnode04)
  e la stessa con `--protocol recurring --rounds 3 --n-per-domain 2000` (760644, gnode01).
- **Scopo:** prima prova di `dota`, `dota-decay`, `dota-oracle` (commit 4e09ebd) sugli stessi stream
  di 755663/755664; ImageNet-C separato per stare nel limite di tempo (la famiglia TDA su imagenetc
  c'è già in 755663/755664).
- **Controllo:** 760641 rifà 755663 sullo stesso nodo: famiglia TDA identica su CIFAR. 760642
  (gnode01) vs 755664 (gnode04): fino a 0.5 di scarto (tda cifar10c 62.11 vs 61.59), rumore di nodo.
  clip imagenetc identico tra 755663 e 760643 (26.70).
- **Risultati** (media sui 3 dataset: CIFAR da 760641/760642, imagenetc famiglia TDA da 755663/755664,
  famiglia DOTA da 760643/760644):

  | continual | cifar10c | cifar100c | imagenetc | media | | recurring ×3 | cifar10c | cifar100c | imagenetc | media |
  |---|---|---|---|---|---|---|---|---|---|---|
  | clip | 60.90 | 36.21 | 26.70 | 41.27 | | clip | 60.75 | 36.15 | 26.66 | 41.19 |
  | tda | 62.29 | 37.24 | 27.63 | 42.39 | | tda | 62.11 | 36.84 | 27.31 | 42.09 |
  | decay | **63.89** | 38.27 | 27.47 | 43.21 | | decay | **63.57** | 37.89 | 27.27 | 42.91 |
  | adaptive | 63.10 | 38.18 | 27.58 | 42.95 | | adaptive | 62.62 | 37.27 | 27.27 | 42.39 |
  | oracle | 63.69 | 38.12 | 27.05 | 42.95 | | oracle | 63.43 | 37.18 | 26.48 | 42.36 |
  | dota | 62.94 | 38.64 | 27.68 | 43.09 | | dota | 62.49 | 38.54 | 27.92 | 42.98 |
  | dota-decay | 62.88 | **39.02** | **27.71** | **43.20** | | dota-decay | 62.49 | **38.91** | **28.62** | **43.34** |
  | dota-oracle | 63.17 | 38.12 | 26.79 | 42.69 | | dota-oracle | 62.85 | 37.04 | 26.64 | 42.18 |

  Recurring, scarto da clip per round (stesse immagini per tutti i metodi): tda cifar10c
  +1.9 / +0.9 / +1.2, decay +2.9 / +2.5 / +3.1; imagenetc dota +1.5 / +1.0 / +1.4,
  dota-decay +1.6 / +1.9 / +2.4.

- **Lettura:**
  - **Dimenticare aiuta entrambe le famiglie, ma di poco:** decay +0.8 su tda (continual e
    recurring), dota-decay +0.1 / +0.4 su dota; il guadagno più netto è dota-decay su imagenetc
    recurring (+0.7). dota-decay è il migliore in assoluto (43.20 / 43.34).
  - **Nei recurring chi dimentica non si degrada:** il vantaggio su CLIP di tda e dota cala o
    oscilla tra i round, quello di decay/dota-decay resta o cresce.
  - **Gli oracle non sono un tetto:** svuotare la memoria ai cambi di dominio butta via
    informazione sulle classi che resta utile tra corruzioni; dota-oracle riparte anche con la
    fiducia a zero ed è sotto dota ovunque tranne cifar10c (su imagenetc ≈ CLIP).
  - DOTA batte TDA su cifar100c e imagenetc, non su cifar10c (decay 63.89 > dota 62.94).

## 755663 / 755664 — drift-adapter, primo run della famiglia TDA su CTTA

- **Comandi:** `sbatch cluster/run_drift_adapter.sh` (755663, gnode01) e
  `... --protocol recurring --rounds 3 --n-per-domain 2000` (755664, gnode04), lanciati insieme.
- **Scopo:** primo run completo: TDA originale contro fifo / decay / adaptive (nostro) / oracle
  sugli stream continual (15 corruzioni × 5000) e recurring (3 giri × 15 × 2000, immagini nuove a
  ogni giro).
- **Variabili:** config CTTA `drift-adapter/configs/<ds>.yaml` + `retention.yaml` non tarato
  (vedi legenda); finestra di recovery 200 immagini dopo ogni cambio.
- **Risultati:** accuratezze nella tabella di 760641–760644 (CIFAR identici a 760641 / entro 0.5
  da 760642). Diagnostica `stale_cache` (frazione della cache con voci di un dominio precedente):

  | | tda | fifo | decay | adaptive | oracle |
  |---|---|---|---|---|---|
  | continual cifar10c / cifar100c / imagenetc | 0.79 / 0.79 / 0.80 | 0.02 / 0.12 / 0.49 | 0.03 / 0.14 / 0.49 | 0.04 / 0.25 / 0.52 | 0 |
  | recurring cifar10c / cifar100c / imagenetc | 0.89 / 0.89 / 0.89 | 0.05 / 0.26 / 0.73 | 0.08 / 0.29 / 0.73 | 0.13 / 0.51 / 0.76 | 0 |

  Recovery@200 (continual, media 3 dataset): tda 44.66, decay 44.42, adaptive 44.34, fifo 43.52,
  oracle 43.15, clip 43.13.

- **Lettura:**
  - **L'ipotesi di partenza è vera:** la cache di TDA è quasi tutta stale (~80–90%) e una retention
    che la svuota (decay) guadagna +0.8 su TDA in media, più dell'oracle.
  - **adaptive (il nostro) non batte decay:** sta in mezzo tra tda e decay e tiene più voci stale
    di decay (cifar100c recurring 0.51 vs 0.29): il segnale di drift accelera poco l'oblio rispetto
    a un λ₀ fisso 10 volte più alto. Iperparametri non tarati: da rifare con κ/λ₀ su uno stream
    di sviluppo.
  - **La recovery non segue l'accuratezza:** subito dopo il cambio la cache vecchia aiuta ancora
    (tda ha la recovery migliore); l'oracle, che parte vuoto, è al livello di CLIP. Il guadagno di
    decay viene da dopo la finestra di 200 immagini.
  - **ImageNet-C: guadagni < 1 punto per tutti.** Con 1000 classi e 3 slot la cache si riempie
    lentamente e anche fifo/decay restano stale al 50–75%.

## 749619 — DOTA ufficiale

- **Comando:** `sbatch cluster/run_dota.sh` (8 CPU, nodo gnode04, A100 80GB)
- **Scopo:** riprodurre la baseline DOTA. Config `dota/configs/vit`.
- **Risultati** (`overall_fusion_accuracy`):

  | caltech101 | dtd | eurosat | ucf101 |
  |---|---|---|---|
  | 94.16 | 47.70 | 62.90 | 72.56 |

## 749583 — TDA ufficiale

- **Comando:** `sbatch cluster/run_tda.sh` (8 CPU, nodo gnode04, A100 80GB)
- **Scopo:** riprodurre la baseline TDA. Config `tda/configs`.
- **Risultati** (ultima riga `TDA's test accuracy` per dataset):

  | caltech101 | dtd | eurosat | ucf101 |
  |---|---|---|---|
  | 94.16 | 44.98 | 62.80 | 70.98 |

## 749477 — TDA ufficiale (fallito)

- **Esito:** `ModuleNotFoundError: No module named 'gdown'` all'import. Risolto installando
  `gdown` nell'env `tta`; rilanciato come 749583.

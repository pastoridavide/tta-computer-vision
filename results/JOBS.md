# Registro dei job sul cluster

Un blocco per ogni job sottomesso (`sbatch`), dal più recente. Serve a sapere **cosa** è stato
lanciato, **perché**, **con quale codice e quali variabili**, e cosa è uscito.

## Come risalire a come girava un job

1. **Commit.** In cima a ogni `results/<job>_<id>.out` c'è la riga `commit:` (hash del codice usato
   dal job, preso con `git rev-parse` sul cluster al momento del lancio). Per vedere il codice di
   allora: `git show <hash>:latent-hole/latent_hole_runner.py` (`latent_hole.py` nei commit precedenti al rename), oppure `git checkout <hash>`.
   Ricavarlo dalla data (`git log --before="<data>" -1`) funziona solo se sul cluster era stato
   fatto `git pull` subito prima: l'hash nel `.out` invece è certo.
2. **Argomenti.** La riga `args:` del `.out` (solo latent-hole) contiene gli override passati a
   `sbatch` (vuota = tutti i valori dallo yaml).
3. **Config completa.** Ogni metodo stampa nel `.out` la config effettiva per dataset
   (latent-hole: `Processing <dataset> with config {...}`, yaml + override).
4. **Ambiente.** Nodo e GPU nell'header del `.out`; versioni dei pacchetti nella tabella "Cluster
   state" di `CLAUDE.md`.

## Formato standard dei risultati

- Ogni job produce **solo** `results/<metodo>_<jobID>.out` (header + risultati) e `.err`
  (barre di avanzamento, warning, errori). Uguale per TDA, DOTA, latent-hole e drift-adapter.
- `results/summary.csv` è il riepilogo di tutti i job, **generato** dai `.out` con
  `python cluster/collect_results.py` (gira anche sul Mac). Una riga per job × dataset (drift-adapter:
  job × dataset × metodo, metodo `drift-<m>`), colonne:
  `job_id, method, date, node, commit, args, dataset, accuracy, clip_same_stream,
  dota_same_stream, config, protocol, recovery`. Le colonne `*_same_stream` valgono per latent-hole
  (CLIP e DOTA ricalcolati sullo stesso stream) e per drift-adapter (i metodi `clip` e `dota` dello
  stesso job); `protocol` e `recovery` solo per drift-adapter. Non si modifica a mano: si rigenera.
- Dopo `collect_results.py`, rigenerare anche la dashboard (`docs/results_report/`, solo locale):
  `python docs/results_report/build_results_report.py` → `results_dashboard.html/.pdf/.tex` e
  `results_catalog.csv`.
- Questo file (`JOBS.md`) si modifica solo dal Mac. Dal cluster si committano solo `.out`/`.err`
  (`git add results`), così non ci sono conflitti.

## Riepilogo

| Job ID | Data | Metodo | Commit | Variante | Dataset | Stato |
|---|---|---|---|---|---|---|
| 761780 | 2026-11-13 | drift-adapter | e1fffbc | `clip,dota,dota-decay`, single-domain | 10 CoOp/OOD | completato (gnode01) |
| 761779 | 2026-11-13 | drift-adapter | e1fffbc | `tda,fifo,decay,adaptive`, single-domain | 10 CoOp/OOD | completato (gnode01) |
| 760644 | 2026-11-13 | drift-adapter | 4e09ebd | famiglia DOTA, recurring ×3, 2000/dominio | imagenetc | completato (gnode01) |
| 760643 | 2026-11-13 | drift-adapter | 4e09ebd | famiglia DOTA, continual | imagenetc | completato (gnode04) |
| 760642 | 2026-11-13 | drift-adapter | 4e09ebd | tutti i 9 metodi, recurring ×3, 2000/dominio | cifar10c/cifar100c | completato (gnode01) |
| 760641 | 2026-11-13 | drift-adapter | 4e09ebd | tutti i 9 metodi, continual | cifar10c/cifar100c | completato (gnode01) |
| 755664 | 2026-11-11 | drift-adapter | a8449f3 | famiglia TDA, recurring ×3, 2000/dominio | 3 CTTA | completato (gnode04) |
| 755663 | 2026-11-11 | drift-adapter | a8449f3 | famiglia TDA, continual | 3 CTTA | completato (gnode01) |
| 754873 | 2026-11-11 | latent-hole | 2553282 | `--init-mean text --c0 10` | 11 (tutti) | completato (gnode04) |
| 754872 | 2026-11-11 | latent-hole | 2553282 | `--init-mean text --c0 1` | 11 (tutti) | completato (gnode01) |
| 754510 | 2026-11-11 | latent-hole | 4e7a6c2 | `--init-mean text --c0 10` | 5 leggeri | completato (gnode01) |
| 754509 | 2026-11-11 | latent-hole | 4e7a6c2 | `--init-mean text --c0 1` | 5 leggeri | completato (gnode01) |
| 754425 | 2026-11-11 | latent-hole | a4cd7b2 | default (τ=1) + diagnostiche | 5 leggeri | completato (gnode01) |
| 751697 | 2026-11-10 | latent-hole | b6ef5ce | `--tau 100` | 5 leggeri | completato (gnode04) |
| 751696 | 2026-11-10 | latent-hole | b6ef5ce | default (τ=1) | 5 leggeri | completato (gnode03) |
| 749619 | 2026-11-09 | DOTA | c1cab9b | ufficiale | 4 | completato |
| 749583 | 2026-11-09 | TDA | c1cab9b | ufficiale | 4 | completato |
| 749477 | 2026-11-09 | TDA | 0a8da26 | ufficiale | 4 | fallito (`gdown` mancante) |

"4" = caltech101/dtd/eurosat/ucf101. "5 leggeri" = i 4 + oxford_flowers. "11 (tutti)" = i 5 +
oxford_pets/fgvc/stanford_cars/food101/A/R. "3 CTTA" = cifar10c/cifar100c/imagenetc (severità 5,
ordine CoTTA, 5000 immagini per dominio in continual). "10 CoOp/OOD" = gli 11 senza stanford_cars
(split mancante sul cluster). Famiglia TDA = `clip,tda,fifo,decay,adaptive,oracle`; famiglia DOTA =
`clip,dota,dota-decay,dota-oracle`; retention non tarata (`drift-adapter/configs/retention.yaml`:
decay λ₀=1e-3, adaptive λ₀=1e-4 κ=0.1 δ=0.05, dota-decay memoria 5000).

**Riproducibilità tra nodi.** La colonna DOTA di latent-hole coincide con DOTA ufficiale (749619,
gnode04) quando il job gira sullo **stesso nodo**: 751697 (gnode04) dà 94.16 / 62.90 / 72.56
identici, dtd 47.64 vs 47.70. Su gnode03 (751696) gli scarti sono fino a 0.4 (eurosat 63.28) e
cambia perfino CLIP zero-shot (dtd 44.44 vs 44.56): è non-determinismo hardware/driver tra nodi,
non il nostro codice (l'ipotesi fp16 vs fp32 era sbagliata). Conseguenza: confrontare metodi
**solo sullo stesso job** (le colonne `*_same_stream`) o sullo stesso nodo; differenze < 0.5 tra
job diversi non sono significative.

---

## 761779 / 761780 — drift-adapter senza drift (CoOp/OOD, un solo dominio)

- **Comandi:** `sbatch cluster/run_drift_adapter.sh --datasets caltech101/dtd/eurosat/oxford_flowers/ucf101/oxford_pets/fgvc/food101/A/R --methods tda,fifo,decay,adaptive`
  (761779) e `... --methods clip,dota,dota-decay` (761780), lanciati insieme, entrambi su gnode01.
- **Scopo:** controllo negativo. Senza cambio di dominio dimenticare non serve: quanto costano
  le politiche di retention dove TDA/DOTA sono tarati? Gli oracle non hanno senso (nessun cambio).
- **Variabili:** config TDA (`tda/configs`) e DOTA (`dota/configs/vit`) per dataset + `retention.yaml`
  non tarato; ordine dello stream = loader di TDA, seed 1. stanford_cars escluso (split mancante).
- **Controllo:** `dota` coincide con DOTA ufficiale 749619 (gnode04) entro 0.08 e con la colonna
  DOTA di latent-hole 754872 (stesso nodo) entro 0.3; `clip` uguale a 754872 tranne A/R (≤ 0.3).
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

## 754872 / 754873 — latent-hole, medie dal testo c₀ = 1 / c₀ = 10, tutti gli 11 dataset

- **Comandi:** `sbatch cluster/run_latent_hole.sh --init-mean text --c0 1` (754872, gnode01) e
  `... --c0 10` (754873, gnode04), lanciati insieme; ~1 h 40 / 1 h 30 (food101 da solo ~1 h 05).
- **Scopo:** stessa coppia di 754509/754510 estesa ai 6 dataset mai provati (pets, fgvc, cars,
  food101, ImageNet-A, ImageNet-R): capire se il guadagno di c₀=1 e il collasso di c₀=10 tengono.
- **Variabili:** come 754509/754510 (commit 2553282 aggiunge solo risultati, codice invariato).
- **Controllo:** sui 5 leggeri 754872 rifà 754509 sullo stesso nodo: CLIP/DOTA identici,
  latent-hole entro 0.25 (eurosat 49.21 vs 49.46). 754873 su gnode04 vs 754510 su gnode01: entro 0.2.
- **Risultati** (ogni riga CLIP/DOTA dal proprio job; tra i due job differiscono ≤ 0.2):

  | | caltech | dtd | eurosat | flowers | ucf | pets | fgvc | cars | food | A | R | media |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | CLIP | 94.16 | 44.44 | 47.57 | 71.30 | 66.77 | 89.10 | 24.84 | 65.81 | 86.10 | 59.85 | 80.17 | 66.37 |
  | DOTA (stesso stream) | 94.16 | 47.70 | 63.28 | 75.23 | 72.61 | 92.04 | 26.16 | 69.57 | 87.09 | 61.25 | 80.97 | 70.01 |
  | **latent-hole c₀=1** | 93.71 | **47.99** | 49.21 | **75.72** | 71.74 | 91.33 | 25.29 | 68.37 | 86.04 | 61.09 | 80.93 | 68.31 |
  | latent-hole c₀=10 | 93.47 | 46.45 | 50.98 | 67.52 | 67.59 | 90.81 | 22.44 | 61.76 | 85.99 | 61.05 | 80.85 | 66.26 |
  | khat c₀=1 | 92.25 | 48.58 | 61.96 | 72.72 | 71.29 | 90.16 | 25.92 | 66.97 | 85.47 | 59.95 | 80.38 | 68.70 |

  Diagnostiche c₀=1 sui 6 nuovi (c₀=10 tra parentesi dove cambia):

  | | pets | fgvc | cars | food | A | R |
  |---|---|---|---|---|---|---|
  | text(mu)=khat | 100 | 83.0 (97.3) | 98.0 | 100 | 100 | 100 |
  | ours=khat | 96.1 | 64.4 (73.8) | 86.6 (92.8) | 98.6 | 94.0 | 98.0 |
  | r_max | 96.4 | 50.4 | 87.8 | 98.1 | 96.1 | 97.8 |
  | fix / break | 4.5 / 2.2 | 3.7 / 3.2 (4.1 / 6.2) | 7.2 / 4.6 (5.8 / 9.9) | 3.8 / 3.8 | 4.2 / 3.0 | 2.9 / 2.1 |

- **Lettura:**
  - **c₀=1 tiene sui 6 nuovi:** sopra CLIP su 5 su 6 (+1.2 in media), ma sotto DOTA su tutti
    (−0.7 in media; da −0.04 su R a −1.2 su cars). Su 11 dataset: +1.9 su CLIP, −1.7 da DOTA;
    batte DOTA solo su dtd e flowers. Sotto CLIP su caltech (−0.45) e food101 (−0.06).
  - **c₀=10 collassa dove le immagini per classe sono poche** (fgvc ~33, cars ~41, flowers ~24,
    ucf ~37): fgvc −2.2 e cars −4.1 sotto CLIP, con break > fix. Neutro dove sono tante (food
    ~300, pets) e su A/R. Confermato: c₀ fisso non va; se serve, scalarlo col numero di
    immagini per classe.
  - **Su food101, A, R, pets la lettura funziona** (`text(mu)=khat` 100, `ours=khat` ≥ 94) ma
    k̂ stesso è sotto DOTA (food 85.5 vs 87.1): il limite è la qualità di k̂, come su caltech/ucf.
  - **fgvc somiglia a eurosat:** r morbido (r_max 50) e il testo legge male le medie
    (`text(mu)=khat` 83), ma qui anche k̂ è debole (25.9), quindi non c'è margine da recuperare.

## 754509 / 754510 — latent-hole, medie iniziali dal testo, c₀ = 1 e c₀ = 10

- **Comandi:** `sbatch cluster/run_latent_hole.sh --init-mean text --c0 1` (754509) e
  `... --c0 10` (754510), lanciati insieme, entrambi su gnode01.
- **Scopo:** far partire le medie di classe dai text embedding w_k invece che da 0.001, con
  il prior pesato come 1 immagine (normale) o 10 immagini (forte). c₀ pesa solo le medie; la
  covarianza resta con pseudo-conteggio 1. La colonna DOTA usa Gaussiane separate con
  l'inizializzazione di DOTA, quindi resta il riferimento originale.
- **Ipotesi:** k̂ migliore a inizio stream (le medie partono al posto giusto); rischio con c₀
  alto che le medie restino a metà tra regione del testo e regione delle immagini.
- **Variabili:** default yaml (τ=1, η=0.5, warm-up 10, 1 passo, `cov: shared`) + `init_mean: text`, `c0`.
- **Diagnostiche nuove:** `text(mu)=khat` (il testo legge μ_k̂ come k̂) e `ours=khat`.
- **Risultati** (754425 = stesso nodo, medie a 0.001, per confronto):

  | | caltech101 | dtd | eurosat | oxford_flowers | ucf101 | media |
  |---|---|---|---|---|---|---|
  | CLIP | 94.16 | 44.44 | 47.57 | 71.30 | 66.77 | 64.85 |
  | DOTA (stesso stream) | 94.16 | 47.70 | 63.28 | 75.23 | 72.61 | 70.60 |
  | latent-hole, medie 0.001 (754425) | 92.98 | 46.87 | 48.88 | 74.46 | 69.65 | 66.57 |
  | **latent-hole, testo c₀=1** | 93.71 | **47.99** | 49.46 | **75.64** | 71.69 | 67.70 |
  | latent-hole, testo c₀=10 | 93.39 | 46.45 | 51.15 | 67.60 | 67.51 | 65.22 |

  Diagnostiche a fine stream (c₀=1 / c₀=10):

  | | caltech101 | dtd | eurosat | oxford_flowers | ucf101 |
  |---|---|---|---|---|---|
  | khat | 92.25 / 92.37 | 49.11 / 45.04 | 61.26 / 60.43 | 72.84 / 63.38 | 71.29 / 66.88 |
  | text(mu)=khat | 100 / 100 | 100 / 100 | 76.0 / 93.1 | 99.6 / 100 | 100 / 100 |
  | ours=khat | 96.7 / 98.1 | 83.8 / 90.7 | 63.9 / 68.0 | 90.7 / 92.6 | 92.6 / 96.9 |
  | fix / break | 1.50 / 1.95 — 1.58 / 2.35 | 6.03 / 2.42 — 5.79 / 3.78 | 4.15 / 2.33 — 5.47 / 1.89 | 5.85 / 1.54 — 4.06 / 7.75 | 7.93 / 3.01 — 5.47 / 4.73 |
  | ours_top (clip_top) | 9.7 / 9.7 (9.7) | 5.9 / 6.9 (6.0) | 23.0 / 25.6 (26.2) | 4.6 / 9.0 (4.2) | 2.6 / 3.1 (2.3) |

- **Lettura:**
  - **c₀=1 migliora su tutti e 5 i dataset** rispetto alle medie a 0.001 (da +0.6 a +2.0, media
    +1.1) e **supera DOTA su dtd e flowers**. Distacco medio da DOTA: da 4.0 a 2.9.
  - **c₀=10 è troppo forte dove ci sono poche immagini per classe:** flowers −6.9 (circa 24
    immagini per classe, il testo pesa ancora tanto a fine stream), con collasso parziale
    (ours_top 9.0 contro 4.2 di CLIP, break 7.75 > fix 4.06). Su eurosat (810 immagini per
    classe) invece è la variante migliore (51.15).
  - **Dove il testo sa leggere le medie, la predizione segue k̂.** Su caltech, flowers e ucf
    `text(mu)=khat` ≈ 100% e `ours=khat` 90–97%: il limite è la qualità di k̂ (LDA pura), che
    resta sotto DOTA (caltech 92.3 contro 94.2, ucf 71.3 contro 72.6).
  - **Eurosat è diverso:** le medie si allontanano dal testo (`text(mu)=khat` cala lungo lo stream,
    95 → 76 con c₀=1) e r è morbido (r_max 63%), quindi `ours=khat` è solo 64% e k̂ (61%) non
    arriva in uscita (49.5). Lì il collo di bottiglia resta la lettura testuale.
  - CLIP e DOTA sullo stesso nodo variano fino a 0.08 tra i job (dtd 44.39 / 44.44): rumore.

## 754425 — latent-hole, default + diagnostiche

- **Comando:** `sbatch cluster/run_latent_hole.sh`
- **Risorse:** 1 GPU, 6 CPU, 1 h, nodo gnode01.
- **Scopo:** stesso run di 751696, con le diagnostiche nuove nel log (commit a4cd7b2, il cui
  messaggio "different initialization" è fuorviante: contiene solo le diagnostiche, il metodo è
  invariato). Capire perché latent-hole resta sotto DOTA.
- **Variabili:** uguali a 751696 (default yaml, τ=1).
- **Controllo:** accuratezze identiche a 751696 su tutti i dataset (anche CLIP), quindi le
  diagnostiche non cambiano il metodo; gnode01 e gnode03 danno gli stessi numeri.
- **Risultati** (`khat` = accuratezza della classe verso cui tiriamo, argmax r = LDA pura con τ=1):

  | | caltech101 | dtd | eurosat | oxford_flowers | ucf101 |
  |---|---|---|---|---|---|
  | CLIP | 94.16 | 44.44 | 47.57 | 71.30 | 66.77 |
  | DOTA (stesso stream) | 94.16 | 47.70 | 63.28 | 75.23 | 72.61 |
  | **khat (LDA pura)** | 88.40 | 48.05 | 64.43 | 74.75 | 71.00 |
  | latent-hole τ=1 | 92.98 | 46.87 | 48.88 | 74.46 | 69.65 |
  | khat=dota | 90.8 | 77.0 | 94.1 | 83.5 | 87.8 |
  | ours≠clip | 3.7 | 17.0 | 14.3 | 10.9 | 13.2 |
  | fix / break | 0.97 / 2.15 | 4.73 / 2.30 | 3.79 / 2.48 | 4.14 / 0.97 | 5.23 / 2.35 |
  | r_max / r_ent | 94.6 / 3.9 | 69.0 / 28.6 | 62.2 / 45.5 | 89.2 / 7.5 | 92.0 / 5.2 |
  | ours_top / clip_top | 9.7 / 9.7 | 6.0 / 6.0 | 23.8 / 26.0 | 4.6 / 4.2 | 3.1 / 2.4 |

- **Lettura:**
  - **La classe bersaglio è buona, lo spostamento non la trasferisce.** Su eurosat k̂ è giusta il
    64.4% delle volte (più di DOTA, 63.3) e coincide con DOTA nel 94%, ma latent-hole cambia solo
    il 14.3% delle predizioni di CLIP (fix 3.8, break 2.5) e resta a 48.9. Su dtd khat (48.05)
    supera DOTA. Collo di bottiglia confermato: la lettura testuale di x' (livello 4).
  - **Caltech: LDA pura peggio di CLIP** (88.4 vs 94.2): tirare verso k̂ rompe più di quanto
    aggiusta (break 2.15 > fix 0.97), da cui il −1.2.
  - **r non è sempre one-hot:** lo è su caltech/flowers/ucf (r_max ~90%+), non su eurosat
    (r_max 62%, entropia 45%) e dtd (69%, 29%). La lettura "τ=1 ⇒ r one-hot" vale solo con molte
    classi ben separate.
  - **Nessun collasso con τ=1:** ours_top ≈ clip_top ovunque.

## 751697 — latent-hole, τ = 100

- **Comando:** `sbatch cluster/run_latent_hole.sh --tau 100`
- **Risorse:** 1 GPU, 6 CPU, 1 h (lanciato in parallelo con 751696).
- **Scopo:** rendere morbidi i pesi delle classi r_k. Con τ=1 sono quasi one-hot (scarti tra
  punteggi di decine/centinaia); con τ=100 l'embedding si sposta verso un mix delle medie delle
  classi plausibili. Prima variante che esce dall'equivalenza "fusione CLIP + media della classe
  predetta" (vedi `latent-hole/docs/driver_di_azione.md`).
- **Ipotesi:** risultato diverso da 751696; se migliore, τ è un driver da esplorare (10, 30, 300).
- **Variabili:** uguali a 751696 tranne `tau: 100`.
- **Risultati:**

  | | caltech101 | dtd | eurosat | oxford_flowers | ucf101 |
  |---|---|---|---|---|---|
  | CLIP | 94.16 | 44.56 | 47.63 | 71.34 | 66.83 |
  | DOTA (stesso stream) | 94.16 | 47.64 | 62.90 | 75.19 | 72.56 |
  | **latent-hole τ=100** | 93.23 | 41.96 | 42.09 | 45.39 | 52.71 |

- **Lettura:** peggio di CLIP ovunque. Su flowers e ucf l'accuratezza **cala lungo lo stream**
  (flowers 65.5 → 48.6 → 45.4 a 1000/2000/fine): con pesi morbidi su 100 classi il bersaglio m
  diventa una media di molte classi, tutti gli embedding vengono tirati verso lo stesso punto e
  perdono informazione. τ=100 è troppo: ipotesi falsificata in questa forma.

## 751696 — latent-hole, default

- **Comando:** `sbatch cluster/run_latent_hole.sh`
- **Risorse:** 1 GPU, 6 CPU, 1 h.
- **Scopo:** primo run del metodo. Con i default è quasi equivalente a fondere i logit di CLIP con
  quelli testuali della media della classe predetta dalle Gaussiane, quindi ci si aspetta un
  risultato **vicino a DOTA**. Controllo di correttezza: la colonna `dota` (DOTA ricalcolato dal
  nostro codice, fp32) deve venire molto vicina a 749619 (DOTA ufficiale, fp16).
- **Variabili (default yaml):**

  | Livello | Variabile | Valore |
  |---|---|---|
  | Landscape | init medie / c₀ | 0.001 / 1 (come DOTA) |
  | Landscape | `sigma` | 0.002 |
  | Landscape | `epsilon` | 0.002 caltech101, 0.0001 altri (da DOTA) |
  | Landscape | `cov` | shared |
  | Landscape | `use_prior` | 0 (π uniformi) |
  | Obiettivo | `tau` | 1.0 |
  | Passo | `precond` | sigma (passo m − x) |
  | Passo | `eta` / `warmup` / `steps` | 0.5 / 10 immagini per classe / 1 |
  | Lettura | classificatore | solo testo, 100·x'·W |
  | Riferimento DOTA | `dota_eta` / `dota_rho` | 0.3/0.02 caltech, dtd; 3/0.05 eurosat; 0.2/0.02 flowers; 0.4/0.02 ucf |
  | Run | seed / backbone | 1 / ViT-B/16 |

- **Risultati:**

  | | caltech101 | dtd | eurosat | oxford_flowers | ucf101 |
  |---|---|---|---|---|---|
  | CLIP | 94.16 | 44.44 | 47.57 | 71.30 | 66.77 |
  | DOTA (stesso stream) | 94.16 | 47.70 | 63.28 | 75.23 | 72.61 |
  | **latent-hole τ=1** | 92.98 | 46.87 | 48.88 | 74.46 | 69.65 |

- **Lettura:**
  - Sotto DOTA su tutti i dataset; sopra CLIP su 4 su 5 (sotto su caltech, −1.2).
  - Ipotesi "≈ DOTA" vera solo su dtd e flowers. Su **eurosat** DOTA guadagna +15.7 su CLIP, noi
    +1.3: la lettura solo-testo (100·x'·W) è il collo di bottiglia dove il testo è debole.
    Le Gaussiane sanno la risposta (DOTA lo dimostra), ma spostare x verso μ_k e poi chiedere al
    testo non basta. Driver da provare: livello 4 (lettura) e η più alto.
- **Controllo DOTA:** vedi nota sotto la tabella dei job.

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

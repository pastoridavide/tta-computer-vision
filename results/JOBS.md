# Registro dei job sul cluster

Un blocco per ogni job sottomesso (`sbatch`), dal più recente. Serve a sapere **cosa** è stato
lanciato, **perché**, **con quale codice e quali variabili**, e cosa è uscito.

## Come risalire a come girava un job

1. **Commit.** In cima a ogni `results/<job>_<id>.out` c'è la riga `commit:` (hash del codice usato
   dal job, preso con `git rev-parse` sul cluster al momento del lancio). Per vedere il codice di
   allora: `git show <hash>:latent-hole/latent_hole.py`, oppure `git checkout <hash>`.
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
  (barre di avanzamento, warning, errori). Uguale per TDA, DOTA e latent-hole.
- `results/summary.csv` è il riepilogo di tutti i job, **generato** dai `.out` con
  `python cluster/collect_results.py` (gira anche sul Mac). Una riga per job × dataset, colonne:
  `job_id, method, date, node, commit, args, dataset, accuracy, clip_same_stream,
  dota_same_stream, config`. Le due colonne `*_same_stream` esistono solo per latent-hole
  (CLIP e DOTA ricalcolati sullo stesso stream). Non si modifica a mano: si rigenera.
- Questo file (`JOBS.md`) si modifica solo dal Mac. Dal cluster si committano solo `.out`/`.err`
  (`git add results`), così non ci sono conflitti.

## Riepilogo

| Job ID | Data | Metodo | Commit | Variante | Dataset | Stato |
|---|---|---|---|---|---|---|
| 754425 | 2026-11-11 | latent-hole | a4cd7b2 | default (τ=1) + diagnostiche | 5 leggeri | completato (gnode01) |
| 751697 | 2026-11-10 | latent-hole | b6ef5ce | `--tau 100` | 5 leggeri | completato (gnode04) |
| 751696 | 2026-11-10 | latent-hole | b6ef5ce | default (τ=1) | 5 leggeri | completato (gnode03) |
| 749619 | 2026-11-09 | DOTA | c1cab9b | ufficiale | 4 | completato |
| 749583 | 2026-11-09 | TDA | c1cab9b | ufficiale | 4 | completato |
| 749477 | 2026-11-09 | TDA | 0a8da26 | ufficiale | 4 | fallito (`gdown` mancante) |

"4" = caltech101/dtd/eurosat/ucf101. "5 leggeri" = i 4 + oxford_flowers.

**Riproducibilità tra nodi.** La colonna DOTA di latent-hole coincide con DOTA ufficiale (749619,
gnode04) quando il job gira sullo **stesso nodo**: 751697 (gnode04) dà 94.16 / 62.90 / 72.56
identici, dtd 47.64 vs 47.70. Su gnode03 (751696) gli scarti sono fino a 0.4 (eurosat 63.28) e
cambia perfino CLIP zero-shot (dtd 44.44 vs 44.56): è non-determinismo hardware/driver tra nodi,
non il nostro codice (l'ipotesi fp16 vs fp32 era sbagliata). Conseguenza: confrontare metodi
**solo sullo stesso job** (le colonne `*_same_stream`) o sullo stesso nodo; differenze < 0.5 tra
job diversi non sono significative.

---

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

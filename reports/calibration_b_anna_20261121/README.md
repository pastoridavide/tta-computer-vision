# Calibrazione B — TDA-adaptive

ImageNet-C; ViT-B/16; 5000 immagini di base per seed; seed 0–4.
Continual: severità 5. Gradual: 1,3,5,3,1.
Griglia delta: 0.01, 0.025, 0.05, 0.1, 0.2.
Parametri fissi: lam0=0.0001, kappa=0.1, momentum=0.9.

Verifica precedente sui log superata per tutte le 50 combinazioni.
Confronto CLIP/TDA continual: manifest verificati per ogni seed e delta.
Selezione: media dei cinque seed per protocollo, poi media dei protocolli.
Valore selezionato nella griglia: delta=0.2.

Seed 2 gradual recuperato dal job 773760, successivamente fallito per RAM.
Seed 3 gradual: delta=0.05 dal job 775211; altri delta dal job 775840.
Seed 4 gradual: loader personale con un solo split in memoria; controllo di equivalenza iniziale su 100 immagini superato.
I tempi del loader modificato vanno distinti da quelli del loader originale.

Da integrare: baseline DOTA continual e CLIP/TDA/DOTA gradual condivise.

## Nomi dei log

I log sono pubblicati come drift_adapter_<JobID>.out/.err. Il contenuto originale e il JobID sono conservati. Gli script archiviati mantengono i percorsi usati durante i run.

| Prefisso originale | Prefisso pubblicato |
|---|---|
| adaptive_s0_776616 | drift_adapter_776616 |
| adaptive_s1_776617 | drift_adapter_776617 |
| adaptive_s3_775840 | drift_adapter_775840 |
| adaptive_s4_778330 | drift_adapter_778330 |
| memcheck_775211 | drift_adapter_775211 |

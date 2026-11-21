#!/usr/bin/env python3
"""Generate the synchronized Colab and Kaggle launch notebooks.

The notebooks are pure triggers: they download the datasets, write a run header into
`results/<method>_<RUN_ID>.out`, launch the method's entry point in one process (IPython `!`,
output copied to the .out/.err with tee); the result tables are rebuilt later, outside the
notebook, from the downloaded .out files. They contain no method logic. The two notebooks differ
only in WORK_DIR, DATA_DIR, the GPU help text and secret access.

    python notebooks/generate_notebooks.py
"""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def markdown(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.strip().splitlines(keepends=True),
    }


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.strip().splitlines(keepends=True),
    }


PLATFORMS = {
    "colab": {
        "title": "Google Colab",
        "node": "colab",
        "work_dir": "/content",
        "data_dir": "/content/data",
        "gpu_help": "Runtime → Cambia tipo di runtime → **GPU (T4)**.",
        "secret_code": """try:
    from google.colab import userdata
except Exception:
    userdata = None

def get_secret(name):
    try:
        return userdata.get(name) if userdata else None
    except Exception:
        return None""",
        "secret_help": (
            "Colab: icona 🔑 *Secrets* nella barra a sinistra → aggiungi `HF_TOKEN` "
            "(e `GITHUB_TOKEN` solo se il repository GitHub è privato) e abilita l'accesso al notebook."
        ),
    },
    "kaggle": {
        "title": "Kaggle",
        "node": "kaggle",
        "work_dir": "/kaggle/working",
        # scratch of the session: /kaggle/working keeps only ~20 GB (fMoW alone is ~15 GB)
        "data_dir": "/kaggle/temp/data",
        "gpu_help": "Settings → **Accelerator: GPU T4 x2** e **Internet: On**.",
        "secret_code": """try:
    from kaggle_secrets import UserSecretsClient
    secrets_client = UserSecretsClient()
except Exception:
    secrets_client = None

def get_secret(name):
    try:
        return secrets_client.get_secret(name) if secrets_client else None
    except Exception:
        return None""",
        "secret_help": (
            "Kaggle: *Add-ons → Secrets* → aggiungi `HF_TOKEN` e attivalo per il notebook "
            "(aggiungi `GITHUB_TOKEN` solo se il repository GitHub è privato)."
        ),
    },
}


INTRO = """
# Lancio di TDA / DOTA / drift-adapter su {title}

Il notebook non contiene logica dei metodi. Scegli in `RUNS` (cella 1) i metodi da eseguire, con
i loro dataset ed eventuali argomenti. Il notebook scarica una volta sola tutti i dataset
necessari, poi esegue i metodi uno dopo l'altro: per ognuno scrive in
`results/<metodo>_<RUN_ID>.out` un'intestazione (`date`, `node`, `commit`, `datasets`/`args`, GPU),
lancia lo script del metodo e manda stdout nel `.out` e stderr nel `.err` (oltre che nella cella).
Le tabelle dei risultati si rigenerano poi in locale dai `.out` scaricati.

| metodo | script lanciato | dataset di default |
|---|---|---|
| `tda` | `tda/tda_runner.py` | `caltech101/dtd/eurosat/ucf101` |
| `dota` | `dota/dota.py` | `caltech101/dtd/eurosat/ucf101` |
| `drift_adapter` | `drift-adapter/drift_adapter_runner.py` | `cifar10c` |

Ogni metodo processa tutti i suoi dataset in un solo processo, uno dopo l'altro.

**Prima di partire:** {gpu_help} Poi usa *Run all*.

Tutti i dataset vengono scaricati (cella 5) prima di lanciare i metodi e cancellati alla fine
della cella 6 (anche in caso di errore): controlla tu lo spazio su disco e la durata della sessione.
Un metodo che fallisce non ferma i successivi; un download fallito ferma il notebook.
Una run interrotta non si riprende: rilancia le celle 5 e 6 (la 6 crea un nuovo `RUN_ID`).
Al termine scarica i `results/<metodo>_<RUN_ID>.out` e `.err` (i percorsi sono stampati in fondo).
"""


DATASET_TABLE = """
## 1. Configurazione

Componi `RUNS` nella cella qui sotto: una chiave per ogni metodo da eseguire, con `datasets`
(nomi della colonna a sinistra; assente = default del metodo) e `args` (solo drift_adapter).
La cella successiva contiene solo impostazioni fisse e controlli. Un dataset usato da più metodi
viene scaricato una volta sola: lo spazio su disco è quello dell'unione dei dataset.

**TDA / DOTA** (immagini = split di test processato, una volta per dataset)

| nome | dataset | immagini | download ≈ disco |
|---|---|---:|---:|
| `caltech101` | Caltech-101 | 2.465 | 0,14 GB |
| `dtd` | DTD | 1.692 | 0,63 GB |
| `eurosat` | EuroSAT | 8.100 | 0,09 GB |
| `fgvc` | FGVC-Aircraft | 3.333 | 2,75 GB |
| `food101` | Food-101 | 30.300 | 5,0 GB |
| `oxford_flowers` | Oxford Flowers | 2.463 | 0,35 GB |
| `oxford_pets` | Oxford Pets | 3.669 | 0,81 GB |
| `stanford_cars` | Stanford Cars | 8.041 | 1,96 GB |
| `sun397` | SUN397 | 19.850 | 39,1 GB |
| `ucf101` | UCF101 | 3.783 | 0,13 GB |
| `I` | ImageNet (val) | 50.000 | 6,7 GB |
| `A` | ImageNet-A | 7.500 | 0,68 GB |
| `V` | ImageNet-V2 | 10.000 | 2,51 GB |
| `R` | ImageNet-R | 30.000 | 2,09 GB |
| `S` | ImageNet-Sketch | 50.889 | 7,6 GB |

Dataset di default: tda/dota `caltech101/dtd/eurosat/ucf101` (≈ 16.000 immagini, ≈ 1 GB).

**drift_adapter** (corruzioni: severity 5, 15 corruzioni; fMoW: 16 anni 2002 → 2017)

| nome | dataset | immagini per metodo (protocollo `continual` di default) | disco |
|---|---|---:|---:|
| `cifar10c` | CIFAR-10-C | 150.000 (15 × 10.000) | ≈ 2,3 GB |
| `cifar100c` | CIFAR-100-C | 150.000 (15 × 10.000) | ≈ 2,3 GB |
| `imagenetc` | ImageNet-C | 750.000 (15 × 50.000) | ≈ 10,6 GB |
| `fmow` | fMoW (Wild-Time, anni come domini) | 141.696 (tutte le immagini di ogni anno) | ≈ 15 GB (stima) |

fMoW: su Kaggle conviene aggiungere come input un proprio Kaggle Dataset privato con
`fmow_v1.1/fmow.pkl` e `fmow_v1.1/images/` (vedi `drift-adapter/README.md`): viene solo collegato,
niente download e niente cancellazione a fine run. Altrimenti (Colab, o Kaggle senza input) il
notebook scarica il pickle di Wild-Time da Google Drive e legge in streaming il tar WILDS (≈ 54 GB
di download, senza salvarlo), estraendo solo i PNG che servono. `['--n-per-domain', '200']` limita
ogni anno a 200 immagini (smoke test); `gradual` non si applica (niente severity).

Di default drift_adapter esegue 6 metodi sullo stesso stream: famiglia TDA (`clip, tda, tda-decay,
tda-adaptive`) e famiglia DOTA (`dota, dota-decay`, solo ViT-B/16, il backbone usato dal notebook).
Il totale è circa 6 × la colonna immagini (i metodi DOTA sono ≈ 1,5 volte più lenti di quelli TDA).
Si riduce con `args`, es. `['--methods', 'tda,tda-adaptive']`, `['--methods', 'dota,dota-decay']`
(solo la famiglia DOTA) o `['--n-per-domain', '2000']` (= 15 × 2.000 immagini per metodo). Gli
iperparametri dei config si cambiano con `--set`, es. `['--set', 'dota.rho=0.01',
'retention.dota-decay.memory=2000']`; i nostri parametri di retention si esplorano uno alla volta
con `--grid`, es. `['--grid', 'tda-decay', 'lam0=[1e-4,3e-3]']` (una passata in più per valore).

drift_adapter accetta anche i dataset della tabella precedente: stream a dominio singolo nell'ordine
di TDA (lì `--grid` non si applica, girano solo i metodi base).
"""


CONFIG = """
# Un'entrata per ogni metodo da eseguire, nell'ordine scritto. Chiavi: 'tda', 'dota',
# 'drift_adapter'. Per ogni metodo, entrambe opzionali:
#   'datasets': lista di dataset (assente o None = dataset di default del metodo)
#   'args':     argomenti aggiunti al comando (solo drift_adapter)
RUNS = {
    'tda':  {'datasets': ['eurosat', 'dtd']},
    'dota': {'datasets': ['eurosat', 'dtd']},
    # 'drift_adapter': {'datasets': ['cifar10c'], 'args': ['--protocol', 'recurring', '--rounds', '3']},
    # oppure solo la famiglia DOTA, con un override del config:
    # 'drift_adapter': {'datasets': ['cifar10c'], 'args': ['--methods', 'dota,dota-decay',
    #                                                      '--set', 'retention.dota-decay.memory=2000']},
}
"""


SETTINGS = """
# Impostazioni fisse e controlli: non serve modificarle.
REPO_URL = 'https://github.com/pastoridavide/tta-computer-vision.git'
BRANCH = 'main'

NODE = '{node}'  # riga "node:" dell'intestazione
WORK_DIR = '{work_dir}'
REPO_DIR = f'{{WORK_DIR}}/tta-computer-vision'
DATA_DIR = '{data_dir}'
HF_CACHE_DIR = f'{{WORK_DIR}}/hf_dataset_cache'

# Dataset di default di ogni metodo: usati quando 'datasets' manca o è None.
DEFAULT_DATASETS = {{
    'tda': ['caltech101', 'dtd', 'eurosat', 'ucf101'],
    'dota': ['caltech101', 'dtd', 'eurosat', 'ucf101'],
    'drift_adapter': ['cifar10c'],
}}

# Chiavi accettate dai loader: TDA/DOTA (CoOp + OOD); drift-adapter accetta anche le CTTA.
BENCHMARK_DATASETS = ['caltech101', 'dtd', 'eurosat', 'fgvc', 'food101', 'oxford_flowers',
                      'oxford_pets', 'stanford_cars', 'sun397', 'ucf101', 'I', 'A', 'V', 'R', 'S']
DRIFT_DATASETS = ['cifar10c', 'cifar100c', 'imagenetc', 'fmow']


def uses_flag(args, flag):
    \"\"\"True if args set `flag`, also as --flag=value or as an argparse abbreviation (--datas).\"\"\"
    names = [a.split('=')[0] for a in args if a.startswith('--')]
    return any(len(name) > len('--data') and flag.startswith(name) for name in names)


assert isinstance(RUNS, dict) and RUNS, 'RUNS deve essere un dizionario non vuoto'
PLAN = []  # (metodo, dataset, args) nell'ordine di RUNS
for method, spec in RUNS.items():
    assert method in DEFAULT_DATASETS, f'Metodo non valido: {{method!r}} (validi: {{list(DEFAULT_DATASETS)}})'
    spec = spec or {{}}
    assert isinstance(spec, dict), f'{{method}}: il valore deve essere un dizionario'
    extra = set(spec) - {{'datasets', 'args'}}
    assert not extra, f'{{method}}: chiavi non valide {{sorted(extra)}} (valide: datasets, args)'
    datasets = spec.get('datasets') or DEFAULT_DATASETS[method]
    args = spec.get('args') or []
    assert isinstance(datasets, list) and all(isinstance(d, str) for d in datasets), \\
        f'{{method}}: datasets deve essere una lista di stringhe'
    assert isinstance(args, list) and all(isinstance(a, str) for a in args), \\
        f'{{method}}: args deve essere una lista di stringhe'
    if method in ('tda', 'dota'):
        assert not args, f'{{method}} non accetta argomenti extra: togli args'
    if method == 'drift_adapter':
        assert not uses_flag(args, '--dataset'), 'drift_adapter: scegli i dataset con datasets, non con args'
        unknown = set(datasets) - set(DRIFT_DATASETS + BENCHMARK_DATASETS)
    else:
        unknown = set(datasets) - set(BENCHMARK_DATASETS)
    assert not unknown, f'Dataset non supportati da {{method}}: {{sorted(unknown)}}'
    PLAN.append((method, datasets, args))

# Unione dei dataset di tutti i metodi: scaricati una volta sola, cancellati a fine run.
DATASETS = list(dict.fromkeys(d for _, datasets, _ in PLAN for d in datasets))
for method, datasets, args in PLAN:
    print(f'{{method:12}} datasets={{"/".join(datasets)}}  args={{args}}')
print(f'\\nDa scaricare: {{"/".join(DATASETS)}}')
"""


GPU_CHECK = """
import subprocess

# nvidia-smi invece di torch: nulla deve importare numpy prima della cella 4.
gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
                     capture_output=True, text=True)
assert gpu.returncode == 0, 'Nessuna GPU: attivala nelle impostazioni del notebook.'
print(gpu.stdout, end='')
"""


CLONE = """
{secret_code}

GITHUB_TOKEN = get_secret('GITHUB_TOKEN')
HF_TOKEN = get_secret('HF_TOKEN')

import os
import subprocess

if 'I' in DATASETS and not HF_TOKEN:
    raise RuntimeError('ImageNet (I) richiede il secret HF_TOKEN: aggiungilo ai Secrets.')

url = REPO_URL
if GITHUB_TOKEN:
    url = REPO_URL.replace('https://', f'https://{{GITHUB_TOKEN}}@')

if os.path.isdir(REPO_DIR):
    subprocess.run(['git', '-C', REPO_DIR, 'pull', '--ff-only'], check=True)
else:
    subprocess.run(['git', 'clone', '--depth', '1', '-b', BRANCH, url, REPO_DIR], check=True)

print(subprocess.run(['git', '-C', REPO_DIR, 'log', '--oneline', '-1'],
                     capture_output=True, text=True, check=True).stdout.strip())
"""


PIP = """
import subprocess
import sys

# Il PyTorch della piattaforma resta quello preinstallato; numpy fissato a 1.26.4.
NUMPY = 'numpy==1.26.4' if sys.version_info < (3, 13) else 'numpy<2.5'
PACKAGES = [NUMPY, 'scipy', 'scikit-learn', 'pyarrow', 'ftfy', 'regex', 'tqdm', 'pyyaml',
            'sortedcontainers', 'wandb', 'gdown', 'huggingface_hub', 'datasets']
if 'numpy' in sys.modules:
    print('ATTENZIONE: numpy era già importato nel kernel; dopo questa cella riavvia la sessione '
          'e riesegui il notebook dall\\'inizio.')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *PACKAGES], check=True)
"""


DOWNLOADS = r'''
import os
import re
import shutil
import tarfile
import urllib.request
from functools import partial
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

Path(DATA_DIR).mkdir(parents=True, exist_ok=True)

# nome nel codice -> repository Hugging Face koorye, parti dell'archivio, cartella estratta attesa
KOORYE_SOURCES = {
    'caltech101':    ('koorye/Caltech-101', ['caltech-101.tar.gz'], 'caltech-101'),
    'dtd':           ('koorye/Describable-Textures-Dataset', ['dtd.tar.gz'], 'dtd'),
    'eurosat':       ('koorye/EuroSAT', ['eurosat.tar.gz'], 'eurosat'),
    'fgvc':          ('koorye/FGVC-Aircraft', ['aa', 'ab'], 'fgvc_aircraft'),
    'food101':       ('koorye/Food-101', ['aa', 'ab', 'ac'], 'food-101'),
    'oxford_flowers':('koorye/Oxford-Flowers', ['oxford_flowers.tar.gz'], 'oxford_flowers'),
    'oxford_pets':   ('koorye/Oxford-Pets', ['oxford_pets.tar.gz'], 'oxford_pets'),
    'stanford_cars': ('koorye/Stanford-Cars', ['stanford_cars.tar.gz'], 'stanford_cars'),
    'sun397':        ('koorye/SUN397', [f'a{chr(i)}' for i in range(ord('a'), ord('s') + 1)], 'sun397'),
    'ucf101':        ('koorye/UCF101', ['ucf101.tar.gz'], 'ucf101'),
    'A':             ('koorye/ImageNet-Adversarial', ['imagenet-adversarial.tar.gz'], 'imagenet-adversarial'),
    'V':             ('koorye/ImageNet-V2', ['imagenetv2.tar.gz'], 'imagenetv2'),
    'R':             ('koorye/ImageNet-Rendition', ['imagenet-rendition.tar.gz'], 'imagenet-rendition'),
    'S':             ('koorye/ImageNet-Sketch', ['aa', 'ab', 'ac', 'ad'], 'imagenet-sketch'),
}

# drift-adapter: CIFAR-C da Zenodo (tar non compresso), ImageNet-C severity 5 dal mirror HF in parquet
CIFAR_C_SOURCES = {
    'cifar10c':  ('https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1', 'CIFAR-10-C'),
    'cifar100c': ('https://zenodo.org/records/3555552/files/CIFAR-100-C.tar?download=1', 'CIFAR-100-C'),
}
CIFAR_C_EXTRA = ['speckle_noise', 'gaussian_blur', 'spatter', 'saturate']  # nessun protocollo le usa
IMAGENET_C_REPO = 'WNJXYK/TTA-ImageNet-C'
CORRUPTIONS = [  # le 15 di drift-adapter/ctta_datasets/corruptions.py
    'gaussian_noise', 'shot_noise', 'impulse_noise',
    'defocus_blur', 'glass_blur', 'motion_blur', 'zoom_blur',
    'snow', 'frost', 'fog',
    'brightness', 'contrast', 'elastic_transform', 'pixelate', 'jpeg_compression',
]

# fMoW: pickle Wild-Time da Google Drive, PNG di WILDS fmow_v1.1 dal tar su Hugging Face
FMOW_PKL_ID = '1s_xtf2M5EC7vIFhNv_OulxZkNvrVwIm3'
FMOW_TAR_URL = ('https://huggingface.co/datasets/pangwei/wilds-fmow/resolve/'
                '401e7c233898df2005ad4c680720407912f30854/fmow_v1.1.tar.gz')
FMOW_PNG = re.compile(r'(?:^|/)images/rgb_img_(\d+)\.png$')

if 'I' in DATASETS:
    try:
        HfApi().dataset_info('ILSVRC/imagenet-1k', token=HF_TOKEN)
    except Exception as exc:
        raise RuntimeError(
            'HF_TOKEN non può leggere ILSVRC/imagenet-1k: controlla account, accesso accettato e token.'
        ) from exc
    print('Accesso Hugging Face a ILSVRC/imagenet-1k: OK')


def _extract(fileobj, folder):
    """Extract a .tar / .tar.gz stream into DATA_DIR; on failure remove the half-extracted folder,
    so that a folder that exists is always complete."""
    try:
        with tarfile.open(fileobj=fileobj, mode='r|*') as archive:  # r|* = gz o non compresso
            archive.extractall(DATA_DIR, filter='data')  # filter: niente percorsi fuori da DATA_DIR
    except BaseException:
        shutil.rmtree(Path(DATA_DIR, folder), ignore_errors=True)
        raise
    if not Path(DATA_DIR, folder).is_dir():
        raise FileNotFoundError(f'archivio estratto ma cartella {folder} non trovata')


def ensure_imagenet():
    """Stream the gated HF validation split into the layout expected by every method."""
    import torch
    from datasets import Image, load_dataset

    target = Path(DATA_DIR, 'imagenet')
    images_root = target / 'images'
    val_root = images_root / 'val'
    marker = target / '.validation_complete'
    meta_file = images_root / 'meta.bin'
    if marker.is_file() and meta_file.is_file():
        print(f'I: validation ImageNet già pronta in {target}')
        return target

    print('I: streaming delle 50.000 immagini validation da ILSVRC/imagenet-1k...')
    stream = load_dataset(
        'ILSVRC/imagenet-1k',
        split='validation',
        streaming=True,
        token=HF_TOKEN,
        cache_dir=HF_CACHE_DIR,
    )
    label_feature = stream.features['label']
    stream = stream.cast_column('image', Image(decode=False))

    val_root.mkdir(parents=True, exist_ok=True)
    folder_to_classes = {}
    for label in range(1000):
        folder = f'{label:04d}'
        class_names = tuple(name.strip() for name in label_feature.int2str(label).split(','))
        folder_to_classes[folder] = class_names
        (val_root / folder).mkdir(exist_ok=True)

    seen = 0
    for index, sample in enumerate(stream):
        seen = index + 1
        label = int(sample['label'])
        destination = val_root / f'{label:04d}' / f'ILSVRC2012_val_{seen:08d}.JPEG'
        if not destination.is_file():
            image = sample['image']
            payload = image.get('bytes') if isinstance(image, dict) else None
            if payload is None:
                raise RuntimeError(f'Immagine ImageNet {seen} priva dei byte nel parquet')
            destination.write_bytes(bytes(payload))
        if seen % 1000 == 0:
            print(f'  ImageNet validation: {seen}/50000')

    if seen != 50000:
        raise RuntimeError(f'Validation ImageNet incompleta: trovate {seen} immagini invece di 50000')

    # torchvision.datasets.ImageNet (tda/) richiede meta.bin; ImageFolder (dota/)
    # usa solo le cartelle. Le cartelle numeriche mantengono lo stesso ordine 0..999 delle label
    # Hugging Face e della lista classi usata da CLIP.
    torch.save((folder_to_classes, []), meta_file)
    marker.write_text('50000\n')
    print(f'I: validation ImageNet pronta in {target}')
    return target


def ensure_koorye(dataset):
    repo_id, parts, folder = KOORYE_SOURCES[dataset]
    target = Path(DATA_DIR, folder)
    if target.is_dir():
        print(f'{dataset}: già presente in {target}')
        return target

    print(f'{dataset}: download ed estrazione...')
    archive = Path(DATA_DIR, f'{folder}.tar')
    try:
        # archivi in più parti (aa, ab, ...): concatenate in un solo file, poi estratte
        with open(archive, 'wb') as joined:
            for part in parts:
                print(f'  download {repo_id}/{part}')
                path = hf_hub_download(repo_id, part, repo_type='dataset', cache_dir=HF_CACHE_DIR)
                with open(path, 'rb') as f:
                    shutil.copyfileobj(f, joined)
                shutil.rmtree(HF_CACHE_DIR, ignore_errors=True)
        with open(archive, 'rb') as f:
            _extract(f, folder)
    finally:
        archive.unlink(missing_ok=True)
        shutil.rmtree(HF_CACHE_DIR, ignore_errors=True)

    print(f'{dataset}: pronto in {target}')
    return target


def ensure_cifar_c(dataset):
    """Stream the Zenodo tar and extract it while downloading (no copy of the archive on disk)."""
    url, folder = CIFAR_C_SOURCES[dataset]
    target = Path(DATA_DIR, folder)
    if target.is_dir():
        print(f'{dataset}: già presente in {target}')
        return target

    print(f'{dataset}: download ed estrazione da Zenodo...')
    with urllib.request.urlopen(url) as response:
        _extract(response, folder)
    for corruption in CIFAR_C_EXTRA:
        Path(target, f'{corruption}.npy').unlink(missing_ok=True)
    print(f'{dataset}: pronto in {target} ({len(list(target.iterdir()))} file)')
    return target


def ensure_imagenet_c():
    """One parquet per corruption (severity 5): complete only when all 15 are on disk."""
    target = Path(DATA_DIR, 'imagenet-c')
    for corruption in CORRUPTIONS:
        filename = f'data/{corruption}/severity_5/data-00000.parquet'
        if Path(target, filename).is_file():
            print(f'imagenetc: {corruption} già presente')
            continue
        print(f'  download {IMAGENET_C_REPO}/{filename}')
        try:
            hf_hub_download(IMAGENET_C_REPO, filename, repo_type='dataset', local_dir=target,
                            cache_dir=HF_CACHE_DIR)
        finally:
            shutil.rmtree(HF_CACHE_DIR, ignore_errors=True)
    print(f'imagenetc: pronto in {target}')
    return target


def _kaggle_input(*parts):
    # primo <cartella>/<parts> sotto /kaggle/input (le cartelle images/ non vengono esplorate)
    for folder, dirs, _ in os.walk('/kaggle/input'):
        dirs[:] = sorted(d for d in dirs if d != 'images')
        if Path(folder, *parts).is_file():
            return Path(folder, *parts)


def _fmow_ids(pkl):
    # id WILDS di Wild-Time mode 2, tutti gli anni (il pickle lo valida il runner, prima di CLIP)
    import pickle
    with open(pkl, 'rb') as f:
        data = pickle.load(f)
    return {int(i) for year in range(16) for i in data[year][2]['image_idxs']}


def ensure_fmow():
    # Input Kaggle con fmow_v1.1/ completo: solo collegato. Altrimenti fmow.pkl da Google Drive (o
    # da un input Kaggle) e i PNG di mode 2 letti in streaming dal tar WILDS (≈ 54 GB, mai salvato).
    # Ogni PNG passa da .part + os.replace (tarfile solleva ReadError su un membro troncato): tutti
    # i PNG presenti = completo; rilanciare la cella riprende.
    target = Path(DATA_DIR, 'fmow_v1.1')
    mounted = _kaggle_input('fmow_v1.1', 'fmow.pkl')
    if mounted and all(Path(mounted.parent, 'images', f'rgb_img_{i}.png').is_file() for i in _fmow_ids(mounted)):
        if not target.is_dir():
            target.symlink_to(mounted.parent, target_is_directory=True)
        print(f'fmow: dataset montato {mounted.parent}, collegato in {target}')
        return target
    images, pkl = target / 'images', target / 'fmow.pkl'
    images.mkdir(parents=True, exist_ok=True)
    if not pkl.is_file():
        import gdown
        try:
            gdown.download(id=FMOW_PKL_ID, output=f'{pkl}.part', quiet=True)
            os.replace(f'{pkl}.part', pkl)
        except Exception as exc:
            copy = _kaggle_input('fmow.pkl')
            if not copy:
                raise RuntimeError(f'fmow: Google Drive non dà fmow.pkl ({exc!r}): aggiungilo come input '
                                   f'Kaggle o copialo in {pkl}, poi rilancia') from exc
            shutil.copyfile(copy, pkl)
    missing = {i for i in _fmow_ids(pkl) if not (images / f'rgb_img_{i}.png').is_file()}
    if missing:
        print(f'fmow: {len(missing)} PNG da estrarre in streaming dal tar WILDS...')
        with urllib.request.urlopen(FMOW_TAR_URL) as response, tarfile.open(fileobj=response, mode='r|gz') as tar:
            for member in tar:
                match = FMOW_PNG.search(member.name)
                if not (member.isreg() and match and int(match.group(1)) in missing):
                    continue
                i = int(match.group(1))           # percorso costruito dall'id: niente path traversal
                part = images / f'rgb_img_{i}.png.part'
                with tar.extractfile(member) as src, open(part, 'wb') as out:
                    shutil.copyfileobj(src, out)
                os.replace(part, images / f'rgb_img_{i}.png')
                missing.discard(i)
                if not missing:
                    break                         # tutto estratto: il resto del tar non serve
    if missing:
        raise RuntimeError(f'fmow: {len(missing)} PNG non estratti: rilancia la cella (riprende)')
    print(f'fmow: pronto in {target}')
    return target


# dataset -> (funzione di download, cartella estratta da cancellare a fine run)
DOWNLOADS = {
    'I': (ensure_imagenet, 'imagenet'),
    **{name: (partial(ensure_koorye, name), folder)
       for name, (_, _, folder) in KOORYE_SOURCES.items()},
    **{name: (partial(ensure_cifar_c, name), folder)
       for name, (_, folder) in CIFAR_C_SOURCES.items()},
    'imagenetc': (ensure_imagenet_c, 'imagenet-c'),
    'fmow': (ensure_fmow, 'fmow_v1.1'),
}
missing = set(DATASETS) - DOWNLOADS.keys()
assert not missing, f'Dataset senza download configurato: {sorted(missing)}'


def cleanup_data():
    for dataset in DATASETS:
        target = Path(DATA_DIR, DOWNLOADS[dataset][1])
        if target.is_symlink():   # dataset montato (input Kaggle): si toglie solo il collegamento
            target.unlink()
            print(f'{dataset}: collegamento rimosso ({target}), dati montati intatti')
        elif target.is_dir():
            shutil.rmtree(target)
            print(f'{dataset}: dati estratti rimossi ({target})')
    shutil.rmtree(HF_CACHE_DIR, ignore_errors=True)


# Tutti i dataset di tutti i metodi, una volta sola: un download fallito ferma il notebook.
for dataset in DATASETS:
    DOWNLOADS[dataset][0]()
'''


RUN = r'''
import os
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# Nuova run a ogni esecuzione: <metodo>_<14 cifre>, come <metodo>_<jobID> dei job del cluster.
RUN_ID = datetime.now().strftime('%Y%m%d%H%M%S')
DATA_ROOT = f'{DATA_DIR}/'
# Ereditate dai processi dei metodi. WANDB_MODE: tda_runner chiama sempre wandb.log;
# SLURM_CPUS_PER_TASK: worker dei DataLoader di drift-adapter (ctta_datasets/loader.py).
os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONUNBUFFERED='1',
                  WANDB_MODE='disabled', SLURM_CPUS_PER_TASK='6')

DOTA_CODE = """
import logging, runpy, sys
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                    handlers=[logging.StreamHandler(sys.stdout)])
sys.argv = ['dota.py'] + sys.argv[1:]
runpy.run_path('dota.py', run_name='__main__')
"""


def build_command(method, datasets, args):
    # (cartella del metodo, comando): gli stessi argomenti dei job del cluster.
    joined = '/'.join(datasets)
    if method == 'tda':
        return 'tda', [sys.executable, 'tda_runner.py', '--config', 'configs', '--wandb-log',
                       '--datasets', joined, '--backbone', 'ViT-B/16', '--data-root', DATA_ROOT]
    if method == 'dota':
        # dota.py scrive solo con logging su un file: il logging va prima mandato su stdout
        return 'dota', [sys.executable, '-c', DOTA_CODE, '--config', 'configs/vit', '--log-path',
                        '../results', '--datasets', joined, '--backbone', 'ViT-B/16',
                        '--data-root', DATA_ROOT]
    return 'drift-adapter', [sys.executable, 'drift_adapter_runner.py', '--datasets', joined,
                             '--protocol', 'continual', '--data-root', DATA_ROOT,
                             '--backbone', 'ViT-B/16', '--log-path', '', *args]


def header_for(method, datasets, args):
    # Intestazione come nei job del cluster (prime 12 righe).
    date_line = subprocess.run(['date'], capture_output=True, text=True).stdout.strip()
    commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=REPO_DIR,
                            capture_output=True, text=True).stdout.strip()
    gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
                         capture_output=True, text=True).stdout
    second = f'args:     {" ".join(args)}' if method == 'drift_adapter' else f'datasets: {"/".join(datasets)}'
    return f'date:     {date_line}\nnode:     {NODE}\ncommit:   {commit}\n{second}\n{gpu}\n'


print(f'RUN_ID = {RUN_ID}\n')
OUT_PATHS = []
STATUS = {}
try:
    # I metodi uno dopo l'altro, ognuno con il proprio .out/.err. Un metodo fallito non
    # ferma i successivi.
    for method, datasets, args in PLAN:
        out_path = Path(REPO_DIR, 'results', f'{method}_{RUN_ID}.out')
        err_path = out_path.with_suffix('.err')
        OUT_PATHS.append(out_path)
        cwd, command = build_command(method, datasets, args)
        header = header_for(method, datasets, args)
        out_path.write_text(header)
        err_path.write_text('')
        shown = ('dota.py (logging su stdout) ' + shlex.join(command[3:]) if method == 'dota'
                 else shlex.join(command[1:]))
        print(f'\n========== {method} ==========\n{header}$ cd {cwd} && python {shown}\n')
        # ! di IPython mostra l'output in diretta; tee lo copia in coda al .out (stdout) e al .err
        # (stderr). pipefail: il codice di uscita è quello del metodo, non quello di tee.
        line = (f'cd {shlex.quote(str(Path(REPO_DIR, cwd)))} && {shlex.join(command)} '
                f'2> >(tee -a {shlex.quote(str(err_path))} >&2) | tee -a {shlex.quote(str(out_path))}')
        get_ipython().system(f'bash -o pipefail -c {shlex.quote(line)}')
        code = get_ipython().user_ns.get('_exit_code')
        STATUS[method] = 'ok' if code == 0 else f'errore (codice {code})'
        print(f'\n{method}: {STATUS[method]}')
finally:
    cleanup_data()

print('\nEsito:')
for method, _, _ in PLAN:
    print(f'  {method:12} {STATUS.get(method, "non eseguito")}')
print('File da scaricare (vanno in results/):')
for out_path in OUT_PATHS:
    print(f'  {out_path}\n  {out_path.with_suffix(".err")}')
'''



def build_notebook(platform: str) -> dict:
    p = PLATFORMS[platform]
    cells = [
        markdown(INTRO.format(title=p["title"], gpu_help=p["gpu_help"])),
        markdown(DATASET_TABLE),
        code(CONFIG),
        code(SETTINGS.format(node=p["node"], work_dir=p["work_dir"], data_dir=p["data_dir"])),
        markdown("## 2. Controllo GPU"),
        code(GPU_CHECK),
        markdown(
            f"""
## 3. Clone del repository e secrets

`HF_TOKEN` serve solo per ImageNet (`I`): bisogna aver accettato i termini di
`ILSVRC/imagenet-1k` su Hugging Face. Il token GitHub serve soltanto se il repository è privato.
{p["secret_help"]}
"""
        ),
        code(CLONE.format(secret_code=p["secret_code"])),
        markdown(
            """
## 4. Dipendenze

Non usiamo `requirements.txt`, che contiene versioni obsolete: installiamo i pacchetti necessari
(con `numpy==1.26.4`) sopra il PyTorch della piattaforma.
"""
        ),
        code(PIP),
        markdown(
            """
## 5. Download dei dataset

Scarica tutti i dataset di `RUNS`, nel layout atteso dai loader del repo. TDA/DOTA: archivi
CoOp del mirror Hugging Face `koorye` (gli archivi in più parti sono concatenati e poi estratti)
e la validation di ImageNet da `ILSVRC/imagenet-1k`. drift-adapter: CIFAR-10-C e CIFAR-100-C da
Zenodo (estratti durante il download, senza le 4 corruzioni extra) e ImageNet-C severity 5 dal
mirror Hugging Face `WNJXYK/TTA-ImageNet-C` (un parquet per corruzione). fMoW: un Kaggle Dataset
montato con `fmow_v1.1/` completo viene solo collegato; altrimenti `fmow.pkl` di Wild-Time da Google
Drive e i PNG letti in streaming dal tar WILDS (solo quelli che servono, con ripresa).
Un dataset già presente non viene riscaricato; un'estrazione fallita cancella la sua cartella.
"""
        ),
        code(DOWNLOADS),
        markdown(
            """
## 6. Run

Per ogni metodo scrive l'intestazione nel `.out` e lancia il suo script: l'output si vede qui in
diretta e finisce anche nel `.out` (stdout) e nel `.err` (stderr). Alla fine, anche in caso di
errore o interruzione, i dati estratti e la cache Hugging Face vengono cancellati. In fondo stampa
i percorsi dei `.out`/`.err` da scaricare.
"""
        ),
        code(RUN),
    ]

    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


if __name__ == "__main__":
    for platform in PLATFORMS:
        path = ROOT / f"test_{platform}.ipynb"
        path.write_text(json.dumps(build_notebook(platform), indent=1, ensure_ascii=False) + "\n")
        print(f"wrote {path}")

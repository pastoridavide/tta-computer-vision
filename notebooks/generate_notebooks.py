#!/usr/bin/env python3
"""Generate the synchronized Colab and Kaggle launch notebooks.

The notebooks are pure triggers: they download the datasets, write a run header into
`results/<method>_<RUN_ID>.out`, launch the method's entry point in one process and leave the
parsing to `cluster/collect_results.py`. They contain no method logic. The two notebooks differ
only in WORK_DIR, the GPU help text and secret access.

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
# Lancio di TDA / DOTA / latent-hole / drift-adapter su {title}

Il notebook non contiene logica dei metodi. Scegli in `RUNS` (cella 1) i metodi da eseguire, con
i loro dataset ed eventuali argomenti. Il notebook scarica una volta sola tutti i dataset
necessari, poi esegue i metodi uno dopo l'altro: per ognuno scrive in
`results/<metodo>_<RUN_ID>.out` un'intestazione (`date`, `node`, `commit`, `datasets`/`args`, GPU),
lancia lo script del metodo e manda stdout nel `.out` e stderr nel `.err` (oltre che nella cella).
Il riepilogo finale lo produce lo script di riepilogo del repo.

| metodo | script lanciato | dataset di default |
|---|---|---|
| `tda` | `tda/tda_runner.py` | `caltech101/dtd/eurosat/ucf101` |
| `dota` | `dota/dota.py` | `caltech101/dtd/eurosat/ucf101` |
| `latent_hole` | `latent-hole/latent_hole_runner.py` | `caltech101/dtd/eurosat/oxford_flowers/ucf101/oxford_pets/fgvc/stanford_cars/food101/A/R` |
| `drift_adapter` | `drift-adapter/drift_adapter_runner.py` | `cifar10c` |

TDA, DOTA e latent-hole processano tutti i loro dataset in un solo processo; drift_adapter ne accetta uno per
processo, quindi con più dataset lancia un processo per ciascuno, tutti nello stesso `.out`.

**Prima di partire:** {gpu_help} Poi usa *Run all*.

Tutti i dataset vengono scaricati prima di lanciare i metodi e cancellati alla fine (anche in
caso di errore): controlla tu lo spazio su disco e la durata della sessione. Un metodo che fallisce
non ferma i successivi; un download fallito ferma la run.
Una run interrotta non si riprende: rilancia la cella 6, che crea un nuovo `RUN_ID`.
Al termine scarica i `results/<metodo>_<RUN_ID>.out` e `.err` (i percorsi sono stampati in fondo).
"""


DATASET_TABLE = """
## 1. Configurazione

Componi `RUNS` nella cella qui sotto: una chiave per ogni metodo da eseguire, con `datasets`
(nomi della colonna a sinistra; assente = default del metodo) e `args` (solo latent_hole e drift_adapter).
La cella successiva contiene solo impostazioni fisse e controlli. Un dataset usato da più metodi
viene scaricato una volta sola: lo spazio su disco è quello dell'unione dei dataset.

**TDA / DOTA / latent-hole** (immagini = split di test processato, una volta per dataset)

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

Dataset di default: tda/dota `caltech101/dtd/eurosat/ucf101` (≈ 16.000 immagini, ≈ 1 GB);
latent_hole 11 dataset (cross-domain senza `sun397`, più `A` e `R`) (≈ 101.000 immagini, ≈ 14,6 GB).
latent-hole su `A`/`R` usa 64 viste AugMix per immagine: molto più lento degli altri.

**drift_adapter** (severity 5, 15 corruzioni)

| nome | dataset | immagini per metodo (protocollo `continual` di default) | disco |
|---|---|---:|---:|
| `cifar10c` | CIFAR-10-C | 150.000 (15 × 10.000) | ≈ 2,3 GB |
| `cifar100c` | CIFAR-100-C | 150.000 (15 × 10.000) | ≈ 2,3 GB |
| `imagenetc` | ImageNet-C | 750.000 (15 × 50.000) | ≈ 10,6 GB |

Di default drift_adapter esegue 9 metodi sullo stesso stream: famiglia TDA (`clip, tda, fifo,
decay, adaptive, oracle`) e famiglia DOTA (`dota, dota-decay, dota-oracle`, solo ViT-B/16, il
backbone usato dal notebook). Il totale è circa 9 × la colonna immagini (≈ 1,5 × il tempo dei soli
6 metodi TDA). Si riduce con `args`, es. `['--methods', 'tda,adaptive']`,
`['--methods', 'dota,dota-decay,dota-oracle']` (solo la famiglia DOTA) o
`['--n-per-domain', '2000']` (= 15 × 2.000 immagini per metodo). Gli iperparametri dei config si
cambiano con `--set`, es. `['--set', 'dota.rho=0.01', 'retention.dota-decay.memory=2000']`.

drift_adapter accetta anche i dataset della tabella precedente: stream a dominio singolo nell'ordine
di TDA, senza `oracle` e `dota-oracle` (nessun cambio di dominio, sarebbero uguali a `tda` / `dota`).
"""


CONFIG = """
# Un'entrata per ogni metodo da eseguire, nell'ordine scritto. Chiavi: 'tda', 'dota',
# 'latent_hole', 'drift_adapter'. Per ogni metodo, entrambe opzionali:
#   'datasets': lista di dataset (assente o None = dataset di default del metodo)
#   'args':     argomenti aggiunti al comando (solo latent_hole e drift_adapter)
RUNS = {
    'tda':  {'datasets': ['eurosat', 'dtd']},
    'dota': {'datasets': ['eurosat', 'dtd']},
    # 'latent_hole': {'datasets': ['A', 'R'], 'args': ['--tau', '100', '--steps', '3']},
    # 'drift_adapter': {'datasets': ['cifar10c'], 'args': ['--protocol', 'recurring', '--rounds', '3']},
    # oppure solo la famiglia DOTA, con un override del config:
    # 'drift_adapter': {'datasets': ['cifar10c'], 'args': ['--methods', 'dota,dota-decay,dota-oracle',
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
DATA_DIR = f'{{WORK_DIR}}/data'
HF_CACHE_DIR = f'{{WORK_DIR}}/hf_dataset_cache'

# Dataset di default di ogni metodo: usati quando 'datasets' manca o è None.
DEFAULT_DATASETS = {{
    'tda': ['caltech101', 'dtd', 'eurosat', 'ucf101'],
    'dota': ['caltech101', 'dtd', 'eurosat', 'ucf101'],
    'latent_hole': ['caltech101', 'dtd', 'eurosat', 'oxford_flowers', 'ucf101', 'oxford_pets',
                    'fgvc', 'stanford_cars', 'food101', 'A', 'R'],
    'drift_adapter': ['cifar10c'],
}}

# Chiavi accettate dai loader: TDA/DOTA/latent-hole (CoOp + OOD); drift-adapter accetta anche le CTTA.
BENCHMARK_DATASETS = ['caltech101', 'dtd', 'eurosat', 'fgvc', 'food101', 'oxford_flowers',
                      'oxford_pets', 'stanford_cars', 'sun397', 'ucf101', 'I', 'A', 'V', 'R', 'S']
DRIFT_DATASETS = ['cifar10c', 'cifar100c', 'imagenetc']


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
        assert not uses_flag(args, '--datasets'), f'{{method}}: scegli i dataset con datasets, non con args'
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
    # collect_results.py (cella 7) riscrive results/summary.csv, che è tracciato da git.
    subprocess.run(['git', '-C', REPO_DIR, 'checkout', '--', 'results/summary.csv'], check=True)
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
            'sortedcontainers', 'wandb', 'gdown', 'huggingface_hub', 'datasets', 'pandas']
if 'numpy' in sys.modules:
    print('ATTENZIONE: numpy era già importato nel kernel; dopo questa cella riavvia la sessione '
          'e riesegui il notebook dall\\'inizio.')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *PACKAGES], check=True)
"""


DOWNLOADS = r'''
import os
import shutil
import tarfile
import tempfile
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

if 'I' in DATASETS:
    try:
        HfApi().dataset_info('ILSVRC/imagenet-1k', token=HF_TOKEN)
    except Exception as exc:
        raise RuntimeError(
            'HF_TOKEN non può leggere ILSVRC/imagenet-1k: controlla account, accesso accettato e token.'
        ) from exc
    print('Accesso Hugging Face a ILSVRC/imagenet-1k: OK')


def _remove_cached_file(path):
    """Remove both the cache symlink and its blob in this ephemeral notebook cache."""
    path = Path(path)
    resolved = path.resolve()
    if path.exists() or path.is_symlink():
        path.unlink()
    if resolved != path and resolved.exists():
        resolved.unlink()


class LazyArchiveParts:
    """A sequential file object that downloads one archive part at a time."""

    def __init__(self, repo_id, filenames):
        self.repo_id = repo_id
        self.filenames = iter(filenames)
        self.current = None
        self.current_path = None

    def _next_part(self):
        self._close_part()
        try:
            filename = next(self.filenames)
        except StopIteration:
            return False
        print(f'  download {self.repo_id}/{filename}')
        self.current_path = hf_hub_download(
            self.repo_id, filename, repo_type='dataset', cache_dir=HF_CACHE_DIR
        )
        self.current = open(self.current_path, 'rb')
        return True

    def _close_part(self):
        if self.current is not None:
            self.current.close()
            self.current = None
        if self.current_path is not None:
            _remove_cached_file(self.current_path)
            self.current_path = None

    def read(self, size=-1):
        chunks = []
        remaining = size
        while size < 0 or remaining > 0:
            if self.current is None and not self._next_part():
                break
            chunk = self.current.read(-1 if size < 0 else remaining)
            if chunk:
                chunks.append(chunk)
                if size >= 0:
                    remaining -= len(chunk)
            else:
                self._close_part()
        return b''.join(chunks)

    def close(self):
        self._close_part()


def _extract_stream(fileobj, destination):
    base = os.path.realpath(destination)
    with tarfile.open(fileobj=fileobj, mode='r|*') as archive:  # r|* = gz o non compresso
        for member in archive:
            if hasattr(tarfile, 'data_filter'):
                member = tarfile.data_filter(member, destination)
                if member is None:
                    continue
            else:
                target = os.path.realpath(os.path.join(destination, member.name))
                if os.path.commonpath([base, target]) != base:
                    raise RuntimeError(f'Percorso non sicuro nell archivio: {member.name}')
            archive.extract(member, destination)


def _extract_atomic(fileobj, folder):
    """Extract into a temporary folder inside DATA_DIR, then move `folder` into place: a folder
    that exists is always complete (an interrupted extraction leaves only the temporary one)."""
    tmp = tempfile.mkdtemp(prefix='.extract_', dir=DATA_DIR)
    try:
        _extract_stream(fileobj, tmp)
        extracted = Path(tmp, folder)
        if not extracted.is_dir():
            raise FileNotFoundError(f'archivio estratto ma cartella {folder} non trovata')
        extracted.rename(Path(DATA_DIR, folder))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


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

    # torchvision.datasets.ImageNet (tda/) richiede meta.bin; ImageFolder (dota/, latent-hole/)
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
    stream = LazyArchiveParts(repo_id, parts)
    try:
        _extract_atomic(stream, folder)
    finally:
        stream.close()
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
        _extract_atomic(response, folder)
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


# dataset -> (funzione di download, cartella estratta da cancellare a fine run)
DOWNLOADS = {
    'I': (ensure_imagenet, 'imagenet'),
    **{name: (partial(ensure_koorye, name), folder)
       for name, (_, _, folder) in KOORYE_SOURCES.items()},
    **{name: (partial(ensure_cifar_c, name), folder)
       for name, (_, folder) in CIFAR_C_SOURCES.items()},
    'imagenetc': (ensure_imagenet_c, 'imagenet-c'),
}
missing = set(DATASETS) - DOWNLOADS.keys()
assert not missing, f'Dataset senza download configurato: {sorted(missing)}'


def cleanup_data():
    for dataset in DATASETS:
        target = Path(DATA_DIR, DOWNLOADS[dataset][1])
        if target.is_dir():
            shutil.rmtree(target)
            print(f'{dataset}: dati estratti rimossi ({target})')
    shutil.rmtree(HF_CACHE_DIR, ignore_errors=True)
'''


RUN = r'''
import codecs
import os
import shlex
import subprocess
import sys
import threading
import traceback
from datetime import datetime
from pathlib import Path

# Nuova run a ogni esecuzione: <metodo>_<14 cifre> è il nome che collect_results.py riconosce.
RUN_ID = datetime.now().strftime('%Y%m%d%H%M%S')
DATA_ROOT = f'{DATA_DIR}/'
BASE_ENV = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'PYTHONUNBUFFERED': '1'}


def build_commands(method, datasets, args):
    # Comandi del metodo (cwd = cartella del metodo). drift_adapter accetta un solo --dataset per
    # processo: un processo per dataset, tutti nello stesso .out.
    env = dict(BASE_ENV)
    joined = '/'.join(datasets)
    if method == 'tda':
        env['WANDB_MODE'] = 'disabled'
        return 'tda', env, [[sys.executable, 'tda_runner.py', '--config', 'configs', '--wandb-log',
                             '--datasets', joined, '--backbone', 'ViT-B/16', '--data-root', DATA_ROOT]]
    if method == 'dota':
        code = f"""
import logging, sys, runpy
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                    handlers=[logging.StreamHandler(sys.stdout)])
sys.argv = ['dota.py', '--config', 'configs/vit', '--log-path', '../results',
            '--datasets', {joined!r}, '--backbone', 'ViT-B/16', '--data-root', {DATA_ROOT!r}]
runpy.run_path('dota.py', run_name='__main__')
"""
        return 'dota', env, [[sys.executable, '-c', code]]
    env['SLURM_CPUS_PER_TASK'] = '6'  # numero di worker dei DataLoader letto dal codice
    if method == 'latent_hole':
        return 'latent-hole', env, [[sys.executable, 'latent_hole_runner.py', '--config', 'configs',
                                     '--log-path', '', '--datasets', joined, '--backbone', 'ViT-B/16',
                                     '--data-root', DATA_ROOT, *args]]
    return 'drift-adapter', env, [[sys.executable, 'drift_adapter_runner.py', '--dataset', d, '--protocol',
                                   'continual', '--data-root', DATA_ROOT, '--backbone', 'ViT-B/16',
                                   '--log-path', '', *args] for d in datasets]


def header_for(method, datasets, args, gpu_stdout):
    # Intestazione letta da collect_results.py (prime 12 righe).
    date_line = subprocess.run(['date'], capture_output=True, text=True).stdout.strip()
    commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=REPO_DIR,
                            capture_output=True, text=True).stdout.strip()
    header = [f'date:     {date_line}', f'node:     {NODE}', f'commit:   {commit}']
    if method != 'drift_adapter':
        header.append(f'datasets: {"/".join(datasets)}')
    if method in ('latent_hole', 'drift_adapter'):
        header.append(f'args:     {" ".join(args)}')
    return '\n'.join(header) + '\n' + gpu_stdout + '\n'


def pump(stream, sink, echo):
    """Copy the child's bytes to the .out/.err file as they are, and echo them to the cell."""
    decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
    while True:
        chunk = os.read(stream.fileno(), 65536)
        if not chunk:
            break
        sink.write(chunk)
        sink.flush()
        echo.write(decoder.decode(chunk))
        echo.flush()


def run_child(command, cwd, env, out, err):
    process = subprocess.Popen(command, cwd=Path(REPO_DIR, cwd), env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    readers = [threading.Thread(target=pump, args=(process.stdout, out, sys.stdout)),
               threading.Thread(target=pump, args=(process.stderr, err, sys.stderr))]
    for reader in readers:
        reader.start()
    try:
        return process.wait()
    except BaseException:  # cella interrotta: chiudi il processo figlio prima di uscire
        process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        raise
    finally:
        for reader in readers:
            reader.join(timeout=30)


print(f'RUN_ID = {RUN_ID}\n')
OUT_PATHS = []
STATUS = {}
try:
    # 1) Tutti i dataset di tutti i metodi, una volta sola. Un download fallito ferma la run.
    for dataset in DATASETS:
        try:
            DOWNLOADS[dataset][0]()
        except Exception:
            print(f'ERRORE nel download di {dataset}: run interrotta\n{traceback.format_exc()}',
                  file=sys.stderr)
            raise

    # 2) I metodi uno dopo l'altro, ognuno con il proprio .out/.err. Un metodo fallito non
    #    ferma i successivi.
    for method, datasets, args in PLAN:
        out_path = Path(REPO_DIR, 'results', f'{method}_{RUN_ID}.out')
        err_path = out_path.with_suffix('.err')
        OUT_PATHS.append(out_path)
        cwd, env, commands = build_commands(method, datasets, args)
        gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
                             capture_output=True, text=True)
        header_text = header_for(method, datasets, args, gpu.stdout)
        print(f'\n========== {method} ==========\n' + header_text, end='')
        with open(out_path, 'wb') as out, open(err_path, 'wb') as err:
            out.write(header_text.encode())
            out.flush()
            err.write(gpu.stderr.encode())
            err.flush()
            codes = []
            for command in commands:
                shown = shlex.join(command[1:]) if command[1] != '-c' else 'dota.py (logging su stdout)'
                print(f'\n$ cd {cwd} && python {shown}\n')
                codes.append(run_child(command, cwd, env, out, err))
        STATUS[method] = 'ok' if all(c == 0 for c in codes) else f'errore (codici {codes})'
        print(f'\n{method}: {STATUS[method]}')
finally:
    cleanup_data()

print('\nEsito:')
for method, _, _ in PLAN:
    print(f'  {method:12} {STATUS.get(method, "non eseguito")}')
'''


SUMMARY = r'''
import subprocess
import sys
from pathlib import Path
import pandas as pd
from IPython.display import display

subprocess.run([sys.executable, 'cluster/collect_results.py'], cwd=REPO_DIR, check=True)
summary = pd.read_csv(Path(REPO_DIR, 'results', 'summary.csv'), dtype=str, keep_default_na=False)
rows = summary[summary['job_id'] == RUN_ID]
if rows.empty:
    print(f'Nessuna accuracy per {RUN_ID}: controlla i .err')
else:
    display(rows)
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
        code(SETTINGS.format(node=p["node"], work_dir=p["work_dir"])),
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

Layout atteso dai loader del repo. TDA/DOTA/latent-hole: archivi CoOp del mirror
Hugging Face `koorye` (gli archivi multipart sono letti in sequenza, eliminando ogni parte appena
consumata) e la validation di ImageNet da `ILSVRC/imagenet-1k`. drift-adapter: CIFAR-10-C e
CIFAR-100-C da Zenodo (estratti durante il download, senza le 4 corruzioni extra) e ImageNet-C
severity 5 dal mirror Hugging Face `WNJXYK/TTA-ImageNet-C` (un parquet per corruzione).
Ogni archivio è estratto in una cartella temporanea e spostato al suo posto solo a estrazione
completata: una cartella presente è sempre completa.
Questa cella definisce solo le funzioni: i download partono nella cella 6.
"""
        ),
        code(DOWNLOADS),
        markdown(
            """
## 6. Run

Scarica tutti i dataset, scrive l'intestazione e lancia un solo processo.
Se un download fallisce la run si ferma (l'errore finisce anche nel `.err`). Alla fine, anche in
caso di errore o interruzione, i dati estratti e la cache Hugging Face vengono cancellati.
"""
        ),
        code(RUN),
        markdown(
            """
## 7. Riepilogo

Lo script di riepilogo del repo rigenera `results/summary.csv` da tutti i `.out`; qui sotto
le righe di questa run.
"""
        ),
        code(SUMMARY),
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

#!/usr/bin/env python3
"""Generate the synchronized Colab and Kaggle benchmark notebooks."""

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


def build_notebook(platform: str) -> dict:
    if platform == "colab":
        title = "Google Colab"
        work_dir = "/content"
        gpu_help = "Runtime → Cambia tipo di runtime → **GPU (T4)**."
        secret_code = """try:
    from google.colab import userdata
except Exception:
    userdata = None

def get_secret(name):
    try:
        return userdata.get(name) if userdata else None
    except Exception:
        return None

GITHUB_TOKEN = get_secret('GITHUB_TOKEN')
HF_TOKEN = get_secret('HF_TOKEN')"""
        secret_help = (
            "Colab: icona 🔑 *Secrets* nella barra a sinistra → aggiungi `HF_TOKEN` "
            "(e `GITHUB_TOKEN` solo se il repository GitHub è privato)."
        )
    elif platform == "kaggle":
        title = "Kaggle"
        work_dir = "/kaggle/working"
        gpu_help = "Settings → **Accelerator: GPU T4 x2** (o P100) e **Internet: On**."
        secret_code = """try:
    from kaggle_secrets import UserSecretsClient
    secrets_client = UserSecretsClient()
except Exception:
    secrets_client = None

def get_secret(name):
    try:
        return secrets_client.get_secret(name) if secrets_client else None
    except Exception:
        return None

GITHUB_TOKEN = get_secret('GITHUB_TOKEN')
HF_TOKEN = get_secret('HF_TOKEN')"""
        secret_help = (
            "Kaggle: *Add-ons → Secrets* → aggiungi `HF_TOKEN` e attivalo per il notebook "
            "(aggiungi `GITHUB_TOKEN` solo se il repository GitHub è privato)."
        )
    else:
        raise ValueError(platform)

    cells = [
        markdown(
            f"""
# Benchmark completo TDA + DOTA su {title}

Esegue i codici originali di **TDA** (`tda/`) e **DOTA** (`dota/`) su tutti i 15 dataset del
benchmark: 10 cross-domain e `I/A/V/R/S`. Gli archivi pubblici arrivano dal mirror Hugging Face
`koorye`; la validation di ImageNet arriva dal repository gated ufficiale `ILSVRC/imagenet-1k`.

Per ImageNet devi aver accettato i termini con il tuo account Hugging Face e salvato un token di
sola lettura nel secret `HF_TOKEN`. Il notebook scarica soltanto le 50.000 immagini di validation e
le prepara automaticamente nel layout compatibile con entrambi i baseline.

**Prima di partire:** {gpu_help} Poi usa *Run all*.

Per non esaurire il disco, il flusso è sequenziale: scarica un dataset, esegue entrambi i metodi,
salva log e accuracy, quindi elimina solo i dati estratti prima di passare al successivo. Se vuoi
conservare i dataset, imposta `KEEP_DATASETS = True` nella configurazione.

> Nota: una run completa è molto lunga (in particolare SUN397) e può superare il limite di una
> singola sessione gratuita. Le run già completate vengono salvate in `benchmark_results.json`:
> finché il runtime e quel file restano disponibili, rilanciando il notebook vengono saltate.
"""
        ),
        markdown("## 1. Configurazione"),
        code(
            f"""
REPO_URL = 'https://github.com/pastoridavide/tta-computer-vision.git'
BRANCH = 'main'

METHODS = ['tda', 'dota']
CROSS_DOMAIN_DATASETS = [
    'caltech101', 'dtd', 'eurosat', 'fgvc', 'food101',
    'oxford_flowers', 'oxford_pets', 'stanford_cars', 'sun397', 'ucf101',
]
OOD_DATASETS = ['I', 'A', 'V', 'R', 'S']
DATASETS = CROSS_DOMAIN_DATASETS + OOD_DATASETS
BACKBONE = 'ViT-B/16'  # DOTA supporta solo ViT-B/16
KEEP_DATASETS = False  # True richiede molto spazio, soprattutto per SUN397
RESUME_COMPLETED = True

WORK_DIR = '{work_dir}'
REPO_DIR = f'{{WORK_DIR}}/tta-computer-vision'
DATA_DIR = f'{{WORK_DIR}}/data'
RUN_DIR = f'{{WORK_DIR}}/benchmark_runs'
RESULTS_FILE = f'{{RUN_DIR}}/benchmark_results.json'
HF_CACHE_DIR = f'{{WORK_DIR}}/hf_dataset_cache'

# nome nel codice -> repository Hugging Face, parti dell'archivio, cartella estratta attesa
DATASET_SOURCES = {{
    'I':             ('ILSVRC/imagenet-1k', [], 'imagenet'),
    'caltech101':    ('koorye/Caltech-101', ['caltech-101.tar.gz'], 'caltech-101'),
    'dtd':           ('koorye/Describable-Textures-Dataset', ['dtd.tar.gz'], 'dtd'),
    'eurosat':       ('koorye/EuroSAT', ['eurosat.tar.gz'], 'eurosat'),
    'fgvc':          ('koorye/FGVC-Aircraft', ['aa', 'ab'], 'fgvc_aircraft'),
    'food101':       ('koorye/Food-101', ['aa', 'ab', 'ac'], 'food-101'),
    'oxford_flowers':('koorye/Oxford-Flowers', ['oxford_flowers.tar.gz'], 'oxford_flowers'),
    'oxford_pets':   ('koorye/Oxford-Pets', ['oxford_pets.tar.gz'], 'oxford_pets'),
    'stanford_cars': ('koorye/Stanford-Cars', ['stanford_cars.tar.gz'], 'stanford_cars'),
    'sun397':        ('koorye/SUN397', [f'a{{chr(i)}}' for i in range(ord('a'), ord('s') + 1)], 'sun397'),
    'ucf101':        ('koorye/UCF101', ['ucf101.tar.gz'], 'ucf101'),
    'A':             ('koorye/ImageNet-Adversarial', ['imagenet-adversarial.tar.gz'], 'imagenet-adversarial'),
    'V':             ('koorye/ImageNet-V2', ['imagenetv2.tar.gz'], 'imagenetv2'),
    'R':             ('koorye/ImageNet-Rendition', ['imagenet-rendition.tar.gz'], 'imagenet-rendition'),
    'S':             ('koorye/ImageNet-Sketch', ['aa', 'ab', 'ac', 'ad'], 'imagenet-sketch'),
}}

unknown = set(DATASETS) - DATASET_SOURCES.keys()
assert not unknown, f'Dataset senza sorgente configurata: {{sorted(unknown)}}'
assert set(METHODS) <= {{'tda', 'dota'}}, f'Metodi non supportati: {{METHODS}}'
"""
        ),
        markdown("## 2. Controllo GPU"),
        code(
            """
import torch

print('torch', torch.__version__, '| CUDA:', torch.cuda.is_available())
assert torch.cuda.is_available(), 'Nessuna GPU: attivala nelle impostazioni del notebook.'
print(torch.cuda.get_device_name(0))
"""
        ),
        markdown(
            f"""
## 3. Clone del repository

ImageNet richiede sempre il secret Hugging Face `HF_TOKEN`; il token GitHub serve soltanto se il
repository del progetto è privato. {secret_help}
"""
        ),
        code(
            f"""
{secret_code}

import os
import subprocess

url = REPO_URL
if GITHUB_TOKEN:
    url = REPO_URL.replace('https://', f'https://{{GITHUB_TOKEN}}@')

if os.path.isdir(REPO_DIR):
    subprocess.run(['git', '-C', REPO_DIR, 'pull', '--ff-only'], check=True)
else:
    subprocess.run(['git', 'clone', '--depth', '1', '-b', BRANCH, url, REPO_DIR], check=True)

commit = subprocess.run(
    ['git', '-C', REPO_DIR, 'log', '--oneline', '-1'],
    capture_output=True, text=True, check=True,
).stdout.strip()
print(commit)
"""
        ),
        markdown(
            """
## 4. Dipendenze

Non usiamo `requirements.txt`, che contiene versioni obsolete. `numpy<2` evita inoltre
l'incompatibilità di `cls_acc` presente nei due repository originali.
"""
        ),
        code("%pip install -q 'numpy<2' ftfy regex tqdm pyyaml sortedcontainers wandb gdown huggingface_hub datasets pandas"),
        markdown(
            """
## 5. Download ed estrazione automatica

Gli archivi multipart vengono letti in sequenza: ogni parte viene eliminata dalla cache appena è
stata consumata. In questo modo non serve memorizzare contemporaneamente decine di GB compressi.
"""
        ),
        code(
            r'''
import shutil
import tarfile
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
Path(RUN_DIR).mkdir(parents=True, exist_ok=True)

if not HF_TOKEN:
    raise RuntimeError('Secret HF_TOKEN mancante: aggiungilo ai Secrets prima di continuare.')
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
    with tarfile.open(fileobj=fileobj, mode='r|gz') as archive:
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


def ensure_imagenet():
    """Stream the gated HF validation split into the layout expected by both baselines."""
    if not HF_TOKEN:
        raise RuntimeError(
            'Secret HF_TOKEN mancante: crea un token Hugging Face read-only e aggiungilo ai Secrets.'
        )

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

    # torchvision.datasets.ImageNet richiede meta.bin; le cartelle numeriche mantengono lo stesso
    # ordine 0..999 delle label Hugging Face e della lista classi usata da CLIP.
    torch.save((folder_to_classes, []), meta_file)
    marker.write_text('50000\n')
    print(f'I: validation ImageNet pronta in {target}')
    return target


def ensure_dataset(dataset):
    if dataset == 'I':
        return ensure_imagenet()

    repo_id, parts, folder = DATASET_SOURCES[dataset]
    target = Path(DATA_DIR, folder)
    if target.is_dir():
        print(f'{dataset}: già presente in {target}')
        return target

    print(f'{dataset}: download ed estrazione...')
    stream = LazyArchiveParts(repo_id, parts)
    try:
        _extract_stream(stream, DATA_DIR)
    finally:
        stream.close()
        shutil.rmtree(HF_CACHE_DIR, ignore_errors=True)

    if not target.is_dir():
        raise FileNotFoundError(f'{dataset}: archivio estratto ma cartella {target} non trovata')
    print(f'{dataset}: pronto in {target}')
    return target
'''
        ),
        markdown(
            """
## 6. Benchmark completo

Ogni processo scrive anche un log in `benchmark_runs/logs/`. Un errore su un singolo metodo viene
registrato e non impedisce di proseguire con gli altri dataset. Con `RESUME_COMPLETED = True`, le
coppie dataset/metodo già presenti nel JSON non vengono ricalcolate.
"""
        ),
        code(
            r'''
import json
import re
import sys
from datetime import datetime, timezone

LOG_DIR = Path(RUN_DIR, 'logs')
LOG_DIR.mkdir(parents=True, exist_ok=True)

if Path(RESULTS_FILE).exists() and RESUME_COMPLETED:
    RESULTS = json.loads(Path(RESULTS_FILE).read_text())
else:
    RESULTS = []


def save_results():
    Path(RESULTS_FILE).write_text(json.dumps(RESULTS, indent=2, sort_keys=True))


def completed(dataset, method):
    return any(
        row['dataset'] == dataset and row['method'] == method and row['status'] == 'ok'
        for row in RESULTS
    )


def run_and_tee(command, cwd, log_path, env=None):
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    with open(log_path, 'w') as log:
        process = subprocess.Popen(
            command, cwd=cwd, env=merged_env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        lines = []
        for line in process.stdout:
            print(line, end='')
            log.write(line)
            lines.append(line)
        return_code = process.wait()
    return return_code, ''.join(lines)


def record(dataset, method, return_code, output, pattern, log_path):
    matches = re.findall(pattern, output)
    status = 'ok' if return_code == 0 and matches else 'error'
    accuracy = float(matches[-1]) if status == 'ok' else None
    RESULTS[:] = [
        row for row in RESULTS
        if not (row['dataset'] == dataset and row['method'] == method)
    ]
    RESULTS.append({
        'dataset': dataset,
        'method': method,
        'accuracy': accuracy,
        'status': status,
        'return_code': return_code,
        'log': str(log_path),
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
    })
    save_results()
    if status != 'ok':
        print(f'ATTENZIONE: {method}/{dataset} non completato; controlla {log_path}')


DOTA_BOOTSTRAP = r"""
import logging
import runpy
import sys

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)],
    force=True,
)
sys.argv = ['dota.py'] + sys.argv[1:]
runpy.run_path('dota.py', run_name='__main__')
"""

for dataset in DATASETS:
    pending = [method for method in METHODS if not completed(dataset, method)]
    if not pending:
        print(f'\n=== {dataset}: già completato, skip ===')
        continue

    print(f'\n=== {dataset}: preparazione ===')
    _, _, extracted_folder = DATASET_SOURCES[dataset]
    try:
        ensure_dataset(dataset)
        if 'tda' in pending:
            print(f'\n--- TDA / {dataset} ---')
            log_path = LOG_DIR / f'tda_{dataset}.log'
            command = [
                sys.executable, 'tda_runner.py', '--config', 'configs', '--wandb-log',
                '--datasets', dataset, '--backbone', BACKBONE, '--data-root', f'{DATA_DIR}/',
            ]
            return_code, output = run_and_tee(
                command, Path(REPO_DIR, 'tda'), log_path, {'WANDB_MODE': 'disabled'}
            )
            record(
                dataset, 'tda', return_code, output,
                r"TDA's test accuracy:\s*([0-9]+(?:\.[0-9]+)?)", log_path,
            )

        if 'dota' in pending:
            print(f'\n--- DOTA / {dataset} ---')
            log_path = LOG_DIR / f'dota_{dataset}.log'
            Path(REPO_DIR, 'dota', 'log').mkdir(exist_ok=True)
            command = [
                sys.executable, '-c', DOTA_BOOTSTRAP,
                '--config', 'configs/vit', '--log-path', './log',
                '--datasets', dataset, '--backbone', BACKBONE, '--data-root', f'{DATA_DIR}/',
            ]
            return_code, output = run_and_tee(command, Path(REPO_DIR, 'dota'), log_path)
            record(
                dataset, 'dota', return_code, output,
                r"overall_fusion_accuracy['\"]?\s*:\s*([0-9]+(?:\.[0-9]+)?)", log_path,
            )
    except Exception as exc:
        print(f'ERRORE durante {dataset}: {type(exc).__name__}: {exc}')
        for method in pending:
            if not any(row['dataset'] == dataset and row['method'] == method for row in RESULTS):
                RESULTS.append({
                    'dataset': dataset, 'method': method, 'accuracy': None,
                    'status': 'error', 'return_code': None, 'log': None,
                    'error': f'{type(exc).__name__}: {exc}',
                    'timestamp_utc': datetime.now(timezone.utc).isoformat(),
                })
        save_results()
    finally:
        if not KEEP_DATASETS:
            target = Path(DATA_DIR, extracted_folder)
            if target.is_dir():
                shutil.rmtree(target)
                print(f'{dataset}: dati estratti rimossi; risultati e log conservati')
        shutil.rmtree(HF_CACHE_DIR, ignore_errors=True)
'''
        ),
        markdown(
            """
## 7. Riepilogo finale

La tabella contiene tutte le accuracy prodotte dalla run e le medie separate cross-domain/OOD sui
dataset completati. Celle vuote e stato `error` indicano una run da controllare/rilanciare.
"""
        ),
        code(
            r'''
import pandas as pd
from IPython.display import display

if Path(RESULTS_FILE).exists():
    RESULTS = json.loads(Path(RESULTS_FILE).read_text())

result_df = pd.DataFrame(RESULTS)
if result_df.empty:
    recap = pd.DataFrame(index=DATASETS, columns=[m.upper() for m in METHODS])
    status = pd.DataFrame(index=DATASETS, columns=[f'{m.upper()} status' for m in METHODS])
else:
    accuracy_rows = result_df.pivot_table(
        index='dataset', columns='method', values='accuracy', aggfunc='last'
    ).reindex(DATASETS)
    accuracy_rows = accuracy_rows.reindex(columns=METHODS)
    accuracy_rows.columns = [name.upper() for name in accuracy_rows.columns]

    status_rows = result_df.pivot_table(
        index='dataset', columns='method', values='status', aggfunc='last'
    ).reindex(DATASETS)
    status_rows = status_rows.reindex(columns=METHODS)
    status_rows.columns = [f'{name.upper()} status' for name in status_rows.columns]

    recap = accuracy_rows.round(2)
    status = status_rows

summary = pd.concat([recap, status], axis=1)
for label, datasets in [
    ('MEDIA cross-domain (completati)', CROSS_DOMAIN_DATASETS),
    ('MEDIA OOD I/A/V/R/S (completati)', OOD_DATASETS),
]:
    mean_row = {column: recap.loc[datasets, column].mean(skipna=True) for column in recap.columns}
    mean_row.update({column: '' for column in status.columns})
    summary.loc[label] = mean_row
summary.index.name = 'Dataset'

display(summary)
print(f'Risultati machine-readable: {RESULTS_FILE}')
'''
        ),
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


for platform in ("colab", "kaggle"):
    path = ROOT / f"test_{platform}.ipynb"
    path.write_text(json.dumps(build_notebook(platform), indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {path}")

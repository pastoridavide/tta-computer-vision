"""Build results/summary.csv from every results/<method>_<jobID>.out.

One row per (job, dataset), same columns for TDA and DOTA. drift-adapter jobs give one
row per (job, dataset, stream, run) with method `drift-<method>` (a --grid run: `drift-<label>`, e.g.
`drift-tda-decay[lam0=0.0001]`, greedy: `drift-tda-adaptive[kappa=0.2,delta=0.02]`) and the extra
`protocol` / `recovery` columns (empty for the other methods); a job with several stream seeds
(`--stream-seed 0,1,2`) gives one row per seed, told apart by `protocol` (`seed=<s>`). Their other
metrics stay in the .out as diagnostics. The .out files are the
only source of truth; this file can be regenerated at any time (stdlib only, runs on the Mac too):

    python cluster/collect_results.py

Jobs that crashed before printing any accuracy produce no rows (see results/JOBS.md).
Old drift jobs named the TDA variants `decay` / `adaptive`: they are renamed `drift-tda-decay` /
`drift-tda-adaptive` here (removed methods, e.g. drift-fifo, drift-oracle, stay as history).
Results that did not come from a cluster job are in results/archive/ (see its README.md): their rows
have the archive path as job_id and blank fields where the archive has no data.
"""
import ast
import csv
import json
import re
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / 'results'
ARCHIVE = RESULTS / 'archive'
# drift methods renamed on 2026-11-17 (old .out files keep the old names)
RENAMED = {'decay': 'tda-decay', 'adaptive': 'tda-adaptive'}
# results/archive/gradual_cifar.csv (Sara's gradual runner, on main only) -> our method names
GRADUAL_METHODS = {'clip': 'drift-clip', 'tda': 'drift-tda', 'decay': 'drift-tda-decay',
                   'decay-slow': 'drift-tda-decay[lam0=0.0001]', 'adaptive': 'drift-tda-adaptive',
                   'dota': 'drift-dota', 'dota-decay': 'drift-dota-decay'}
COLUMNS = ['job_id', 'method', 'date', 'node', 'commit', 'args', 'dataset',
           'accuracy', 'clip_same_stream', 'dota_same_stream', 'config', 'protocol', 'recovery']


def literal_dict(text):
    """Parse the first {...} python literal in a line (configs and result dicts are printed this way)."""
    return ast.literal_eval(text[text.index('{'):].strip())


def parse_header(lines):
    head = {}
    for line in lines[:12]:
        m = re.match(r'^(date|node|commit|args):\s*(.*)$', line)
        if m:
            head[m.group(1)] = m.group(2).strip()
    return head


def parse_tda(lines):
    """'Processing <ds> dataset.' ... config dict ... last "TDA's test accuracy" before the next dataset."""
    rows, cur = [], None
    for i, line in enumerate(lines):
        if m := re.match(r'^Processing (\S+) dataset\.', line):
            cur = {'dataset': m.group(1), 'config': None, 'accuracy': None}
            rows.append(cur)
        elif cur and 'Running dataset configurations' in line:
            nxt = next(l for l in lines[i + 1:] if l.strip())
            cur['config'] = literal_dict(nxt)
        elif cur and (m := re.search(r"TDA's test accuracy: ([\d.]+)\.", line)):
            cur['accuracy'] = float(m.group(1))
    # The last print is the final accuracy over the whole dataset.
    return [r for r in rows if r['accuracy'] is not None]


def parse_dota(lines):
    rows, cur = [], None
    for i, line in enumerate(lines):
        if m := re.search(r'Processing (\S+) dataset\.', line):
            cur = {'dataset': m.group(1), 'config': None, 'accuracy': None}
            rows.append(cur)
        elif cur and 'Running dataset configurations' in line:
            nxt = next(l for l in lines[i + 1:] if l.strip())
            cur['config'] = literal_dict(nxt)
        elif cur and 'overall_fusion_accuracy' in line:
            cur['accuracy'] = literal_dict(line)['overall_fusion_accuracy']
    return [r for r in rows if r['accuracy'] is not None]


def parse_drift(lines):
    """drift-adapter (drift_adapter_runner.py): several methods on one stream, one row per method.

    'protocol: ...' at the top of each dataset, again whenever the stream seed changes (a row takes
    the latest one); per method '==== method: <m>', TDA's own config print, then
    '<ds> results (<m>): {accuracy, recovery}'. The 'clip' method gives clip_same_stream to the rows of
    the same stream, the 'dota' method dota_same_stream (DOTA logs its config after the same 'Running
    dataset configurations' line, with a timestamp before the dict).
    """
    rows, protocol, method, config = [], '', None, None
    for i, line in enumerate(lines):
        if line.startswith('protocol: '):
            protocol = line[len('protocol: '):].strip()
        elif m := re.match(r'^==== method: (\S+) ', line):
            method, config = m.group(1), None
        elif method and 'Running dataset configurations' in line:
            nxt = next(l for l in lines[i + 1:] if l.strip())
            config = literal_dict(nxt)
        elif m := re.match(r'^(\S+) results \((\S+)\): \{', line):
            res = literal_dict(line)
            rows.append({'dataset': m.group(1), 'method': f'drift-{RENAMED.get(m.group(2), m.group(2))}', 'config': config,
                         'accuracy': res['accuracy'], 'recovery': res.get('recovery'),
                         'protocol': protocol})
    return same_stream(rows)


PARSERS = {'tda': parse_tda, 'dota': parse_dota, 'drift_adapter': parse_drift}


def same_stream(rows):
    """clip_same_stream / dota_same_stream of drift rows: the clip / dota run on the same stream (same
    dataset and protocol, which includes the stream seed) of the same job."""
    for ref in ('clip', 'dota'):
        acc = {(r['dataset'], r['protocol']): r['accuracy'] for r in rows if r['method'] == f'drift-{ref}'}
        for r in rows:
            if (r['dataset'], r['protocol']) in acc and r['method'] != f'drift-{ref}':
                r[f'{ref}_same_stream'] = acc[(r['dataset'], r['protocol'])]
    return rows


def parse_archive_gradual(path):
    """gradual_cifar.csv: one row per dataset x method, all methods on the same gradual stream."""
    with open(path, newline='') as f:
        rows = [{'dataset': r['dataset'], 'method': GRADUAL_METHODS[r['method']], 'config': None,
                 'accuracy': float(r['accuracy']), 'recovery': None,
                 'protocol': f"gradual rounds=1 n={r['n_per_block']} severities=1,2,3,4,5,4,3,2,1 "
                             f"order={r['order']} seed={r['stream_seed']}"}
                for r in csv.DictReader(f)]
    return same_stream(rows)


def parse_archive_benchmark(path):
    """benchmark_results.json: TDA / DOTA on the CoOp/OOD datasets, Colab, 2026-11-10/11."""
    runs = json.loads(path.read_text())['runs']
    return [{'dataset': r['dataset'], 'method': r['method'], 'config': None, 'accuracy': r['accuracy'],
             'date': r['timestamp_utc'], 'node': 'colab'}
            for r in runs if r.get('status') == 'ok' and r.get('accuracy') is not None]


ARCHIVE_PARSERS = {'gradual_cifar.csv': parse_archive_gradual,
                   'benchmark_results.json': parse_archive_benchmark}


def row_out(job_id, head, r, method):
    return {
        'job_id': job_id, 'method': r.get('method', method), 'date': r.get('date', head.get('date', '')),
        'node': r.get('node', head.get('node', '')), 'commit': head.get('commit', ''),
        'args': head.get('args', ''), 'dataset': r['dataset'],
        'accuracy': round(r['accuracy'], 2),
        'clip_same_stream': round(r['clip_same_stream'], 2) if 'clip_same_stream' in r else '',
        'dota_same_stream': round(r['dota_same_stream'], 2) if 'dota_same_stream' in r else '',
        'config': json.dumps(r['config'], sort_keys=True) if r['config'] else '',
        'protocol': r.get('protocol', ''),
        'recovery': round(r['recovery'], 2) if r.get('recovery') is not None else '',
    }


def main():
    out_rows = []
    for path in sorted(RESULTS.glob('*.out')):
        m = re.match(r'^(.+)_(\d+)$', path.stem)
        if not m or m.group(1) not in PARSERS:
            continue
        method, job_id = m.group(1), m.group(2)
        lines = path.read_text(errors='replace').splitlines()
        head = parse_header(lines)
        for r in PARSERS[method](lines):
            out_rows.append(row_out(job_id, head, r, method))
    for name, parse in ARCHIVE_PARSERS.items():
        path = ARCHIVE / name
        if path.exists():
            out_rows += [row_out(f'results/archive/{name}', {}, r, None) for r in parse(path)]
    # cluster jobs by job id, then the archive files
    out_rows.sort(key=lambda r: (not r['job_id'].isdigit(), int(r['job_id']) if r['job_id'].isdigit() else 0,
                                 r['job_id'], r['dataset'], r['method']))
    with open(RESULTS / 'summary.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(out_rows)
    print(f'{len(out_rows)} rows -> {RESULTS / "summary.csv"}')


if __name__ == '__main__':
    main()

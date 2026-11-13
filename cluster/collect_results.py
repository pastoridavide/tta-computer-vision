"""Build results/summary.csv from every results/<method>_<jobID>.out.

One row per (job, dataset), same columns for TDA, DOTA and latent-hole. drift-adapter jobs give one
row per (job, method) with method `drift-<method>` and the extra `protocol` / `recovery` columns
(empty for the other methods); their other metrics stay in the .out as diagnostics. The .out files are the
only source of truth; this file can be regenerated at any time (stdlib only, runs on the Mac too):

    python cluster/collect_results.py

Jobs that crashed before printing any accuracy produce no rows (see results/JOBS.md).
"""
import ast
import csv
import json
import re
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / 'results'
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


def parse_latent_hole(lines):
    rows, configs = [], {}
    for line in lines:
        if m := re.search(r'Processing (\S+) with config ', line):
            configs[m.group(1)] = literal_dict(line)
        elif m := re.search(r'(\S+) results: \{', line):
            acc = literal_dict(line)
            rows.append({'dataset': m.group(1), 'config': configs.get(m.group(1)),
                         'accuracy': acc['latent_hole'], 'clip_same_stream': acc['clip'],
                         'dota_same_stream': acc['dota']})
    return rows


def parse_drift(lines):
    """drift-adapter (drift_adapter_runner.py): several methods on one stream, one row per method.

    'protocol: ...' once at the top; per method '==== method: <m>', TDA's own config print, then
    '<ds> results (<m>): {accuracy, recovery}'. The 'clip' method gives clip_same_stream to all rows,
    the 'dota' method dota_same_stream (DOTA logs its config after the same 'Running dataset
    configurations' line, with a timestamp before the dict).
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
            rows.append({'dataset': m.group(1), 'method': f'drift-{m.group(2)}', 'config': config,
                         'accuracy': res['accuracy'], 'recovery': res.get('recovery'),
                         'protocol': protocol})
    for ref in ('clip', 'dota'):
        acc = {r['dataset']: r['accuracy'] for r in rows if r['method'] == f'drift-{ref}'}
        for r in rows:
            if r['dataset'] in acc and r['method'] != f'drift-{ref}':
                r[f'{ref}_same_stream'] = acc[r['dataset']]
    return rows


PARSERS = {'tda': parse_tda, 'dota': parse_dota, 'latent_hole': parse_latent_hole, 'drift_adapter': parse_drift}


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
            out_rows.append({
                'job_id': job_id, 'method': r.get('method', method), 'date': head.get('date', ''),
                'node': head.get('node', ''), 'commit': head.get('commit', ''),
                'args': head.get('args', ''), 'dataset': r['dataset'],
                'accuracy': round(r['accuracy'], 2),
                'clip_same_stream': round(r['clip_same_stream'], 2) if 'clip_same_stream' in r else '',
                'dota_same_stream': round(r['dota_same_stream'], 2) if 'dota_same_stream' in r else '',
                'config': json.dumps(r['config'], sort_keys=True) if r['config'] else '',
                'protocol': r.get('protocol', ''),
                'recovery': round(r['recovery'], 2) if r.get('recovery') is not None else '',
            })
    out_rows.sort(key=lambda r: (int(r['job_id']), r['dataset'], r['method']))
    with open(RESULTS / 'summary.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(out_rows)
    print(f'{len(out_rows)} rows -> {RESULTS / "summary.csv"}')


if __name__ == '__main__':
    main()

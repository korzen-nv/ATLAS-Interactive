"""Reference-first-frame propagation baseline, with explicit bounded coverage.

Exports the same five-frame review sheets every 20 frames. It does not claim to
visually review or accept generated masks; use review-note after inspection.
"""
import argparse
import json
from pathlib import Path

from annotation.client import Client


def baseline(backend, clip, manifest, end=100):
    manifest = json.loads(Path(manifest).read_text())
    reference = manifest['clips'][clip]
    client = Client()
    name = f'eval-{backend}-seeded-clip{clip}'
    status = client.call('session', {'name': name, 'clip': reference['clip'], 'backend': backend})
    if status['revision']:
        raise ValueError('Baseline destination already contains work; use replay for a new run')
    status = client.call('seed', {
        'frame': 0,
        'revision': 0,
        'path': str(Path(reference['frozen_masks']) / '0000000.png')
    })
    status = client.call('commit', {'frame': 0, 'revision': status['revision']})
    reviews = []
    for start in range(0, end, 20):
        stop = min(start + 20, end)
        client.call('propagate', {'frame': start, 'revision': status['revision'], 'end': stop})
        status = client.wait()
        reviews.append(client.call('review', start=start, end=stop)['path'])
    print(json.dumps({'session': status['directory'], 'reviews': reviews}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--backend', choices=['cutie', 'sam31'], required=True)
    p.add_argument('--clip', type=int, choices=[3, 4], required=True)
    p.add_argument('--manifest', default='agent_runs/references/manifest.json')
    p.add_argument('--end', type=int, default=100)
    a = p.parse_args()
    if a.end < 1: p.error('end must be positive')
    baseline(a.backend, a.clip, a.manifest, a.end)

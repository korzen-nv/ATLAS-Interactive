"""Reference freezing and explicit palette conversion; never modify source masks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from gui.cutie.utils.palette import custom_palette_np
from scripts.remap_workspace_palette import LEGACY_TO_NEW_ID


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def palette_kind(image):
    palette = image.getpalette()
    if not palette:
        raise ValueError('Indexed palette required; no inferred class mapping')
    # Full-table identity, not a two-color heuristic: otherwise a changed class
    # color could silently be interpreted using the wrong label ontology.
    legacy_sha256 = '57ef095ea033e796d954ec23aefad911f461118e5d3b766a9eafabbb2f7dd9ae'
    if hashlib.sha256(bytes(palette)).hexdigest() == legacy_sha256:
        return 'legacy19'
    if palette == custom_palette_np.flatten().tolist():
        return 'current30'
    raise ValueError('Unknown palette')


def load_labels(path, expected=None):
    with Image.open(path) as im:
        kind = palette_kind(im)
        if expected and expected != kind:
            raise ValueError(f'Palette changed: {path}')
        labels = np.array(im)
    limit = 19 if kind == 'legacy19' else 30
    if labels.ndim != 2 or labels.max() > limit:
        raise ValueError(f'Invalid class IDs: {path}')
    if kind == 'legacy19':
        lut = np.array([LEGACY_TO_NEW_ID.get(i, 0) for i in range(256)], dtype=np.uint8)
        labels = lut[labels]
    return labels


def coarse(labels):
    """Common ontology: legacy cannot distinguish gallbladder/tool subtypes."""
    lut = np.arange(256, dtype=np.uint8)
    lut[[11, 12, 13]] = 12
    lut[list(range(20, 29))] = 20
    lut[[9, 17]] = 9
    lut[[10, 18, 19]] = 10
    lut[30] = 0  # explicit background and implicit empty share evaluation background
    return lut[labels]


def freeze(workspace, destination):
    workspace, destination = Path(workspace).resolve(), Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    manifest = {
        'workspace': str(workspace),
        'provenance': 'existing annotations; manual correction history unverified',
        'clips': []
    }
    for clip in range(5):
        name = f'episode_{clip:06d}.mp4'
        folder = workspace / name
        refs = folder / ('masks_ref' if clip == 3 else 'masks')
        images = sorted((folder / 'images').glob('*.jpg'))
        image_names = {p.stem for p in images}
        masks = sorted(refs.glob('*.png'))
        target = destination / name
        target.mkdir()

        def inspect(p):
            entry = {'name': p.name, 'source': str(p)}
            try:
                data = p.read_bytes()
                entry['sha256'] = hashlib.sha256(data).hexdigest()
                # Independent immutable snapshot, never a hard link to source.
                q = target / p.name
                q.write_bytes(data)
                q.chmod(0o444)
                with Image.open(q) as im:
                    entry.update(size=list(im.size),
                                 palette=palette_kind(im),
                                 ids=np.unique(np.asarray(im)).tolist())
                    limit = 19 if entry['palette'] == 'legacy19' else 30
                    if max(entry['ids']) > limit:
                        raise ValueError('Out-of-range class')
                image = folder / 'images' / (p.stem + '.jpg')
                with Image.open(image) as im:
                    if list(im.size) != entry['size']:
                        raise ValueError('Frame/mask dimensions differ')
            except Exception as exc:
                entry['error'] = str(exc)
            return entry

        with ThreadPoolExecutor(max_workers=8) as pool:
            entries = list(pool.map(inspect, masks))
        item = {
            'clip': name,
            'image_dir': str(folder / 'images'),
            'source_masks': str(refs),
            'frozen_masks': str(target),
            'frame_count': len(images),
            'masks': entries,
            'missing': sorted(image_names - {p.stem
                                             for p in masks}),
            'extra': sorted({p.stem
                             for p in masks} - image_names)
        }
        manifest['clips'].append(item)
        print(name,
              len(entries),
              'masks;',
              sum('error' in e for e in entries),
              'errors',
              flush=True)
    (destination / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    return manifest


def verify(manifest_path):
    manifest = json.loads(Path(manifest_path).read_text())
    changed = []
    for clip in manifest['clips']:
        for entry in clip['masks']:
            for path in [Path(entry['source']), Path(clip['frozen_masks']) / entry['name']]:
                if not path.exists() or sha256(path) != entry['sha256']:
                    changed.append(str(path))
    return changed


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace')
    parser.add_argument('--out')
    parser.add_argument('--verify')
    args = parser.parse_args()
    if args.verify:
        changes = verify(args.verify)
        print(json.dumps({'changed': changes}))
        raise SystemExit(bool(changes))
    freeze(args.workspace, args.out)

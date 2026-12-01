"""Offline evaluation. Never exposes references to the annotation session."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image

from annotation.references import coarse, load_labels, sha256
from annotation.session import atomic_json
from gui.cutie.utils.palette import custom_names


def scores(pred, ref, tolerance=3):
    rows = []
    for obj in sorted((set(np.unique(pred)) | set(np.unique(ref))) - {0}):
        p, r = (pred == obj).astype(np.uint8), (ref == obj).astype(np.uint8)
        pa, ra = int(p.sum()), int(r.sum())
        intersection = int(np.logical_and(p, r).sum())
        union = pa + ra - intersection
        # One-pixel inner boundary; frame edges are included as boundaries.
        pb = p - cv2.erode(
            p, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
        rb = r - cv2.erode(
            r, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
        if pa and ra:
            dr = cv2.distanceTransform(1 - rb, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            dp = cv2.distanceTransform(1 - pb, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            precision = float((dr[pb > 0] <= tolerance).mean())
            recall = float((dp[rb > 0] <= tolerance).mean())
            bf = 2 * precision * recall / (precision + recall) if precision + recall else 0.
        else:
            bf = 0.
        rows.append({
            'class_id': int(obj),
            'iou': intersection / union,
            'dice': 2 * intersection / (pa + ra),
            'boundary_f': bf,
            'false_appearance': bool(pa and not ra),
            'missing': bool(ra and not pa)
        })
    return rows


def evaluate(session_dir, manifest_path, clip, stride=1):
    started = time.perf_counter()
    session_dir = Path(session_dir)
    state = json.loads((session_dir / 'session.json').read_text())
    manifest = json.loads(Path(manifest_path).read_text())
    reference = manifest['clips'][clip]
    if Path(state['image_dir']).resolve() != Path(reference['image_dir']).resolve():
        raise ValueError('Session and reference refer to different videos')
    frame_ids = sorted(int(f) for f in state['frames'] if int(f) % stride == 0)
    entries = {int(Path(e['name']).stem): e for e in reference['masks']}

    def compute(frame):
        entry = entries.get(frame)
        info = state['frames'][str(frame)]
        if not entry or entry.get('error') or info['status'] == 'stale':
            return {'frame': frame, 'excluded': 'invalid reference or stale prediction'}
        refpath = Path(reference['frozen_masks']) / entry['name']
        if sha256(refpath) != entry['sha256']:
            raise ValueError('Frozen reference changed')
        pred = np.array(Image.open(session_dir / info['mask']))
        ref = load_labels(refpath)
        if pred.shape != ref.shape:
            raise ValueError('Prediction/reference shape mismatch')
        return {'frame': frame, 'classes': scores(coarse(pred), coarse(ref))}

    # Limit OpenCV threads to avoid nested oversubscription during distance transforms.
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(compute, frame_ids))
    grouped = defaultdict(list)
    for row in rows:
        for c in row.get('classes', []):
            grouped[c['class_id']].append(c)
    per_class = {
        obj: {
            'name': custom_names[obj],
            'frame_pairs': len(items),
            **{
                metric: float(np.mean([i[metric] for i in items]))
                for metric in ('iou', 'dice', 'boundary_f')
            }, 'false_appearances': sum(i['false_appearance'] for i in items),
            'missing_frames': sum(i['missing'] for i in items)
        }
        for obj, items in grouped.items()
    }
    edits = [a for a in state['actions'] if a['kind'] in ('click', 'polygon', 'brush')]
    per_frame_edits = defaultdict(int)
    for a in edits:
        per_frame_edits[a['frame']] += 1
    reviews = [a for a in state['actions'] if a['kind'] == 'review']
    result = {
        'session': str(session_dir.resolve()),
        'clip': reference['clip'],
        'backend': state['config']['backend'],
        'protocol': 'reference-first-frame' if any(a['kind'] == 'seed'
                                                   for a in state['actions']) else 'agent-created',
        'reference_provenance': manifest['provenance'],
        'stride': stride,
        'total_video_frames': len(state['images']),
        'stored_predictions': len(state['frames']),
        'scored_frames': sum('classes' in r for r in rows),
        'boundary_tolerance_pixels': 3,
        'per_class': per_class,
        'macro': {
            m: float(np.mean([v[m] for v in per_class.values()])) if per_class else None
            for m in ('iou', 'dice', 'boundary_f')
        },
        'visual_reviews': [a for a in state['actions'] if a['kind'] == 'visual_review'],
        'edits': len(edits),
        'corrections_after_frame_zero': sum(a['frame'] > 0 for a in edits),
        'edit_budget_violations': {
            f: n
            for f, n in per_frame_edits.items() if n > 20
        },
        'exported_review_frames': sorted({f
                                          for a in reviews
                                          for f in a['samples']}),
        'inference_seconds': state['inference_seconds'],
        'elapsed_seconds': time.time() - state['created'],
        'scoring_seconds': time.perf_counter() - started,
        'frames': rows
    }
    atomic_json(session_dir / 'evaluation.json', result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('session')
    p.add_argument('--manifest', required=True)
    p.add_argument('--clip', required=True, type=int)
    p.add_argument('--stride', type=int, default=1)
    a = p.parse_args()
    if a.stride < 1: p.error('stride must be positive')
    result = evaluate(a.session, a.manifest, a.clip, a.stride)
    print(json.dumps({k: v for k, v in result.items() if k != 'frames'}, indent=2))

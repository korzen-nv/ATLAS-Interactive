"""Serialized annotation state, immutable mask revisions, and replayable inference."""
from contextlib import nullcontext
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time
import uuid

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
from omegaconf import OmegaConf

from gui.cutie.utils.palette import NUM_OBJECTS, custom_names, custom_palette_np
from gui.interaction import ClickInteraction

ROOT = Path(__file__).resolve().parents[1]


class Conflict(ValueError):
    pass


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def default_config(backend, weights_root, device='cuda'):
    config_dir = ROOT / 'gui/cutie/config'
    cfg = OmegaConf.load(config_dir / 'gui_config.yaml')
    cfg.model = OmegaConf.load(config_dir / 'model/base.yaml')
    cfg.backend = backend
    cfg.num_objects = NUM_OBJECTS
    cfg.sam31_frame_cache_size = 8
    cfg.device = device
    for key in ('weights', 'ritm_weights', 'sam31_weights', 'sam31_lora_weights'):
        if cfg.get(key):
            cfg[key] = str(Path(weights_root).resolve() / Path(cfg[key]).name)
    return cfg


def class_changes(a, b):
    result = []
    for obj in sorted(set(np.unique(a)) | set(np.unique(b)) - {0}):
        if obj == 0:
            continue
        ma, mb = a == obj, b == obj
        aa, ab = int(ma.sum()), int(mb.sum())
        union = int((ma | mb).sum())
        components = cv2.connectedComponents(mb.astype(np.uint8))[0] - 1 if ab else 0
        iou = float((ma & mb).sum() / union) if union else 1.0
        result.append({
            'class_id':
            int(obj),
            'area_before':
            aa,
            'area_after':
            ab,
            'iou':
            iou,
            'components':
            components,
            'flagged':
            bool((aa == 0) != (ab == 0) or abs(ab - aa) / max(aa, 1) > .25 or iou < .7)
        })
    return result


class AnnotationSession:

    def __init__(self, directory, image_dir=None, cfg=None, backend_factory=None):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.state_path = self.directory / 'session.json'
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.thread = None
        self.processor = self.clicker = self.interaction = None
        self.prob = None
        self.prob_frame = None
        self.needs_replay = False
        self.factory = backend_factory
        if self.state_path.exists():
            self.state = json.loads(self.state_path.read_text())
            if image_dir is not None and Path(image_dir).resolve() != Path(self.state['image_dir']):
                raise ValueError('Session already belongs to a different clip; choose a new name')
            if cfg is not None and cfg.backend != self.state['config']['backend']:
                raise ValueError('Session already uses a different backend; choose a new name')
            cfg = OmegaConf.create(self.state['config'])
            self.needs_replay = bool(self.state['trace'])
            if self.state['job'].get('status') == 'running':
                self.state['job']['status'] = 'paused'
        else:
            if image_dir is None or cfg is None:
                raise ValueError('New sessions require image_dir and config')
            files = sorted(p for p in Path(image_dir).resolve().iterdir()
                           if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
            if not files:
                raise ValueError('No source frames')
            # The backends use absolute sequence indices: missing numeric frames are unsafe.
            stems = [int(p.stem) for p in files]
            if stems != list(range(len(files))):
                raise ValueError('Frames must be a contiguous zero-based numeric sequence')
            with Image.open(files[0]) as im:
                size = list(im.size)
            self.state = {
                'version': 1,
                'image_dir': str(Path(image_dir).resolve()),
                'images': [p.name for p in files],
                'size': size,
                'config': OmegaConf.to_container(cfg, resolve=True),
                'revision': 0,
                'current_frame': 0,
                'current_class': 1,
                'frames': {},
                'anchors': {},
                'undo': [],
                'actions': [],
                'trace': [],
                'job': {
                    'status': 'idle'
                },
                'inference_seconds': 0.,
                'created': time.time()
            }
        self.cfg = cfg
        self.device = str(cfg.device)
        self.num_objects = int(cfg.num_objects)
        for name in ('masks', 'exports'):
            (self.directory / name).mkdir(exist_ok=True)
        self._save()

    @property
    def count(self):
        return len(self.state['images'])

    def _frame(self, frame):
        if not isinstance(frame, int) or isinstance(frame, bool) or not 0 <= frame < self.count:
            raise ValueError('Frame index out of range')

    def image(self, frame):
        self._frame(frame)
        with Image.open(Path(self.state['image_dir']) / self.state['images'][frame]) as im:
            if list(im.size) != self.state['size']:
                raise ValueError('Frame dimensions changed')
            return np.array(im.convert('RGB'))

    def mask(self, frame):
        self._frame(frame)
        info = self.state['frames'].get(str(frame))
        if not info:
            return np.zeros(tuple(reversed(self.state['size'])), np.uint8)
        return np.array(Image.open(self.directory / info['mask']))

    def _tensor(self, frame):
        return torch.from_numpy(self.image(frame).copy()).permute(2, 0, 1).float().to(
            self.device) / 255

    def _onehot(self, mask):
        return torch.nn.functional.one_hot(torch.from_numpy(mask.astype(np.int64)),
                                           self.num_objects + 1).permute(2, 0,
                                                                         1).float().to(self.device)

    def _amp(self):
        return torch.autocast('cuda', enabled=bool(self.cfg.get(
            'amp', True))) if self.device == 'cuda' else nullcontext()

    def _load_models(self):
        if self.processor is None:
            if self.factory is None:
                from gui.backends.factory import create_backends
                factory = create_backends
            else:
                factory = self.factory
            from annotation.references import sha256
            identity = {}
            keys = ('weights',
                    'ritm_weights') if self.cfg.backend == 'cutie' else ('sam31_weights',
                                                                         'sam31_lora_weights')
            for key in keys:
                value = self.cfg.get(key)
                if value:
                    path = Path(value)
                    identity[key] = {'path': str(path.resolve()), 'sha256': sha256(path)}
            if self.state.get('model_identity') and self.state['model_identity'] != identity:
                raise ValueError('Model weights changed since session creation')
            self.state['model_identity'] = identity
            self.processor, self.clicker = factory(self.cfg, self.device, self.state['image_dir'])
        if self.needs_replay:
            self.processor.clear_memory()
            for event in self.state['trace']:
                self._step_event(event, record=False)
            self.needs_replay = False

    def _validate_prob(self, prob):
        shape = (self.num_objects + 1, self.state['size'][1], self.state['size'][0])
        if tuple(prob.shape) != shape or not torch.isfinite(prob).all():
            raise RuntimeError(
                f'Malformed backend output: expected {shape}, got {tuple(prob.shape)}')
        if (prob < 0).any() or (prob.sum(dim=0) <= 0).any():
            raise RuntimeError('Backend returned invalid/empty probability distribution')

    def _step_event(self, event, record=True):
        frame = event['frame']
        if hasattr(self.processor, 'set_propagation_direction'):
            self.processor.set_propagation_direction(event.get('reverse', False))
        kwargs = {'frame_idx': frame}
        if event.get('mask'):
            mask = np.array(Image.open(self.directory / event['mask']))
            kwargs.update(mask=self._onehot(mask)[1:],
                          idx_mask=False,
                          force_permanent=event.get('permanent', False))
        start = time.perf_counter()
        with torch.no_grad(), self._amp():
            result = self.processor.step(self._tensor(frame), **kwargs)
            self._validate_prob(result)
        self.state['inference_seconds'] += time.perf_counter() - start
        self.prob, self.prob_frame = result.detach(), frame
        if record:
            self.state['trace'].append(event)
        return self.prob

    def _reset_model(self):
        self._load_models()
        self.processor.clear_memory()
        self.state['trace'] = []
        self.interaction = None
        self.clicker.unanchor()
        for frame, file in sorted(self.state['anchors'].items(), key=lambda item: int(item[0])):
            self._step_event({'frame': int(frame), 'mask': file, 'permanent': True})
        self.processor.clear_sensory_memory()

    def _save(self):
        atomic_json(self.state_path, self.state)

    def _action(self, kind, **data):
        self.state['actions'].append({
            'kind': kind,
            'time': datetime.now(timezone.utc).isoformat(),
            'revision': self.state['revision'],
            **data
        })

    def _write_mask(self, frame, mask, status):
        if mask.shape != tuple(reversed(self.state['size'])) or mask.max() > self.num_objects:
            raise ValueError('Invalid mask dimensions or class IDs')
        self.state['revision'] += 1
        relative = f'masks/{frame:07d}_{self.state["revision"]:08d}.png'
        out = self.directory / relative
        im = Image.fromarray(mask.astype(np.uint8), mode='P')
        im.putpalette(custom_palette_np.flatten().tolist())
        temp = out.with_suffix('.tmp')
        im.save(temp, format='PNG')
        temp.replace(out)
        self.state['frames'][str(frame)] = {
            'mask': relative,
            'status': status,
            'revision': self.state['revision']
        }
        self.state['current_frame'] = frame

    def _guard(self, frame, revision):
        self._frame(frame)
        if revision != self.state['revision']:
            raise Conflict(f'Stale revision {revision}; current {self.state["revision"]}')
        if self.state['job']['status'] == 'running':
            raise Conflict('Propagation is running; pause before editing')

    def _invalidate(self, frame):
        self.state['anchors'].pop(str(frame), None)
        for info in self.state['frames'].values():
            if info['status'] == 'generated' and any(
                    lo <= frame <= hi
                    for lo, hi in info.get('dependencies', [[0, self.count - 1]])):
                info['status'] = 'stale'
        # Previous inference trace remains replayable, but the next propagation rebuilds anchors.

    def _snapshot(self, frame):
        self.state['undo'].append({
            'frame':
            frame,
            'info':
            dict(self.state['frames'][str(frame)]) if str(frame) in self.state['frames'] else None,
            'anchor':
            self.state['anchors'].get(str(frame))
        })
        self.state['undo'] = self.state['undo'][-20:]

    def _points(self, points):
        w, h = self.state['size']
        if not points or any(
                len(p) != 2 or not all(np.isfinite(p)) or not (0 <= p[0] < w and 0 <= p[1] < h)
                for p in points):
            raise ValueError('Points must be inside full-resolution frame coordinates')
        return [(int(round(min(p[0], w - 1))), int(round(min(p[1], h - 1)))) for p in points]

    def edit(self, frame, revision, kind, class_id, points, positive=True, radius=10):
        with self.lock:
            self._guard(frame, revision)
            if not 1 <= class_id <= self.num_objects:
                raise ValueError('Unknown class ID')
            points = self._points(points)
            mask = self.mask(frame)
            if kind == 'click':
                if len(points) != 1:
                    raise ValueError('A click requires exactly one point')
                self._load_models()
                if self.interaction is None or self.prob_frame != frame or self.interaction.tar_obj != class_id:
                    self.clicker.unanchor()
                    self.prob = self._onehot(mask)
                    self.prob_frame = frame
                    self.interaction = ClickInteraction(self._tensor(frame), self.prob,
                                                        tuple(reversed(self.state['size'])),
                                                        self.clicker, class_id)
                start = time.perf_counter()
                try:
                    # f-BRS optimizes click refinement parameters and requires gradients.
                    with torch.enable_grad(), self._amp():
                        self.interaction.push_point(*points[0], is_neg=not positive)
                        prob = self.interaction.predict().detach()
                    self._validate_prob(prob)
                except Exception:
                    self.interaction = None
                    self.clicker.unanchor()
                    raise
                self.state['inference_seconds'] += time.perf_counter() - start
                self.prob = prob
                mask = prob.argmax(0).cpu().numpy().astype(np.uint8)
            else:
                if kind not in ('polygon', 'brush'):
                    raise ValueError('Unknown edit kind')
                region = np.zeros_like(mask)
                if kind == 'polygon':
                    if len(points) < 3:
                        raise ValueError('Polygon needs at least three points')
                    cv2.fillPoly(region, [np.array(points, np.int32)], 1)
                else:
                    if not 1 <= radius <= 200:
                        raise ValueError('Brush radius must be 1..200 pixels')
                    for p in points:
                        cv2.circle(region, p, radius, 1, -1)
                    for p, q in zip(points, points[1:]):
                        cv2.line(region, p, q, 1, 2 * radius)
                if positive:
                    mask[region > 0] = class_id
                else:
                    mask[(region > 0) & (mask == class_id)] = 0
                self.interaction = None
                self.prob, self.prob_frame = None, None
            self._snapshot(frame)
            self._invalidate(frame)
            self._write_mask(frame, mask, 'unreviewed')
            self.state['current_class'] = class_id
            self._action(kind,
                         frame=frame,
                         class_id=class_id,
                         points=points,
                         positive=positive,
                         radius=radius)
            self._save()
            return self.status()

    def seed(self, frame, revision, path):
        from annotation.references import load_labels
        with self.lock:
            self._guard(frame, revision)
            mask = load_labels(path)
            if mask.shape != tuple(reversed(self.state['size'])):
                raise ValueError('Seed mask dimensions differ from video')
            self._snapshot(frame)
            self._invalidate(frame)
            self._write_mask(frame, mask, 'unreviewed')
            self.interaction = None
            self.prob_frame = None
            self._action('seed', frame=frame, source=str(Path(path).resolve()))
            self._save()
            return self.status()

    def undo(self, frame, revision):
        with self.lock:
            self._guard(frame, revision)
            if not self.state['undo'] or self.state['undo'][-1]['frame'] != frame:
                raise ValueError('No edit to undo on this frame')
            old = self.state['undo'].pop()
            mask = np.array(Image.open(self.directory /
                                       old['info']['mask'])) if old['info'] else np.zeros_like(
                                           self.mask(frame))
            self._invalidate(frame)
            self._write_mask(frame, mask, old['info']['status'] if old['info'] else 'unreviewed')
            if old['info'] and 'dependencies' in old['info']:
                self.state['frames'][str(frame)]['dependencies'] = old['info']['dependencies']
            if old['anchor']:
                self.state['anchors'][str(frame)] = self.state['frames'][str(frame)]['mask']
            self.interaction = None
            self.prob_frame = None
            if self.clicker:
                self.clicker.unanchor()
            self._action('undo', frame=frame)
            self._save()
            return self.status()

    def commit(self, frame, revision):
        with self.lock:
            self._guard(frame, revision)
            if str(frame) not in self.state['frames']:
                raise ValueError('No annotation to commit')
            previous_anchor = self.state['anchors'].get(str(frame))
            previous_trace = list(self.state['trace'])
            self.state['anchors'][str(frame)] = self.state['frames'][str(frame)]['mask']
            try:
                self._reset_model()
            except Exception:
                if previous_anchor is not None:
                    self.state['anchors'][str(frame)] = previous_anchor
                else:
                    self.state['anchors'].pop(str(frame), None)
                self.state['trace'] = previous_trace
                self.needs_replay = True
                self._save()
                raise
            self.state['revision'] += 1
            self.state['frames'][str(frame)]['status'] = 'accepted'
            self.state['current_frame'] = frame
            self._action('commit', frame=frame)
            self._save()
            return self.status()

    def propagate(self, frame, revision, end, asynchronous=True):
        with self.lock:
            self._guard(frame, revision)
            self._frame(end)
            if frame == end or str(frame) not in self.state['frames']:
                raise ValueError('Propagation needs an annotated start and a different end')
            self.stop.clear()
            self.state['job'] = {
                'id': uuid.uuid4().hex,
                'status': 'running',
                'start': frame,
                'end': end,
                'last': frame,
                'completed': 0,
                'error': None
            }
            self._action('propagate', frame=frame, end=end)
            self._save()
            initial_status = self.status()
        if asynchronous:
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()
            # Do not wait on a lock the new inference thread may already hold.
            return initial_status
        else:
            self._run()
        return self.status()

    def _run(self):
        try:
            with self.lock:
                job = self.state['job']
                start, end = job['start'], job['end']
                reverse = end < start
                dependencies = list(self.state['frames'][str(start)].get('dependencies', []))
                dependencies += [[int(f), int(f)] for f in self.state['anchors']]
                self._reset_model()
                self._step_event({
                    'frame': start,
                    'mask': self.state['frames'][str(start)]['mask'],
                    'reverse': reverse
                })
                self.interaction = None
            for frame in range(start - 1 if reverse else start + 1, end - 1 if reverse else end + 1,
                               -1 if reverse else 1):
                if self.stop.is_set():
                    break
                with self.lock:
                    anchor = self.state['anchors'].get(str(frame))
                    event = {'frame': frame, 'reverse': reverse}
                    if anchor:
                        event.update(mask=anchor, permanent=True)
                    prob = self._step_event(event)
                    if not anchor:
                        self._write_mask(frame,
                                         prob.argmax(0).cpu().numpy().astype(np.uint8), 'generated')
                        self.state['frames'][str(frame)]['dependencies'] = dependencies + [[
                            min(start, frame), max(start, frame)
                        ]]
                    else:
                        self.state['current_frame'] = frame
                        self.state['revision'] += 1
                    job['last'] = frame
                    job['completed'] += 1
                    self._save()
                # Give waiting inspection/control requests a frame-boundary turn.
                time.sleep(0)
            with self.lock:
                job['status'] = 'completed' if job['last'] == end else 'paused'
                self._action('propagation_result',
                             start=start,
                             end=end,
                             last=job['last'],
                             status=job['status'])
                self._save()
        except Exception as exc:
            with self.lock:
                self.state['job']['status'] = 'failed'
                self.state['job']['error'] = f'{type(exc).__name__}: {exc}'
                self._save()

    def pause(self):
        self.stop.set()
        if self.thread and self.thread is not threading.current_thread():
            self.thread.join()
        return self.status()

    def resume(self):
        with self.lock:
            job = self.state['job']
            if job['status'] != 'paused':
                raise Conflict('No paused job')
            return self.propagate(job['last'], self.state['revision'], job['end'])

    def status(self):
        with self.lock:
            return {
                'directory': str(self.directory),
                'backend': str(self.cfg.backend),
                'clip': Path(self.state['image_dir']).parent.name,
                'frame_count': self.count,
                'size': self.state['size'],
                'revision': self.state['revision'],
                'current_frame': self.state['current_frame'],
                'current_class': self.state.get('current_class', 1),
                'frames': {
                    k: dict(v)
                    for k, v in self.state['frames'].items()
                },
                'anchors': sorted(map(int, self.state['anchors'])),
                'job': dict(self.state['job']),
                'actions': self.state['actions'][-100:],
                'classes': custom_names,
                'colors': custom_palette_np.tolist(),
                'inference_seconds': self.state['inference_seconds']
            }

    def inspect(self, frame, kind='overlay', class_id=None, crop=None, scale=1., alpha=.4):
        with self.lock:
            self._frame(frame)
            if kind not in ('raw', 'overlay', 'mask',
                            'class') or not 0 < scale <= 2 or not 0 <= alpha <= 1:
                raise ValueError('Invalid inspection settings')
            raw, mask = self.image(frame), self.mask(frame)
            if kind == 'raw':
                pixels = raw
            elif kind == 'mask':
                pixels = custom_palette_np[mask]
            elif kind == 'class':
                if class_id is None or not 1 <= class_id <= self.num_objects:
                    raise ValueError('Class ID required')
                pixels = np.repeat(((mask == class_id) * 255).astype(np.uint8)[..., None],
                                   3,
                                   axis=2)
            else:
                pixels = raw.copy()
                fg = mask > 0
                pixels[fg] = (raw[fg] * (1 - alpha) + custom_palette_np[mask[fg]] * alpha).astype(
                    np.uint8)
            w, h = self.state['size']
            box = list(crop) if crop else [0, 0, w, h]
            if len(box) != 4 or not (0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h):
                raise ValueError('Invalid crop bounds')
            im = Image.fromarray(pixels).crop(tuple(box))
            output_size = [max(1, round(im.width * scale)), max(1, round(im.height * scale))]
            im = im.resize(output_size)
            file = self.directory / 'exports' / f'{frame:07d}_{kind}_{uuid.uuid4().hex[:8]}.png'
            im.save(file)
            return {
                'path': str(file),
                'frame': frame,
                'revision': self.state['revision'],
                'source_size': [w, h],
                'output_size': output_size,
                'transform': {
                    'origin':
                    box[:2],
                    'source_pixels_per_output_pixel': [(box[2] - box[0]) / output_size[0],
                                                       (box[3] - box[1]) / output_size[1]]
                }
            }

    def record_review(self, frame, revision, verdict, notes):
        with self.lock:
            self._guard(frame, revision)
            if verdict not in ('acceptable', 'needs_correction', 'unresolved'):
                raise ValueError('Unknown review verdict')
            self._action('visual_review', frame=frame, verdict=verdict, notes=notes)
            self._save()
            return self.status()

    def review(self, start, end):
        with self.lock:
            self._frame(start)
            self._frame(end)
            if start > end:
                raise ValueError('Review range must ascend')
            samples = sorted(
                set(np.linspace(start, end, min(5, end - start + 1), dtype=int).tolist()))
            sheet = Image.new('RGB', (1280, 390 * ((len(samples) + 1) // 2)), '#161b22')
            draw = ImageDraw.Draw(sheet)
            for i, frame in enumerate(samples):
                entry = self.inspect(frame, scale=640 / self.state['size'][0])
                im = Image.open(entry['path'])
                sheet.paste(im, (640 * (i % 2), 390 * (i // 2) + 30))
                draw.text(
                    (640 * (i % 2) + 8, 390 * (i // 2) + 8),
                    f'Frame {frame} | {self.state["frames"].get(str(frame), {}).get("status", "unreviewed")}',
                    fill='white')
            path = self.directory / 'exports' / f'review_{start}_{end}_{self.state["revision"]}.jpg'
            sheet.save(path)
            changes = []
            previous = self.mask(start)
            for frame in range(start + 1, end + 1):
                current = self.mask(frame)
                changes.append({'frame': frame, 'classes': class_changes(previous, current)})
                previous = current
            result = {
                'path':
                str(path),
                'samples':
                samples,
                'changes':
                changes,
                'flagged_frames':
                [r['frame'] for r in changes if any(c['flagged'] for c in r['classes'])]
            }
            atomic_json(path.with_suffix('.json'), result)
            self._action('review', start=start, end=end, samples=samples)
            self._save()
            return result

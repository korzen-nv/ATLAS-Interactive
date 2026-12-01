import tempfile
from pathlib import Path
import threading
import unittest

import numpy as np
from PIL import Image
import torch
from omegaconf import OmegaConf
from fastapi.testclient import TestClient

from annotation.session import AnnotationSession, Conflict, class_changes
from annotation.server import create_app


class FakeBackend:

    def __init__(self):
        self.prob = None
        self.calls = []
        self.fail = False
        self.callback = None

    def clear_memory(self):
        self.calls = []

    def clear_sensory_memory(self):
        pass

    def step(self, image, mask=None, **kwargs):
        self.calls.append(kwargs['frame_idx'])
        if self.fail:
            raise RuntimeError('test inference failure')
        if mask is not None:
            self.prob = torch.cat([(1 - mask.max(0).values)[None], mask])
        if self.callback:
            self.callback()
        return self.prob.clone()


class FakeClick:

    def unanchor(self):
        pass

    def interact(self, image, x, y, is_positive, prev_mask):
        self.last = (x, y, is_positive)
        mask = prev_mask.clone() if prev_mask is not None else self.mask.clone()
        mask[0, 0, y, x] = float(is_positive)
        self.mask = mask
        return mask


class SessionTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.images = self.root / 'images'
        self.images.mkdir()
        for i in range(6):
            Image.fromarray(np.full((12, 20, 3), i, np.uint8)).save(self.images / f'{i:07d}.jpg')
        self.cfg = OmegaConf.create({
            'backend': 'fake',
            'device': 'cpu',
            'num_objects': 30,
            'amp': False
        })
        self.backend = FakeBackend()
        self.click = FakeClick()
        self.factory = lambda *a: (self.backend, self.click)
        self.s = AnnotationSession(self.root / 'session', self.images, self.cfg, self.factory)

    def tearDown(self):
        self.s.pause()
        self.tmp.cleanup()

    def paint(self, frame=0, obj=2):
        return self.s.edit(frame, self.s.state['revision'], 'brush', obj, [[4, 4]], radius=2)

    def test_coordinates_and_explicit_negative_target(self):
        self.paint(obj=3)
        self.s.edit(0, self.s.state['revision'], 'click', 2, [[4, 4]], positive=False)
        self.assertEqual(self.click.last, (4, 4, False))
        self.assertEqual(self.s.mask(0)[4, 4], 3)
        item = self.s.inspect(0, crop=[2, 3, 12, 9], scale=.5)
        self.assertEqual(item['output_size'], [5, 3])
        self.assertEqual(item['transform'], {
            'origin': [2, 3],
            'source_pixels_per_output_pixel': [2., 2.]
        })

    def test_stale_revision_and_undo(self):
        self.paint()
        with self.assertRaises(Conflict):
            self.s.edit(0, 0, 'click', 2, [[1, 1]])
        self.s.undo(0, self.s.state['revision'])
        self.assertFalse(self.s.mask(0).any())
        self.assertIsNone(self.s.interaction)

    def test_async_submission_returns_before_inference_finishes(self):
        self.paint()
        release = threading.Event()
        returned = threading.Event()
        self.backend.callback = lambda: release.wait(3)

        def submit():
            self.s.propagate(0, self.s.state['revision'], 5)
            returned.set()

        caller = threading.Thread(target=submit)
        caller.start()
        try:
            self.assertTrue(returned.wait(1), 'Submission blocked behind inference')
        finally:
            release.set()
            caller.join()
            self.s.pause()

    def test_anchor_preservation_backward_and_replay(self):
        self.paint(0)
        self.s.commit(0, self.s.state['revision'])
        self.paint(2, 3)
        self.s.commit(2, self.s.state['revision'])
        anchor = self.s.mask(2).copy()
        self.s.propagate(0, self.s.state['revision'], 4, asynchronous=False)
        self.assertEqual(self.s.state['job']['status'], 'completed')
        np.testing.assert_array_equal(self.s.mask(2), anchor)
        self.assertFalse('5' in self.s.state['frames'])
        old_calls = list(self.backend.calls)
        reopened = AnnotationSession(self.s.directory, backend_factory=self.factory)
        reopened._load_models()
        self.assertEqual(self.backend.calls, old_calls)
        self.s.propagate(4, self.s.state['revision'], 1, asynchronous=False)
        self.assertEqual(self.backend.calls[-3:], [3, 2, 1])

    def test_failure_and_pause(self):
        self.paint()
        self.backend.fail = True
        self.s.propagate(0, self.s.state['revision'], 5, asynchronous=False)
        self.assertEqual(self.s.state['job']['status'], 'failed')
        self.assertIn('test inference failure', self.s.state['job']['error'])
        self.backend.fail = False
        self.backend.callback = lambda: self.s.stop.set()
        self.s.propagate(0, self.s.state['revision'], 5, asynchronous=False)
        self.assertEqual(self.s.state['job']['status'], 'paused')
        self.assertNotIn('1', self.s.state['frames'])

    def test_class_swaps_and_invalid_inputs(self):
        a = np.full((12, 20), 2, np.uint8)
        b = np.full_like(a, 12)
        changes = class_changes(a, b)
        self.assertEqual({c['class_id'] for c in changes if c['flagged']}, {2, 12})
        for obj, point in [(31, [2, 2]), (2, [-1, 2]), (2, [20, 2])]:
            with self.assertRaises(ValueError):
                self.s.edit(0, 0, 'click', obj, [point])
        (self.images / '0000002.jpg').unlink()
        with self.assertRaises(ValueError):
            AnnotationSession(self.root / 'bad', self.images, self.cfg, self.factory)

    def test_edit_invalidates_predictions_preserves_other_anchor(self):
        self.paint()
        self.s.commit(0, self.s.state['revision'])
        self.s.propagate(0, self.s.state['revision'], 3, asynchronous=False)
        self.paint(2)
        self.assertEqual(self.s.state['frames']['1']['status'], 'generated')
        self.assertEqual(self.s.state['frames']['3']['status'], 'stale')
        self.assertIn('0', self.s.state['anchors'])
        self.assertEqual(self.s.state['frames']['2']['status'], 'unreviewed')

    def test_failed_recommit_preserves_anchor_and_undo_keeps_dependencies(self):
        self.paint()
        self.s.commit(0, self.s.state['revision'])
        anchor = self.s.state['anchors']['0']
        self.backend.fail = True
        with self.assertRaises(RuntimeError):
            self.s.commit(0, self.s.state['revision'])
        self.assertEqual(self.s.state['anchors']['0'], anchor)
        self.backend.fail = False
        self.s.propagate(0, self.s.state['revision'], 3, asynchronous=False)
        dependencies = self.s.state['frames']['2']['dependencies']
        self.paint(2)
        self.s.undo(2, self.s.state['revision'])
        self.assertEqual(self.s.state['frames']['2']['dependencies'], dependencies)
        self.paint(0)
        self.assertEqual(self.s.state['frames']['2']['status'], 'stale')

    def test_api_revision_and_export(self):

        def factory(directory, image_dir, cfg):
            return self.s

        app = create_app(self.root, self.root / 'runs', factory)
        with TestClient(app) as client:
            self.assertEqual(client.get('/api/status').status_code, 409)
            self.assertEqual(client.post('/api/session', json={'name': 'test'}).status_code, 200)
            self.assertEqual(
                client.post('/api/edit',
                            json={
                                'frame': 0,
                                'revision': 99,
                                'class_id': 2,
                                'points': [[1, 1]]
                            }).status_code, 409)
            self.assertEqual(client.get('/api/inspect?frame=0&kind=raw').status_code, 200)
            self.assertEqual(
                client.post('/api/pause', headers={
                    'Origin': 'https://evil.example'
                }, json={}).status_code, 403)


if __name__ == '__main__':
    unittest.main()

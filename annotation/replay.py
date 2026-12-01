"""Reproduce a saved action history through the public API in a new session."""
import argparse
import json
from pathlib import Path

from annotation.client import Client


def replay(source, name, url='http://127.0.0.1:8776'):
    state = json.loads(Path(source).read_text())
    client = Client(url)
    status = client.call(
        'session', {
            'name': name,
            'clip': Path(state['image_dir']).parent.name,
            'backend': state['config']['backend']
        })
    if status['revision']:
        raise ValueError('Replay requires an empty destination session')
    actions = state['actions']
    for index, action in enumerate(actions):
        kind = action['kind']
        base = {'frame': action.get('frame'), 'revision': status['revision']}
        if kind in ('click', 'brush', 'polygon'):
            status = client.call(
                'edit', {
                    **base, 'kind': kind,
                    'class_id': action['class_id'],
                    'points': action['points'],
                    'positive': action['positive'],
                    'radius': action.get('radius', 10)
                })
        elif kind in ('commit', 'undo'):
            status = client.call(kind, base)
        elif kind == 'seed':
            status = client.call('seed', {**base, 'path': action['source']})
        elif kind == 'propagate':
            end = action['end']
            for later in actions[index + 1:]:
                if later['kind'] == 'propagate': break
                if later['kind'] == 'propagation_result':
                    end = later['last']
                    break
            if end != base['frame']:
                client.call('propagate', {**base, 'end': end})
                status = client.wait()
        elif kind == 'review':
            client.call('review', start=action['start'], end=action['end'])
        # A recorded visual judgment is not a new observation of replayed masks.
        # Export the review images, but leave review-note to the current operator.
    return status


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source_session_json')
    parser.add_argument('new_name')
    parser.add_argument('--url', default='http://127.0.0.1:8776')
    args = parser.parse_args()
    result = replay(args.source_session_json, args.new_name, args.url)
    print(
        json.dumps(
            {
                'directory': result['directory'],
                'job': result['job'],
                'revision': result['revision']
            },
            indent=2))

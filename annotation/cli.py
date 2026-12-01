"""Agent client; all mutation commands require an explicit observed revision."""
import argparse
import json
import urllib.request
import urllib.error
import urllib.parse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8776')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('open')
    p.add_argument('name')
    p.add_argument('--clip', default='episode_000000.mp4')
    p.add_argument('--backend', choices=['cutie', 'sam31'], default='cutie')
    for name in ['status', 'pause', 'resume', 'save']:
        sub.add_parser(name)
    for name in ['edit', 'commit', 'undo', 'propagate', 'seed', 'review-note']:
        p = sub.add_parser(name)
        p.add_argument('frame', type=int)
        p.add_argument('--revision', required=True, type=int)
        if name == 'edit':
            p.add_argument('--kind', choices=['click', 'polygon', 'brush'], default='click')
            p.add_argument('--class-id', type=int, required=True)
            p.add_argument('--points', type=json.loads, required=True, help='JSON [[x,y], ...]')
            p.add_argument('--negative', action='store_true')
            p.add_argument('--radius', type=int, default=10)
        elif name == 'propagate':
            p.add_argument('--end', type=int, required=True)
        elif name == 'review-note':
            p.add_argument('--verdict',
                           required=True,
                           choices=['acceptable', 'needs_correction', 'unresolved'])
            p.add_argument('--notes', required=True)
        elif name == 'seed':
            p.add_argument('--path', required=True)
    p = sub.add_parser('inspect')
    p.add_argument('frame', type=int)
    p.add_argument('--kind', default='overlay', choices=['raw', 'overlay', 'mask', 'class'])
    p.add_argument('--class-id', type=int)
    p.add_argument('--crop')
    p.add_argument('--scale', type=float, default=1.)
    p.add_argument('--alpha', type=float, default=.4)
    p = sub.add_parser('review')
    p.add_argument('start', type=int)
    p.add_argument('end', type=int)
    data = vars(parser.parse_args())
    url = data.pop('url')
    command = data.pop('command')
    if command == 'edit':
        data['positive'] = not data.pop('negative')
    method = 'GET' if command in ['status', 'inspect', 'review'] else 'POST'
    endpoint = 'session' if command == 'open' else command
    data = {k: v for k, v in data.items() if v is not None}
    url += '/api/' + endpoint
    if method == 'GET':
        url += '?' + urllib.parse.urlencode(data)
        body = None
    else:
        body = json.dumps(data).encode()
    request = urllib.request.Request(url,
                                     data=body,
                                     method=method,
                                     headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(request, timeout=1800) as response:
            print(json.dumps(json.load(response), indent=2))
    except urllib.error.HTTPError as exc:
        print(exc.read().decode())
        raise SystemExit(1)


if __name__ == '__main__':
    main()

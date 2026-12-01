"""Small Python client for scripts; revisions remain explicit on mutation calls."""
import json
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from urllib.parse import urlencode


class Client:

    def __init__(self, url='http://127.0.0.1:8776'):
        self.url = url

    def call(self, operation, data=None, **query):
        url = self.url + '/api/' + operation
        if query:
            url += '?' + urlencode(query)
        request = Request(url,
                          data=json.dumps(data).encode() if data is not None else None,
                          headers={'Content-Type': 'application/json'})
        try:
            with urlopen(request, timeout=1800) as response:
                return json.load(response)
        except HTTPError as exc:
            raise RuntimeError(exc.read().decode()) from exc

    def wait(self, timeout=1800):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            status = self.call('status')
            if status['job']['status'] != 'running':
                if status['job']['status'] == 'failed':
                    raise RuntimeError(status['job']['error'])
                return status
            time.sleep(.25)
        raise TimeoutError('Propagation still running; use status or pause')

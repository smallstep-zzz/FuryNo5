"""Small Python/REST client for FHA: consume state in code, print only changes."""
import argparse
import json
import os
from urllib.parse import urlencode
from urllib.request import build_opener, ProxyHandler, Request


def apply_patch(before, patch):
    if not isinstance(patch, dict):
        return patch
    result = dict(before) if isinstance(before, dict) else {}
    for key, value in patch.items():
        if value is None:
            result.pop(key, None)
        else:
            result[key] = apply_patch(result.get(key), value)
    return result


class InspectorClient:
    def __init__(self, url=None, *, consumer='FHA'):
        self.opener = build_opener(ProxyHandler({}))
        configured = url or os.environ.get('INSPECTOR_URL')
        self.url = (configured or 'http://127.0.0.1:8877').rstrip('/')
        if not configured:
            try:
                with self.opener.open('http://127.0.0.1:8879/api/health', timeout=.5) as response:
                    if json.load(response).get('mode') == 'agent_gateway':
                        self.url = 'http://127.0.0.1:8879'
            except (OSError, ValueError):
                pass
        self.consumer = consumer
        self.state = None

    def _request(self, path, payload=None):
        request = Request(self.url+path, data=json.dumps(payload).encode() if payload is not None else None,
                          headers={'Content-Type': 'application/json'})
        with self.opener.open(request, timeout=120) as response:
            return json.load(response)

    def current(self, *, session=None):
        query = {}
        if session:
            query['session'] = session
        if self.state:
            query['since'] = self.state['rev']
        result = self._request('/api/context?' + urlencode(query))
        if result.get('reset'):
            self.state = result['snapshot']
        elif 'patch' in result and self.state:
            self.state = apply_patch(self.state, result['patch'])
            self.state['rev'] = result['rev']
        elif 'schema' in result:
            self.state = result
        if self.state and self.state.get('model'):
            from .points import target
            self._request('/api/view/ack', {'consumer': self.consumer, 'session': session,
                                          'rev': self.state['rev'], 'target': target(self.state)})
        return result

    def point(self, ref=None, *, kinds=(), offset=0, limit=40, since=None):
        if ref is None:
            ref = self._request('/api/focus')['ref']
        query = '?' + urlencode({'since': since}) if since else ''
        result = self._request('/api/points/'+ref+query)
        if result.get('snapshot'):
            from .points import target
            self._request('/api/points/'+ref+'/ack', {'consumer': self.consumer, 'rev': result['rev'],
                                                    'target': target(result['snapshot'])})
        if kinds:
            result['details'] = {}
            for kind in kinds:
                result['details'][kind] = self._request('/api/points/'+ref+'?'+urlencode({
                    'kind': kind, 'offset': offset, 'limit': limit}))['data']
        return result


def inspect_point(ref=None, *, url=None, kinds=(), consumer='FHA', offset=0, limit=40, since=None):
    return InspectorClient(url, consumer=consumer).point(ref, kinds=kinds, offset=offset, limit=limit, since=since)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ref', nargs='?')
    parser.add_argument('--url')
    parser.add_argument('--consumer', default='FHA')
    parser.add_argument('--kind', action='append', default=[])
    parser.add_argument('--offset', type=int, default=0)
    parser.add_argument('--limit', type=int, default=40)
    parser.add_argument('--since')
    args = parser.parse_args()
    value = inspect_point(args.ref, url=args.url, kinds=args.kind, consumer=args.consumer,
                          offset=args.offset, limit=args.limit, since=args.since)
    print(json.dumps(value, ensure_ascii=False, separators=(',', ':')))


if __name__ == '__main__':
    main()

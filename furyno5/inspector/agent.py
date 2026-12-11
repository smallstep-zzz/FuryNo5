"""Text-only CLI for FHA, Claude, Codex and ordinary shell clients."""
import argparse
import json
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8877')
    parser.add_argument('action', choices=['context', 'detail', 'models', 'model', 'select', 'benchmark', 'job'])
    parser.add_argument('--model')
    parser.add_argument('--component', default='model')
    parser.add_argument('--entry', default='forward')
    parser.add_argument('--step')
    parser.add_argument('--session')
    parser.add_argument('--job')
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--since', help='Only semantic changes since this context revision')
    parser.add_argument('--rev', help='Require detail to match this context revision')
    parser.add_argument('--kind', default='ops', choices=['overview', 'ops', 'tensors', 'tcl', 'neighbors', 'metrics', 'profile', 'identity', 'optimization'])
    parser.add_argument('--offset', type=int, default=0)
    parser.add_argument('--limit', type=int, default=40)
    parser.add_argument('--full', action='store_true', help='Explicitly print the complete model graph')
    args = parser.parse_args()
    query, payload = {}, None
    if args.action in ('select', 'benchmark'):
        if not args.model:
            parser.error('--model is required')
        payload = {'model': args.model, 'component': args.component, 'entry': args.entry}
        if args.action == 'select':
            payload.update(step=args.step, session=args.session or 'agent')
        else:
            payload['repeats'] = args.repeats
    elif args.action in ('model', 'job'):
        query['id'] = args.model if args.action == 'model' else args.job
        if not query['id']:
            parser.error('--model or --job is required')
    if args.action in ('context', 'detail'):
        if args.session:
            query['session'] = args.session
        if args.action == 'context' and args.since:
            query['since'] = args.since
        if args.action == 'detail':
            query.update(kind=args.kind, offset=args.offset, limit=args.limit)
            if args.rev:
                query['rev'] = args.rev
    target = args.url.rstrip('/') + '/api/' + ('context/detail' if args.action == 'detail' else args.action) + ('?' + urlencode(query) if query else '')
    request = Request(target, data=json.dumps(payload).encode() if payload else None,
                      headers={'Content-Type': 'application/json'})
    with urlopen(request, timeout=120) as response:
        result = json.load(response)
        if args.action == 'model' and not args.full:
            result = {**{k: result[k] for k in ('id', 'name', 'identity')},
                      'components': [{'id': c['id'], 'kind': c['kind'], 'kernels': len(c['kernels']),
                          'entries': {name: len(e['steps']) for name, e in c['entries'].items()}}
                          for c in result['components']]}
        print(json.dumps(result, ensure_ascii=False, separators=(',', ':')))


if __name__ == '__main__':
    main()

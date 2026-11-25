"""Immutable user references and explicit, revision-matched read receipts."""
import json
from pathlib import Path
import re
import time
from uuid import uuid4

from .context import detail
from .worker import save


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', value):
        raise ValueError('Invalid identifier')
    return value


def target(snapshot):
    selection = snapshot.get('selection') or {}
    return {'server': snapshot.get('server'), 'model': snapshot.get('model', {}).get('id'),
            'artifact': snapshot.get('model', {}).get('artifact'), 'component': snapshot.get('component'),
            'entry': snapshot.get('entry'), 'step': selection.get('id'), 'kernel': selection.get('kernel')}


class Points:
    def __init__(self, app):
        self.app = app
        self.root = app.data/'points'
        self.root.mkdir(exist_ok=True)

    def context(self, session=None):
        suffix = '-' + identifier(session) if session else ''
        full = json.loads((self.app.data/f'context-full{suffix}.json').read_text())
        snapshot = json.loads((self.app.data/f'context{suffix}.json').read_text())
        if full['revision'] != snapshot['rev']:
            raise BlockingIOError('View is changing; retry after selection settles')
        return snapshot, full

    def create(self, payload):
        with self.app.guard:
            snapshot, full = self.context(payload.get('session'))
            if payload.get('rev') != snapshot['rev']:
                raise BlockingIOError('View changed; synchronize the view before pointing')
            focus = payload.get('focus') or {}
            if not isinstance(focus, dict):
                raise ValueError('focus must be an object')
            focus = {k: str(focus[k])[:300] for k in ('panel', 'field', 'quote') if focus.get(k)}
            lines = payload.get('lines')
            if lines is not None:
                source = (full.get('kernel', {}).get('tcl', {}).get('text') or '').splitlines()
                if (not isinstance(lines, list) or len(lines) != 2 or any(type(n) is not int for n in lines)
                        or not 1 <= lines[0] <= lines[1] <= len(source)):
                    raise ValueError('TCL line range is outside the selected source')
                focus['lines'] = lines
            ref = self.app.server_id + '.p_' + uuid4().hex[:24]
            record = {'ref': ref, 'rev': snapshot['rev'], 'snapshot': snapshot,
                      'focus': focus, 'note': str(payload.get('note', ''))[:500],
                      'target': target(snapshot), 'created_at': time.time()}
            save(self.root/(ref+'.json'), {**record, 'full': full})
            session = identifier(full['session'])
            save(self.root/('latest-'+session+'.json'), {'ref': ref})
            save(self.root/'latest.json', {'ref': ref})
            return {k: v for k, v in record.items() if k not in ('target', 'created_at')}

    def get(self, ref):
        if not re.fullmatch(re.escape(self.app.server_id) + r'\.p_[a-f0-9]{24}', ref):
            raise FileNotFoundError('Reference belongs to another server or is invalid')
        return json.loads((self.root/(ref+'.json')).read_text())

    def latest(self, session=None):
        name = 'latest-'+identifier(session)+'.json' if session else 'latest.json'
        return json.loads((self.root/name).read_text())

    def read(self, ref, *, kind=None, offset=0, limit=40, since=None):
        record = self.get(ref)
        if since == record['rev'] and kind is None:
            return {'ref': ref, 'rev': record['rev'], 'changed': False}
        if kind:
            model = self.app.catalog.inspect(record['full']['model_id'])
            if model['identity'] != record['full']['artifact_metadata_identity']:
                raise BlockingIOError('Artifact changed since this reference was created')
            if kind == 'tcl' and record['focus'].get('lines') and offset == 0:
                start, stop = record['focus']['lines']
                offset, limit = start - 1, min(limit, stop - start + 1)
            data = detail(record['full'], model, kind, offset=offset, limit=limit)
            if len(json.dumps(data).encode()) > 32768:
                raise ValueError('Detail exceeds 32 KiB; request fewer rows/lines')
            return {'ref': ref, 'rev': record['rev'], 'kind': kind, 'data': data}
        return {k: v for k, v in record.items() if k not in ('full', 'target', 'created_at')}

    def acknowledge(self, payload, *, ref=None):
        consumer = identifier(payload.get('consumer', 'FHA'))
        if ref:
            record = self.get(ref)
            snapshot, expected = record['snapshot'], record['target']
            path = self.root/(ref+'.receipt.json')
        else:
            snapshot, full = self.context(payload.get('session'))
            expected = target(snapshot)
            path = self.app.data/('view-receipt-'+identifier(full['session'])+'.json')
        if payload.get('rev') != snapshot['rev'] or payload.get('target') != expected:
            raise BlockingIOError('Read receipt target/revision does not match the referenced view')
        receipt = {'consumer': consumer, 'rev': snapshot['rev'], 'target': expected,
                   'received_at': time.time(), 'matched': True,
                   'meaning': 'client parsed this exact target; not proof of LLM comprehension'}
        save(path, receipt)
        return receipt

    def receipt(self, *, ref=None, session=None):
        path = self.root/(ref+'.receipt.json') if ref else self.app.data/('view-receipt-'+identifier(session)+'.json')
        if ref:
            self.get(ref)
        return json.loads(path.read_text()) if path.is_file() else {'matched': False}

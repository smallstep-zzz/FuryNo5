"""Merge as many live plan steps per compiled Runnable as the SDK accepts.

Usage: python -m tplmachine.merging.maxmerge WORKDIR OUTDIR --rules RULES.json --model NAME [--cap N]

1. Plan greedily: a group grows until the cap or until it would hold both ends of a
   known conflict (the fewest cuts that separate every conflict).
2. Compile groups in parallel. For a failing group, bisect its minimal failing window
   [s, e) (end first, then start) and record "steps s and e-1 cannot share a group".
   Replan only inside that group.
3. When every group compiles, try to coalesce neighbours no known conflict separates.

Conflicts are stored as rules keyed by the window's TCL-source and wiring signature, so
identical windows (other layers, other models) are cut without compiling. A step that
fails alone is left to its package EDF. Compiler kills (OOM, signals) are retried and
never recorded as conflicts. A new compile starts only with enough cgroup headroom.
"""
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .plan import live_steps, load


def window_signature(live, khash, s, e):
    """Kernel sources and dataflow of live steps [s, e), independent of tensor names."""
    first, parts = {}, []
    for i in range(s, e):
        ins = []
        for name in live[i]['inputs']:
            if name not in first:
                first[name] = ('x', len(first))
            ins.append(first[name])
        parts.append((khash[i], ins))
        for j, out in enumerate(live[i]['outputs']):
            first[out] = ('w', i - s, j)
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:24]


def plan_groups(lo, hi, cap, conflicts, solo):
    """Fewest groups covering [lo, hi): no group holds both ends of a conflict (s, t)."""
    groups, start = [], lo
    while start < hi:
        if start in solo:
            groups.append((start, start + 1))
            start += 1
            continue
        end = min(start + cap, hi)
        end = min([end] + [t for s, t in conflicts if start <= s and t < end] + [i for i in solo if start < i < end])
        groups.append((start, end))
        start = end
    return groups


def localize(compiles, s0, e0):
    """Minimal failing window inside a failing [s0, e0), assuming failures are monotone."""
    if not compiles(s0, s0 + 1):
        return s0, s0 + 1
    lo, hi = s0 + 1, e0
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if compiles(s0, mid):
            lo = mid
        else:
            hi = mid
    end = hi
    if not compiles(end - 1, end):
        return end - 1, end
    lo, hi = s0, end - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if compiles(mid, end):
            hi = mid
        else:
            lo = mid
    return lo, end


def free_bytes():
    """Container headroom; page cache is reclaimable although cgroup v2 counts it."""
    try:
        limit = open('/sys/fs/cgroup/memory.max').read().strip()
        stat = dict(line.split() for line in open('/sys/fs/cgroup/memory.stat'))
        used = sum(int(stat.get(k, 0)) for k in ('anon', 'shmem', 'kernel'))
        return (int(limit) if limit != 'max' else 1 << 62) - used
    except (OSError, ValueError):
        return 1 << 62


def wait_for_memory(reserve_gib):
    while free_bytes() < reserve_gib << 30:
        time.sleep(5)


class WorkerFailure(RuntimeError):
    """The compile worker died without an SDK verdict (missing module, signal, kill), so nothing is known about mergeability."""


def run_worker(root, start, end, out, timeout, *, runner=subprocess.run, attempts=4, pause=30, wait=lambda: None,
               note=lambda **fields: None):
    """Compile one window in a child process. Returns (ok, detail) for an SDK verdict (exit 0, 2, 3) or a timeout.

    Any other exit is retried and, if it keeps happening, raises WorkerFailure: it must never be stored as an
    incompatibility, because a rule learned from a broken environment (for example a missing torch) blocks merges for
    every later model that shares the rules file.
    """
    for attempt in range(attempts):
        wait()
        try:
            p = runner([sys.executable, '-m', 'tplmachine.merging.compile_worker', str(root), str(start), str(end), str(out)],
                       capture_output=True, text=True, timeout=timeout or None)
        except subprocess.TimeoutExpired:
            return False, json.dumps({'error': f'timeout {timeout}s'})
        detail = (p.stdout.strip().splitlines() or [p.stderr.strip()[-300:]])[-1]
        if p.returncode == 0:
            return True, detail
        if p.returncode in (2, 3):
            return False, detail
        note(event='retry', start=start, end=end, returncode=p.returncode, attempt=attempt, detail=detail[-200:])
        time.sleep(pause)
    raise WorkerFailure(f'window {start}-{end}: worker exited {p.returncode} {attempts} times without a verdict: {detail[-300:]}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('root'); ap.add_argument('out', type=Path)
    ap.add_argument('--rules', type=Path, required=True); ap.add_argument('--model', required=True)
    ap.add_argument('--cap', type=int, default=64)  # 256-step neighbours hit HAL PXI-122 on RNGD
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--timeout', type=int, default=0)  # seconds; 0 = no limit
    ap.add_argument('--coalesce-rounds', type=int, default=3)
    ap.add_argument('--reserve-gib', type=int, default=24)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    plan, sources = load(a.root)
    live = live_steps(plan)
    n = len(live)
    khash = [hashlib.sha256(sources[s['kernel']].encode()).hexdigest()[:16] for s in live]
    lock = threading.Lock()
    log = open(a.out / 'maxmerge.jsonl', 'a')

    def note(**kw):
        with lock:
            log.write(json.dumps({'t': round(time.time()), **kw}) + '\n'); log.flush()

    results = {}
    for p in a.out.glob('[0-9]*_[0-9]*.json'):
        m = json.loads(p.read_text())
        results[(m['start'], m['end'])] = (True, '')
    if (a.out / 'results.jsonl').exists():
        for line in open(a.out / 'results.jsonl'):
            r = json.loads(line)
            results.setdefault((r['start'], r['end']), (r['ok'], r.get('detail', '')[-300:]))
    resfile = open(a.out / 'results.jsonl', 'a')

    def compiles(s, e):
        with lock:
            if (s, e) in results:
                return results[(s, e)][0]
        ok, detail = run_worker(a.root, s, e, a.out, a.timeout, wait=lambda: wait_for_memory(a.reserve_gib), note=note)
        with lock:
            results[(s, e)] = (ok, detail)
            resfile.write(json.dumps({'start': s, 'end': e, 'ok': ok, 'detail': detail}) + '\n'); resfile.flush()
        return ok

    rules = json.loads(a.rules.read_text()) if a.rules.exists() else []
    conflicts, solo = set(), set()

    def apply_rule(r):
        length, added = r['length'], 0
        for i in range(n - length + 1):
            if khash[i] == r['first'] and khash[i + length - 1] == r['last'] and window_signature(live, khash, i, i + length) == r['sig']:
                if length == 1:
                    solo.add(i)
                else:
                    conflicts.add((i, i + length - 1))
                added += 1
        return added
    for r in rules:
        apply_rule(r)
    note(event='start', model=a.model, live=n, rules=len(rules), preset_conflicts=len(conflicts), preset_solo=len(solo))

    def learn(s, e):
        sig = window_signature(live, khash, s, e)
        detail = results.get((s, e), (False, ''))[1]
        with lock:
            rule = next((r for r in rules if r['sig'] == sig), None)
            new = rule is None
            if new:
                rule = {'sig': sig, 'length': e - s, 'first': khash[s], 'last': khash[e - 1], 'detail': detail,
                        'kernels': [live[i]['kernel'] for i in range(s, e)], 'example': {'model': a.model, 'start': s, 'end': e}}
                rules.append(rule)
            count = apply_rule(rule)
        note(event='conflict', start=s, end=e, length=e - s, instances=count, new_rule=new, detail=detail[-200:])

    def timed_out(s, e):
        return 'timeout' in results.get((s, e), (True, ''))[1]

    def settle(group):
        s, e = group
        if compiles(s, e):
            return [group]
        if e - s == 1:
            return []
        if timed_out(s, e):  # too slow to compile, not incompatible: split without a rule
            mid = (s + e) // 2
            return settle((s, mid)) + settle((mid, e))
        learn(*localize(compiles, s, e))
        with lock:
            cs, so = sorted(conflicts), set(solo)
        return [g for sub in plan_groups(s, e, a.cap, cs, so) for g in settle(sub)]

    with ThreadPoolExecutor(a.workers) as pool:
        with lock:
            initial = plan_groups(0, n, a.cap, sorted(conflicts), set(solo))
        final = sorted(g for part in pool.map(settle, initial) for g in part)
        note(event='settled', groups=len(final))
        for rnd in range(a.coalesce_rounds):
            pairs, i = [], 0
            while i < len(final) - 1:
                (s1, e1), (s2, e2) = final[i], final[i + 1]
                blocked = (e1 != s2 or e2 - s1 > a.cap or s1 in solo or s2 in solo
                           or any(s1 <= s < e1 <= t < e2 for s, t in conflicts))
                if blocked:
                    i += 1
                else:
                    pairs.append(i); i += 2
            oks = list(pool.map(lambda i: compiles(final[i][0], final[i + 1][1]), pairs))
            for i, ok in zip(pairs, oks):
                if not ok and not timed_out(final[i][0], final[i + 1][1]):
                    learn(*localize(compiles, final[i][0], final[i + 1][1]))
            joined = {i for i, ok in zip(pairs, oks) if ok}
            merged, i = [], 0
            while i < len(final):
                if i in joined:
                    merged.append((final[i][0], final[i + 1][1])); i += 2
                else:
                    merged.append(final[i]); i += 1
            note(event='coalesce', round=rnd, tried=len(pairs), merged=len(joined), groups=len(merged))
            final = merged
            if not joined:
                break

    fallback = sorted(set(range(n)) - {i for s, e in final for i in range(s, e)})
    (a.out / 'final.json').write_text(json.dumps({'model': a.model, 'live_steps': n, 'groups': final,
                                                  'fallback_steps': fallback, 'conflicts': len(conflicts), 'solo': sorted(solo)}))
    with open(str(a.rules) + '.lock', 'w') as guard:  # models compiling on this host share the rule file
        fcntl.flock(guard, fcntl.LOCK_EX)
        stored = json.loads(a.rules.read_text()) if a.rules.exists() else []
        known = {r['sig'] for r in stored}
        stored += [r for r in rules if r['sig'] not in known]
        tmp = a.rules.with_suffix('.tmp'); tmp.write_text(json.dumps(stored, indent=1)); tmp.replace(a.rules)
    note(event='done', groups=len(final), fallback=len(fallback), rules=len(rules))
    print(json.dumps({'model': a.model, 'live_steps': n, 'groups': len(final), 'largest': max((e - s for s, e in final), default=0),
                      'fallback_steps': len(fallback), 'conflicts': len(conflicts), 'rules': len(rules)}))
    return 0


if __name__ == '__main__':
    sys.exit(main())

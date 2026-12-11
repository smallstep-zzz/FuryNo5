"""Bounded, observed Task windows; never infer operator/VE/DPE attribution."""
import math


def interval(event):
    start, duration = event.get('ts'), event.get('dur')
    if (event.get('ph') != 'X' or type(start) not in (int, float)
            or type(duration) not in (int, float) or not math.isfinite(start)
            or not math.isfinite(duration) or duration < 0):
        return None
    return start, start + duration


def union(spans):
    end, total = -math.inf, 0
    for start, stop in sorted(spans):
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


def device_profile(events, *, limit=8):
    """Merge overlapping cluster Tasks only within one recorded execution identity.

    Windows are time observations, not compiler partitions or source operators.
    Different execution identities can overlap; their window percentages are not additive.
    """
    groups, all_spans = {}, []
    for event in events:
        span = interval(event)
        if '::Task' not in event.get('name', '') or span is None:
            continue
        args = event.get('args') or {}
        # Unknown UID must not accidentally correlate unrelated Tasks.
        identity = tuple(str(args.get(k, 'unknown'))[:80] for k in
                         ('device_index', 'chip_index', 'stream_id', 'uid'))
        if identity[-1] == 'unknown':
            identity += (str(len(all_spans)),)
        lane = (str(args.get('cluster_index', 'unknown'))[:40], str(event.get('tid', 'unknown'))[:40])
        groups.setdefault(identity, []).append((*span, lane))
        all_spans.append(span)
    busy = union(all_spans)
    origin = min((a for a, _ in all_spans), default=0)
    rows = []
    for group_index, (identity, spans) in enumerate(groups.items()):
        windows = []
        for start, stop, lane in sorted(spans):
            if not windows or start >= windows[-1]['stop']:
                windows.append(dict(start=start, stop=stop, lanes={lane}, tasks=1))
            else:
                window = windows[-1]
                window['stop'] = max(window['stop'], stop)
                window['lanes'].add(lane)
                window['tasks'] += 1
        for index, window in enumerate(windows):
            duration = window['stop'] - window['start']
            rows.append(dict(id=f'execution-{group_index}-window-{index}',
                device=identity[0], chip=identity[1], stream=identity[2], uid=identity[3],
                start_us=round(window['start']-origin, 3), device_us=round(duration, 3),
                busy_percent=round(100*duration/busy, 2) if busy else 0,
                task_events=window['tasks'], lanes=len(window['lanes']), attribution='task_only'))
    rows.sort(key=lambda row: (-row['device_us'], row['id']))
    transfers = {}
    for direction in ('h2d', 'd2h'):
        spans = [span for event in events if event.get('name', '').endswith('::'+direction)
                 and (span := interval(event)) is not None]
        transfers[direction+'_us'] = round(union(spans), 3) if spans else None
    return dict(schema='furyfast.device-profile.v1', device_busy_us=round(busy, 3),
        task_windows_total=len(rows), hotspots=rows[:limit], transfers=transfers,
        operator_attribution='unavailable', engine_attribution='not_exposed_by_task_trace',
        scope='Separate official profiled request; overlapping cluster Tasks merged within execution identity. '
              'Task windows are not source operators or EDF tiles; percentages across executions may overlap.')


if __name__ == '__main__':
    import argparse
    import json
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    events = json.loads(args.trace.read_text())['traceEvents']
    args.output.write_text(json.dumps(device_profile(events), ensure_ascii=False, indent=2)+'\n')

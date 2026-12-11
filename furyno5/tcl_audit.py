"""Model-independent bulk TCL cycle estimates; no EDF generation or NPU execution."""
from collections import Counter, defaultdict
from functools import partial
from hashlib import sha256
import math
from pathlib import Path
import os
import tempfile

from .io import InputError, digest, read_json, write_json, write_sample_index, iter_sample_index, canonical
from .improvement import collect
from .official_tools import capabilities, evaluate

SOURCE_LIMIT = 1024**2


def _source(text):
    if not isinstance(text, str) or not text.strip() or len(text.encode()) > SOURCE_LIMIT:
        raise InputError('TCL must be nonempty UTF-8 text of at most1MiB')
    return sha256(text.encode()).hexdigest()


def inventory(sources=(), plans=()):
    """Index written TCL and optional plan metadata, without opening EDF/weights."""
    rows, issues = {}, []
    source_bytes = 0

    def add(text, origin, base=None, recipe=None, plan=None, kernel=None, calls=None, scopes=None):
        nonlocal source_bytes
        key = _source(text)
        if key not in rows:
            if len(rows) >= 100000:
                raise InputError('Audit exceeds100000 unique TCL sources; split the inputs explicitly')
            source_bytes += len(text.encode())
            if source_bytes > 256*1024**2:
                raise InputError('Source inventory exceeds256MiB; split inputs and reuse the shared estimate cache')
        base, recipe = base or {}, recipe or {}
        declared = base.get('source_identity', {}).get('source_sha256')
        if declared and declared != key:
            raise InputError('Retained TCL source hash mismatch')
        inputs, outputs = base.get('inputs', []), base.get('outputs', [])
        metadata = {direction: [{k: spec.get(k) for k in ('shape', 'dtype', 'stride')}
                               for spec in specs] for direction, specs in [('inputs', inputs), ('outputs', outputs)]}
        semantic = {**metadata, 'rule': base.get('tcl_rule'), 'recipe': recipe}
        # A declared contract is only a comparison key, never a semantic proof.
        contract_key = digest(semantic) if inputs and outputs else None
        context = dict(origin=str(origin), plan=plan, kernel=kernel, calls=calls,
                       contract_key=contract_key, operator=base.get('tcl_rule', recipe.get('kind', 'unknown')),
                       declared_contract=semantic if contract_key else None,
                       dtype=','.join(sorted({spec.get('dtype', 'unknown') for spec in inputs})),
                       shape=inputs[0].get('shape') if inputs else None, scopes=scopes or [])
        row = rows.setdefault(key, dict(tcl_sha256=key, text=text, contexts=[]))
        if context not in row['contexts']:
            row['contexts'].append(context)

    for root in dict.fromkeys(map(str, sources)):
        path = Path(root).expanduser().resolve()
        paths = sorted(p for p in path.rglob('*') if p.suffix in ('.tc', '.tcl')) if path.is_dir() else [path]
        if not paths:
            issues.append(dict(input=str(path), error='No written TCL sources found'))
        for source in paths:
            try:
                if source.is_symlink() or source.stat().st_size > SOURCE_LIMIT:
                    raise InputError('Source symlink/size admission rejected')
                base = {}
                receipt = source.parent/'result.json'
                if receipt.is_file():
                    base = read_json(receipt).get('base_contract', {})
                add(source.read_bytes().decode('utf-8'), source, base)
            except (OSError, ValueError, TypeError, AttributeError) as error:
                issues.append(dict(input=str(source), error=str(error)[:1000]))

    for root in dict.fromkeys(map(str, plans)):
        path = Path(root).expanduser().resolve()
        if path.is_dir():
            path = path/'execution-plan.json'
        try:
            plan = read_json(path)
            recipes_path = path.parent/'kernel-recipes.json'
            recipes = read_json(recipes_path) if recipes_path.is_file() else {}
            uses, scopes = Counter(), defaultdict(set)
            for entry in plan['entries'].values():
                for step in entry['steps']:
                    uses[step['kernel']] += 1
                    if step.get('scope'):
                        scopes[step['kernel']].add(step['scope'])
            for key, calls in uses.items():
                try:
                    kernel = plan['kernels'][key]
                    # Only the neighbouring JSON is opened; the EDF need not exist.
                    contract_path = Path(kernel['edf_path']).parent/'contract.json'
                    if not contract_path.is_absolute():
                        contract_path = path.parent/contract_path
                    base = read_json(contract_path)
                    if base.get('edf_sha256') != kernel['edf_sha256']:
                        raise InputError('Plan/contract EDF identity differs')
                    text = base.get('graph_metadata')
                    recipe = {k: v for k, v in recipes.get(key, {}).items() if k in ('kind', 'specs', 'attrs')}
                    add(text, contract_path, base, recipe, str(path), key, calls, sorted(scopes[key]))
                except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
                    issues.append(dict(input=str(path), kernel=key, calls=calls, error=str(error)[:1000]))
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            issues.append(dict(input=str(path), error=str(error)[:1000]))
    return list(rows.values()), issues


def rank(rows, costs, *, target, baseline=None, slowdown_ratio=1.5):
    previous = defaultdict(list)
    if baseline is not None:
        if baseline.get('schema') != 'furyno5.tcl-audit.v1' or baseline.get('target') != target:
            raise InputError('Baseline schema/target differs; no comparison performed')
        if not isinstance(baseline.get('rows'), list):
            raise InputError('Baseline needs a row list or a supported row index')
        for item in baseline['rows']:
            if item.get('status') == 'estimated' and type(item.get('estimated_cycles')) is int and item['estimated_cycles'] > 0:
                for context in item['contexts']:
                    if context.get('contract_key'):
                        previous[context['contract_key']].append(item)
    result = []
    for row in rows:
        cost = costs.get(row['tcl_sha256'], {})
        cycles = cost.get('estimated_cycles')
        valid = cost.get('status') == 'estimated' and type(cycles) is int and cycles > 0
        item = {k: v for k, v in row.items() if k != 'text'}
        item.update(status='estimated' if valid else 'estimate_unavailable', estimated_cycles=cycles if valid else None,
                    evaluation_status=cost.get('status', 'not_evaluated'), reported_cycles=cost.get('reported_cycles'),
                    failure=cost.get('message') if not valid else None, comparisons=[])
        calls = sum(c['calls'] for c in row['contexts'] if c['calls'] is not None)
        item['plan_calls'] = calls
        item['estimated_serial_cycles_sum'] = cycles*calls if valid and calls else None
        if valid:
            for contract_key in sorted({c['contract_key'] for c in row['contexts'] if c['contract_key']}):
                peers = previous[contract_key]
                # Multiple different baseline implementations are ambiguous, not a free best-case oracle.
                peers = {p['tcl_sha256']: p for p in peers}
                if len(peers) == 1:
                    prior = next(iter(peers.values()))
                    ratio = cycles/prior['estimated_cycles']
                    item['comparisons'].append(dict(contract_key=contract_key, baseline_tcl_sha256=prior['tcl_sha256'],
                        baseline_cycles=prior['estimated_cycles'], ratio=ratio, review=ratio >= slowdown_ratio,
                        semantic_equivalence='not_established_by_metadata'))
                elif peers:
                    item['comparisons'].append(dict(contract_key=contract_key, status='ambiguous_baseline'))
        result.append(item)
    return sorted(result, key=lambda row: (row['estimated_cycles'] is None, -(row['estimated_serial_cycles_sum'] or row['estimated_cycles'] or 0), row['tcl_sha256']))


def markdown(report):
    def cell(value):
        return str(value).replace('|', '\\|').replace('\n', ' ')[:180]
    lines = ['# TCL 정적 예상 비용 점검', '',
             '**용도: 컴파일 전 후보 선별을 위한 보조 정보입니다. 실제 병목의 주판정은 실행 추적과 반복 실측으로 합니다.**', '',
             f"- 고유 TCL {len(report['rows'])}개 / 예상 비용 확보 {report['estimated']}개 / 분석 불가 {len(report['rows'])-report['estimated']}개",
             f"- 평가기의0응답 {report['zero_cycle_unmodeled']}개는 비용 미확정으로 기록했습니다. 실제 실행 시간0이라는 뜻이 아닙니다.",
             '- 공식 TCL 정적 예상 사이클입니다. EDF 생성·NPU 실행·모델 가중치 로드는 하지 않았습니다.',
             '- 호출 횟수×예상 사이클 합은 정적 우선순위이며 실제 모델 지연 시간이 아닙니다.',
             '- 기준 보고서가 없으면 예상보다 느리다는 판정을 하지 않습니다.', '',
             '## 점검 우선순위', '', '| TCL 명세 | 연산군 | 모델 계획 호출 수 | 예상 사이클/회 | 정적 합 |',
             '|---|---|---:|---:|---:|']
    for row in report['rows'][:30]:
        families = ','.join(sorted({c['operator'] for c in row['contexts']}))
        label=f"[{row['tcl_sha256'][:16]}](parts/{row['tcl_sha256']}.json)"
        lines.append('| '+ ' | '.join(map(cell, [label, families, row['plan_calls'], row['estimated_cycles'], row['estimated_serial_cycles_sum']]))+' |')
    lines += ['', '## 기준 대비 증가 후보', '']
    comparisons = [(r, c) for r in report['rows'] for c in r['comparisons'] if c.get('review')]
    if not comparisons:
        lines.append('기준 대비 증가 후보가 없거나 비교 가능한 기준이 없습니다. 전체 정상 판정은 아닙니다.')
    for row, comparison in comparisons:
        lines.append(f"- `{row['tcl_sha256'][:16]}`: {comparison['baseline_cycles']}→{row['estimated_cycles']} cycles, {comparison['ratio']:.2f}배. 동일 계약·수치 검증 후 최적화를 검토합니다.")
    if report['baseline_tool_differs']:
        lines += ['', '기준과 평가 도구/정책이 달라졌습니다. 비용 변화에 도구 변경도 포함될 수 있습니다.']
    lines += ['', '## 누락·실패와 재현', '',
              '전체 계약·shape·dtype·scope·원본 경로·오류는 `report.json`, 공식 명령·로그는 `batches/`에 있습니다.',
              f"수집 누락 {len(report['discovery_issues'])}건. 분석 불가·타임아웃은 비용0이나 지원 불가로 해석하지 않습니다.", '']
    lines += ['## 모델 계획별 정적 비용', '', '| 계획 | 비용 확보 호출 / 연결 호출 | 알려진 사이클 합 | 누락 |', '|---|---:|---:|---:|']
    for plan in report['plans']:
        lines.append('| '+' | '.join(map(cell, [plan['path'], f"{plan['estimated_calls']}/{plan['linked_calls']}", plan['known_serial_cycles_sum'], plan['discovery_issues']]))+' |')
    lines += ['', '이 합에는 전송·호스트 디스패치·동시 실행 효과가 포함되지 않습니다.', '']
    lines += ['## 연산군별 평가 범위', '', '| 연산군 | 고유 TCL | 양수 비용 확보 | 0 응답 | 기타 분석 불가 |', '|---|---:|---:|---:|---:|']
    for family in report['families']:
        lines.append('| '+' | '.join(map(cell, [family['operator'], family['kernels'], family['estimated'], family['zero_cycle_unmodeled'], family['unavailable']]))+' |')
    lines += ['', '한 TCL을 여러 연산군이 공유하면 각 연산군에 표시합니다. 단순 합계는 중복될 수 있습니다.', '']
    return '\n'.join(lines)


def audit(*, sources=(), plans=(), output, data_root=None, workers=2, total_threads=16,
          timeout=120, target='renegade-8pe', baseline=None, slowdown_ratio=1.5, tool=None, evaluator=None):
    if (type(workers) is not int or type(total_threads) is not int or not 1 <= workers <= min(8, total_threads)
            or not 1 <= total_threads <= 16 or not math.isfinite(timeout) or not 0 < timeout <= 86400
            or not math.isfinite(slowdown_ratio) or slowdown_ratio <= 1):
        raise InputError('Bounded workers/total_threads1..16, positive timeout<=86400 and slowdown_ratio>1 required')
    output = Path(output).absolute()
    if output.exists():
        raise FileExistsError(output)
    baseline_data = read_json(baseline) if baseline else None
    if baseline_data and baseline_data.get('rows') is None and baseline_data.get('rows_index'):
        name = baseline_data['rows_index']
        if Path(name).name != name:
            raise InputError('Baseline row index must be a sibling filename')
        baseline_data['rows'] = list(iter_sample_index(Path(baseline).parent/name))
    rank([], {}, target=target, baseline=baseline_data, slowdown_ratio=slowdown_ratio)
    if not sources and not plans:
        raise InputError('At least one TCL source or plan path is required')
    rows, issues = inventory(sources, plans)
    output.mkdir(parents=True)
    root = Path(data_root or Path.home()/'.cache/furyno5/tcl-audit').expanduser().absolute()
    root.mkdir(parents=True, exist_ok=True)
    source_root = root/'sources'
    source_root.mkdir(exist_ok=True)
    for row in rows:
        path = source_root/(row['tcl_sha256']+'.tc')
        if not path.exists():
            with tempfile.NamedTemporaryFile(dir=source_root) as staged:
                staged.write(row['text'].encode());staged.flush()
                try:
                    os.link(staged.name, path)
                except FileExistsError:
                    pass
        if path.is_symlink() or _source(path.read_bytes().decode('utf-8')) != row['tcl_sha256']:
            raise InputError('Retained audit source integrity conflict')
        row['source'] = str(path)
    tool = dict(capabilities() if tool is None else tool)
    threads = total_threads//workers
    tool['audit_evaluation_policy'] = dict(compile_threads=threads, timeout_seconds=timeout)
    write_sample_index(output/'source-index.json', [{k: v for k, v in row.items() if k != 'text'} for row in rows])
    write_json(output/'discovery-issues.json', issues)
    costs, summaries = {}, []
    if tool.get('available') and tool.get('evaluate_tcl'):
        for index in range(0, len(rows), 4096):
            group = rows[index:index+4096]
            destination = output/'batches'/str(index//4096)
            tasks = [dict(source=r['source'], tcl_sha256=r['tcl_sha256'], operator='written_tcl') for r in group]
            summary = collect(tasks, root, destination, workers=workers, target=target, tool=tool,
                              evaluator=evaluator or partial(evaluate, timeout=timeout, compile_threads=threads))
            summaries.append(summary)
            from .improvement import Workspace
            work = Workspace(root)
            try:
                for row in group:
                    key = digest(dict(tcl_sha256=row['tcl_sha256'], tool=tool, target=target))
                    costs[row['tcl_sha256']] = work.store.get(key) or {}
            finally:
                work.close()
    ranked = rank(rows, costs, target=target, baseline=baseline_data, slowdown_ratio=slowdown_ratio)
    plan_totals = {}
    for source in plans:
        path = Path(source).expanduser().resolve()
        if path.is_dir():
            path = path/'execution-plan.json'
        plan_totals[str(path)] = dict(path=str(path), linked_calls=0, estimated_calls=0,
                                     known_serial_cycles_sum=None, discovery_issues=0)
    for row in ranked:
        for context in row['contexts']:
            if context['plan'] is None:
                continue
            total = plan_totals.setdefault(context['plan'], dict(path=context['plan'], linked_calls=0,
                         estimated_calls=0, known_serial_cycles_sum=None, discovery_issues=0))
            total['linked_calls'] += context['calls']
            if row['status'] == 'estimated':
                total['estimated_calls'] += context['calls']
                total['known_serial_cycles_sum'] = (total['known_serial_cycles_sum'] or 0)+context['calls']*row['estimated_cycles']
    for issue in issues:
        if issue['input'] in plan_totals:
            plan_totals[issue['input']]['discovery_issues'] += 1
    families = {}
    for row in ranked:
        for operator in {c['operator'] for c in row['contexts']}:
            group = families.setdefault(operator, dict(operator=operator, kernels=0, estimated=0,
                                                       zero_cycle_unmodeled=0, unavailable=0))
            group['kernels'] += 1
            field = ('estimated' if row['status'] == 'estimated' else
                     'zero_cycle_unmodeled' if row['evaluation_status'] == 'unmodeled' else 'unavailable')
            group[field] += 1
    report = dict(schema='furyno5.tcl-audit.v1', target=target, tool=tool,
                  baseline=str(baseline) if baseline else None,
                  baseline_tool_differs=bool(baseline_data and baseline_data.get('tool') != tool),
                  status=('no_valid_sources' if not rows else 'completed') if tool.get('available') and tool.get('evaluate_tcl') else 'tool_unavailable',
                  estimated=sum(r['status'] == 'estimated' for r in ranked), rows=ranked,
                  zero_cycle_unmodeled=sum(r['evaluation_status'] == 'unmodeled' for r in ranked),
                  plans=list(plan_totals.values()),
                  families=sorted(families.values(), key=lambda row: (-row['kernels'], row['operator'])),
                  discovery_issues=issues, worker_budget=dict(workers=workers, threads_each=threads, total=workers*threads),
                  new_tool_calls=sum(s['new_tool_calls'] for s in summaries),
                  reused_evaluations=sum(s['reused_evaluations'] for s in summaries),
                  npu_calls=0, edf_generation=False, automatic_repair=False,
                  primary_runtime_bottleneck_detector=False,
                  runtime_acceptance=False, unit='compiler_estimated_cycles')
    disk_report = report
    if len(canonical(report).encode()) > 8*1024**2:
        write_sample_index(output/'rows.json', ranked)
        disk_report = {**report, 'rows': None, 'rows_index': 'rows.json'}
    write_json(output/'report.json', disk_report)
    for row in ranked[:30]:
        write_json(output/'parts'/(row['tcl_sha256']+'.json'), row)
    (output/'REPORT.md').write_text(markdown(report))
    return report

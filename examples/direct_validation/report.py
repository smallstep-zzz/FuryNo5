"""Render retained measurements; never substitute zero latency for a failed run."""
import argparse,json,statistics
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/root/TCLMachine_test'));a=p.parse_args()
rows=[]
paths=list((a.root/'runs').rglob('result.json'))
paths+= [p for p in (a.root/'runs').rglob('progress.json') if not (p.parent/'result.json').exists()]
for path in sorted(paths):
 r=json.loads(path.read_text())
 if not isinstance(r,dict) or 'model' not in r:continue
 if path.name=='progress.json':r['status']='pending'
 t=r.get('timings',{});prep=r.get('preparation',{});e=r.get('error','')
 if 'compile error:' in e:e=e.split('compile error:')[-1]
 e=' '.join(e.split())[-350:]
 if r.get('status')=='failed' and not e:e=r.get('phase','unknown')
 vals=t.get('warm_samples_s',[])
 rows.append({'run':str(path.parent.relative_to(a.root/'runs')),'model':r.get('source_model',r['model']),'dtype':r.get('compute_dtype','bfloat16'),'status':r['status'],'phase':r.get('phase'),'attempt_total_s':r.get('total_s'),'parameters':r.get('parameters'),'load_s':t.get('model_load_s'),'export_s':prep.get('export_s'),'compile_s':prep.get('compile_s'),'device_load_s':prep.get('device_load_s'),'warm_median_ms':t.get('warm_median_s',0)*1000 if vals else None,'warm_max_ms':max(vals)*1000 if vals else None,'sample_cv_percent':statistics.stdev(vals)/statistics.mean(vals)*100 if len(vals)>1 else None,'repeats':str(r.get('repeat_success',0))+'/'+str(r.get('repeat_requested',10)),'trace_tasks':r.get('trace',{}).get('tasks'),'cpu_routes':r.get('trace',{}).get('cpu_routes'),'max_abs':r.get('numerical_compute',r.get('numerical_bf16',{})).get('max_abs'),'peak_rss_mib':r.get('peak_rss_kib',0)/1024,'error':e,'result_path':str(path)})
(a.root/'summary.json').write_text(json.dumps(rows,indent=2))
def f(x):return '—' if x is None else f'{x:.3f}'
lines=['# TCLMachine direct model measurements','','All model calls use TCLMachine and the official SDK directly, without FXB conversion.','Host tokenization, CPU reference and output collection are outside NPU model computation.','Warm latency includes input H2D and completed output D2H; tokenization is excluded.','Numerical tolerance was fixed at atol=rtol=0.02. Failed tests have no inference timing.','','| Run | Model | Dtype | Status | Load s | Export s | Compile s | Device load s | Warm median ms | Warm max ms | Repeats | NPU Tasks | CPU routes | Max abs |','|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|']
for r in rows:
 lines.append('| '+' | '.join([r['run'],r['model'],r['dtype'],r['status'],f(r['load_s']),f(r['export_s']),f(r['compile_s']),f(r['device_load_s']),f(r['warm_median_ms']),f(r['warm_max_ms']),r['repeats'],str(r['trace_tasks']),str(r['cpu_routes']),f(r['max_abs'])])+' |')
lines+=['','## Failure details','']
for r in rows:
 if r['error']:lines.append(f"- {r['run']}: {r['error']}")
lines+=['','## Scope','', 'MiniLM: batch 1, sequence 16, complete embedding + mean pooling + normalization; alternate input checked.','Vision models: synthetic pixels, numerical output check only; recognition quality not scored.','Text generation models: success additionally requires decode; failed preparation has no supported-generation claim.','10 repeated calls are a short stability smoke, not a long-running reliability test.','SDK serialization is saved as .runnable in TCLMachine-owned artifacts; no .edf/.fxb relabeling.','SDK may keep internal compiler cache separately; it is not the retained artifact repository.','Raw traces and per-run JSON remain alongside the tests.']
(a.root/'REPORT.md').write_text('\n'.join(lines)+'\n')
print(a.root/'REPORT.md')

latest={}
for row in sorted(rows,key=lambda r:Path(r['result_path']).stat().st_mtime):
 key=(row['model'],row['dtype'])
 latest[key]=row
(a.root/'latest-summary.json').write_text(json.dumps(list(latest.values()),indent=2))
lines=['# TCLMachine 직접 실행 최신 결과','','FXB 변환 없이 정적 그래프를 직접 컴파일·실행한다. 정밀도별 가장 최근 시도이며, 이전 성공으로 새 실패를 덮지 않는다.','','| 모델 | 정밀도 | 상태 | 단계 | 반복 중앙값(ms) | 안정성 | NPU Tasks | CPU 경로 | 최대 절대 오차 |','|---|---|---|---|---:|---|---:|---:|---:|']
for r in sorted(latest.values(),key=lambda r:(r['model'],r['dtype'])):
 lines.append('| '+' | '.join([r['model'],r['dtype'],r['status'],str(r['phase']),f(r['warm_median_ms']),r['repeats'],str(r['trace_tasks']),str(r['cpu_routes']),f(r['max_abs'])])+' |')
lines+=['','호출 시간은 H2D/D2H 완료를 포함하며 모델 로드·export·컴파일·대기·profiler를 제외한다. 원시 기록은 REPORT.md와 runs/에 보존한다.','생성 모델은 sequence16 전체 재계산 방식의 짧은 기능 검사다. KV 캐시·긴 문맥·장시간 안정성은 별도 검증 대상이다.','비전 입력은 합성 이미지이며 인식 정확도 데이터셋 평가가 아니다. BF16 결과를 FP32 지원으로 해석하지 않는다.','','## 최신 실패','']
for r in latest.values():
 if r['status']!='passed':lines.append(f"- {r['model']} ({r['dtype']}): {r['error']}")
(a.root/'SUMMARY.md').write_text('\n'.join(lines)+'\n')

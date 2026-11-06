# TPLMachine의 목표와 검증 경계

모델 이식의 반복 작업을 오프라인 기계적 탐색으로 줄인다. 명시적인 DAG,
지역 메모리 배치, 자원 비용을 검증하고 유한한 후보를 탐색한다. 후보를 실제
컴파일러 입력으로 옮기고 NPU에서 검증하는 책임은 FHA에 둔다.

현재 TCL/vISA를 실행하거나 자동으로 의미를 추출하는 에뮬레이터는 아니다.
공개 compiler schedule의 실제 fixture가 없는 부분은 미지원으로 남긴다.
합성 profile로 만든 순위를 실제 RNGD 성능으로 표현하지 않는다.

FHA는 최대 예산 안에서 탐색하고 소수 후보만 실제 컴파일·실행한다. 수치,
실행 trace, 환경·아티팩트 지문이 일치한 실측만 보정 자료로 사용한다. 단일
Qwen 사례나 profiler가 켜진 시간을 전체 칩의 처리량 상수로 사용하지 않는다.
profile/environment와 family를 분리한 holdout에서 순위가 개선되는지 평가한다.

목표 지표는 동일 실측 예산에서의 최종 품질·지연, NPU 호출 수, 컴파일 시간,
LLM 호출/토큰 수와 총 소요 시간이다. 현재 절감률은 검증하지 않았다.
# Measured feedback (0.2.1)

`tplmachine.feedback.select_measured(trials, observations, scope)` ranks completed
feature experiments. Exact scope fingerprints, independent CPU comparison,
official NPU trace, zero CPU/unknown routes, zero warm compilation and at least
five finite positive timings are required. Duplicate candidate observations fail
rather than accidentally counting repeated work twice. The baseline is retained
unless median latency improves at least 5%; this is a noise guard, not a statistical
confidence bound. FHA's `tools.tune_padded_linear` owns actual compiler/device
execution and exact-scope job/result reuse. This API invokes neither LLM nor SDK.
Results remain nondeployable until independent full-model acceptance. It does not
fit global chip parameters from two trials or claim to emulate TCL/vISA.

## Durable producer/consumer integration

ExperimentStore atomically claims scope/candidate identities and caches measured
or failed outcomes. A live owner is never displaced by a short lease; a dead local
owner can resume its checkpointed queue plan. Evidence hashes are rechecked before
reuse. FHA's process scheduler prepares bounded CPU fixtures, immediately queues
ready NPU work and returns completed measurements to CPU feedback through blocking
callbacks. The search/selection loop uses zero LLM calls. Performance trials are
isolated from CPU compilation; concurrent correctness tests are not speed labels.

Optional calibration requires explicit analytical predictions and at least 30
independent groups with disjoint holdouts. Repeated timings and layout variants
are not new groups. Backend, compiler, unit, clock domain, cluster, completion,
phase, context, cache and profiling semantics partition labels. Upper bounds and
incomplete traces cannot become exact training targets. Six current measured
shapes support lookup only; no trained global cost model is claimed. Fitted
profiles are saved for review, never activated or deployed automatically.

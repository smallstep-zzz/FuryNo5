# FuryNo5

[FuryFast 웹 최적화 도구](docs/FXBX_INSPECTOR.md): `FuryNo5 inspect-web --root /path/models --tcl-root /path/artifacts`. EDF 원본 구간·실행 그래프·TCL·실제 NPU 성능과 FHA/Claude/Codex용 현재 선택 문맥을 함께 제공합니다.

**0.5.1 소스:** [공통 native FXB 실행 계약](docs/NATIVE_EXECUTION_PLAN.md)과 [자동 영역 융합·layout 검증](docs/NATIVE_REGION_VALIDATION.md)을 제공합니다. 모델 이름별 예외 없이 FuryNo5이 그래프·EDF·상태 연결을 소유하고, fxbX가 검증·적재합니다. 전체 모델 지원 범위는 실제 NPU 증거와 구분합니다.

[최신 공통 처리군·실제 FXB 재적재 결과](docs/COMMON_MECHANISM_REPAIR_20261110.md):
의존성 기반 실패 분류, layout·FP32 contraction·정적 수열·stepped read/update를
공통 규칙으로 처리합니다. 작은 실제 FXB3건의 NPU 실행과 CPU 폴백0을 확인했으며,
전체 모델 승인과 수치 미통과 후보는 구분해 기록했습니다.

[Core ATen 추론 지원표와 빈도 기반 구현 순서](docs/CORE_ATEN_WORKFLOW.md): 설치된 Torch의 Core 집합을 고정하고, 실제 모델의 직접 차단 빈도로 기존 수리 큐를 정렬합니다. 역전파는 제외하며 미검증·메타데이터 승인·NPU 증거를 구분합니다.

[공통 규칙 검증·Whisper 진단](docs/SHARED_FAMILY_PROGRESS_20261110.md): 작은 NPU 계약22개 통과, Qwen0.8B 사전검사 차단7888→909. Whisper 전체 계산은 NPU에서 확인했지만 LayerNorm 정규화 수치 기준은 미통과입니다. 검증 빌드는 이제 원본/정규화 CPU 비교를 컴파일 전에 수행합니다.

**배치 인식 개념가상머신 + 독립 정확성 검사 + 실측 보정용 머신러닝.**

NPU 명령을 실제로 실행하는 가상머신이 아닙니다. 명시적인 연산 DAG·메모리 배치·자원 모델을 받아 성능 가설을 평가하고, 합법적인 배치 후보를 탐색하며, 실측과 예측의 차이를 학습하는 분석 코어와 명시적으로 선택하는 하드웨어 실행 백엔드입니다.

> **v0.4.0:** 의미 기반 GEMM/reduction 비용 분석, 단계별 자원 시뮬레이션, 실측으로 갱신하는 비용 프로파일·적응형 선택, 지원 계약/재개, 선택적 RNGD→FXBEX 경로를 제공합니다. 작은 실제 NPU 그래프와 독립 패키지 재적재를 검증했습니다. 범용 TCL/vISA 에뮬레이터나 모든 모델의 자동 이식기는 아닙니다. [구현·검증·한계](docs/RESEARCH_IMPLEMENTATION.md)를 먼저 확인하세요.

실측 효과가 확인된 선택적 구간 결합은 [0.4 통합 보고서](docs/BOUNDARY_FUSION_INTEGRATION.md)를 참고하세요.

기존 설치와 자동화를 위해 Python 배포 패키지명 `tplmachine`, import 경로 `tplmachine`·`tclmachine`, 기존 CLI 두 개를 함께 제공합니다. FXB 실행 계획의 스키마와 캐시 경로도 호환됩니다.

수정 작업은 [실패 단계별 가이드](docs/REPAIR_GUIDE.md)와
`python -m tplmachine.repair route compile --kind fp32_contraction`에서 시작합니다.
작은 수정·필수 검증·3회 제한·상위 모델 요청을 같은 계약으로 기록합니다.

## 핵심 원칙

개선용 데이터 수집·보조 학습은 명시적인 `python -m tclmachine improve`로,
사용자 실행은 확정된 계획을 읽는 `tclmachine.load_plan(...)`으로 구분합니다.
중복 문제 보고와 FHA 역할 분리는 [개선/실행 모드](docs/IMPROVEMENT_MODES.md)를 참고하세요.

실측 선택→정확한 프로그램 로드→전체 소형 모델 실행까지의 자동 검증과
Furiosa-LLM 버킷 대조 실험은 [실행 선택 보고서](docs/RUNTIME_SELECTION.md#hardware-batch-validation-2026-11-08)에 있습니다.
NPU 실행 성공과 전체 모델 성능 승격을 구분하며, 기준 미달이면 기존 경로를 유지합니다.

- **정확성/안전 검사와 성능 예측을 분리합니다.** 학습기는 오류 판정을 통과시키거나 tolerance를 변경하지 못합니다.
- **총메모리보다 배치가 중요합니다.** `spm.pe0`와 `spm.pe1` 같은 지역별 용량, 정렬, 접근 가능 영역, 주소 중복과 DAG상의 버퍼 수명을 검사합니다.
- **모르는 비용은 0이 아닙니다.** 비용·연산·입력 형식이 미지원이면 명시적으로 거부합니다.
- **예측과 실측을 섞지 않습니다.** `hardware_measured=false`, 근거 종류, profile hash와 환경 지문이 보고서에 포함됩니다.
- **수정된 배치는 재컴파일과 실측이 필요합니다.** 시뮬레이션 순위가 배포 승인이 되지 않습니다.

## 바로 실행 (NPU·SDK·외부 Python 의존성 불필요)

소스 디렉터리에서:

```bash
python -m tplmachine validate examples/placement.json \
  --profile examples/synthetic_profile.json

python -m tplmachine simulate examples/placement.json \
  --profile examples/synthetic_profile.json -o prediction.json

python -m tplmachine tune examples/placement.json \
  --profile examples/synthetic_profile.json \
  --space examples/placement_space.json -o candidates.json

python -m unittest discover -s tests -v
```

설치해서 사용하려면 `python -m pip install -e .` 후 `FuryNo5 --help`를 사용합니다. Python 3.10 이상이며, 실행 코어는 표준 라이브러리만 사용합니다. 설치 빌드에는 setuptools가 필요합니다. SDK·드라이버·PyTorch를 설치하거나 변경하지 않습니다.

합성 예제는 동일한 메모리 영역에서 두 연산이 같은 bank를 쓰면 **40 가상 ns**, 겹치지 않는 bank로 배치하면 **20 가상 ns**가 되는 설정입니다. **RNGD에서 2배 빨라졌다는 뜻이 아닙니다.** 구조 검사는 통과해도 숫자 정확성/하드웨어 안전을 인증하지 않습니다.

## 구현된 기능

| 구성 | 언어/파일 | v0.1 범위 |
|---|---|---|
| 엄격한 IR·profile | Python `ir.py`, `io.py` | 버전·타입·크기 제한, 결정적 지문, 중복 JSON 키/NaN 거부 |
| 기계적 검사 | Python `validate.py` | DAG/context 순서, 초기화, RAW/WAR/WAW, 지역 용량·정렬·주소 alias·수명, 일부 연산 shape 규칙 |
| 성능 예측 | Python `simulate.py` | 결정적 이벤트 스케줄러, 자원 용량, context, 선택적 bank 점유, 독립 스케줄 검증 |
| 네이티브 경로 | Rust `native/` | 동일 자원 스케줄러를 별도 실행 파일로 구현. Python 결과와 차등 테스트 제공 |
| 배치 탐색 | Python `search.py` | 동일 영역 내 offset 후보와 source/critical 스케줄 전략, 예산·중복·합법성 검사 |
| 머신러닝 | Python `calibration.py` | 로그 잔차 Ridge 회귀, 그룹 분리 train/cal/test, 구간 추정, OOD·환경 변경 거부 |
| 수치 결과 비교 | Python `oracle.py` | caller가 제공한 기준/실제 텐서 비교. 자동 threshold 변경·학습기 override 금지 |
| 도구 연결 | Python `adapters.py` | 공식 opt 명령 산출물 수집, 명시적 필드 매핑을 통한 timeline 관찰 |
| FHA 연결 준비 | Python `integrations.py` | ChunkedLinear 후보 설정·연산량·패딩 정보 생성. 외부 모델을 자동 변경하지 않음 |
| FXBEX 연결 준비 | Python `integrations.py` | 아티팩트 해시와 예측 보고서의 advisory sidecar. 패키지/실행 계획을 수정하지 않음 |
| 기록 | Python `store.py` | 환경/profile/version별 immutable SQLite 결과 저장 |

## 머신러닝 사용

```bash
# 합성 자료를 하드웨어 측정으로 오인하지 않도록 명시적으로 허용해야 합니다.
python -m tplmachine fit examples/synthetic_measurements.json \
  --allow-synthetic -o calibration.json

python -m tplmachine simulate examples/placement.json \
  --profile examples/synthetic_profile.json \
  --calibration calibration.json -o calibrated-prediction.json
```

예제와 학습 범위가 다르면 `usable_for_ranking=false`가 나올 수 있습니다. 정상 동작입니다. 다른 SDK/profile/unit의 모델은 거부합니다. 실측 데이터 형식과 통계적 한계는 [ML 문서](docs/ML.md)에 있습니다. 딥러닝은 의존성이 아니며, 충분한 독립 실측 데이터가 쌓인 뒤 같은 예측 인터페이스로 비교할 후속 단계입니다.

## Rust 경로 (선택)

```bash
cargo test --manifest-path native/Cargo.toml
cargo build --release --manifest-path native/Cargo.toml

python -m tplmachine simulate examples/placement.json \
  --profile examples/synthetic_profile.json \
  --native native/target/release/tplmachine-scheduler

TPLMACHINE_NATIVE="$PWD/native/target/release/tplmachine-scheduler" \
  python -m unittest discover -s tests -v
```

Rust 부분에는 외부 crate 의존성이 없습니다. 설치되지 않았다면 자동 다운로드하지 않으며 Python 경로를 사용합니다. 이 최초 작성 환경에는 Rust 도구가 없어 네이티브 컴파일/실행은 **미검증**입니다. CI에는 Rust 단위 검사와 Python/Rust 차등 검사를 추가했습니다. CI 설정 파일이 있다는 것과 CI가 실제 통과했다는 것은 다릅니다.

## furiosa-opt 연결

공식 문서의 `--dump-schedule` 및 `--dump-visa`를 사용합니다. 사용자가 이미 준비한 호환 Linux x86-64 toolchain에서만 실행하세요.

```bash
python -m tplmachine capture \
  --project /path/to/trusted-kernel-project \
  --kernel module::kernel --out-dir captures/kernel-001 \
  --allow-build-scripts
```

이 명령은 `cargo furiosa-opt compile`을 호출하고 원본 산출물/해시/로그를 보존합니다. 직접 NPU run을 요청하지 않습니다. Cargo의 build.rs 및 proc macro는 호스트 코드를 실행할 수 있으므로 신뢰한 프로젝트만 허용하세요.

**원본 vendor JSON/vISA 문법을 추측해서 파싱하지 않습니다.** v0.1은 완전한 실제 schedule fixture를 확보하지 못했습니다. `inspect-schedule --mapping ...`은 사용자가 지정한 필드의 시간 구간만 관찰하며, 의존성·메모리 의미를 복원하거나 재스케줄하지 않습니다. 합성 예제를 실제 Furiosa fixture라고 표시하지 않습니다.

## 모델 패키지 생성

컴파일 실패 자료 보존, 작업별 제한시간, 독립 recipe 재현과 최종 그래프 수치 검증은 [컴파일 품질 관리](docs/COMPILE_QUALITY.md)를 참고하세요.

FuryNo5의 생산 기능을 사용할 때는 호환 Furiosa SDK 환경에서 `python -m pip install -e '.[fxb]'`를 실행합니다. 컴파일된 파일과 실행 계획, 매니페스트가 준비된 폴더를 다음과 같이 묶습니다.

```bash
python -m tplmachine.fxb_export ./compiled_model -o model.fxbx --standalone
fxbx run model.fxbx --input inputs.json
```

SDK에서 직접 확인할 작은 예제는 `python examples/portable_runnable.py ./demo`입니다. BF16 텐서를 두 배로 만드는 커널, `demo/double.fxbx`, 예제 입력과 CPU 기준값을 생성합니다. `fxbx run demo/double.fxbx --input demo/input.json`으로 실행합니다. 공식 FXB와 다중 EDF의 실행계약 생성은 [FXB 생산 경로](docs/fxbx-producer/MODEL_EXPORT.md)를 참고하세요. 생산 기능은 [별도 회귀 테스트](docs/fxbx-producer/README.md)에서 확인합니다.

## FHA / FXBEX 연결 예

```bash
python -m tplmachine fha-trials --in-features 4096 --out-features 12288 \
  --tokens 1 --chunks 256 512 1024 -o fha-trials.json

python -m tplmachine fxbex-sidecar prediction.json \
  --artifact /path/to/model.fxbex -o model.tplmachine.json
```

0.3에서는 FuryNo5이 실험 선택·결과 소비를 소유하고 공식 SDK 실행 backend에 컴파일·NPU 측정을 위임합니다. FHA는 미지원 구현 보완에 사용하며, FXBEX 코어를 컴파일러나 튜너로 바꾸지 않습니다. [구체적인 통합 계약](docs/INTEGRATION.md)을 참고하세요.

## 의미 기반 후보 탐색과 서빙

의미 기반 후보 비교·개선 모드와 고정된 서빙 경로는
[Semantic tuning](docs/SEMANTIC_TUNING.md)을 참고하세요. 기존 실측 선택기와
레지스트리를 재사용하며, Furiosa의 타일링·스케줄링을 다시 구현하지 않습니다.
비용은 후보를 줄이는 데만 쓰고, 원본 후보·수치 검증·NPU trace를 유지합니다.

## 아직 구현하지 않은 것

실제 TPL/TCL/vISA 파서·범용 코드 생성, 물리적 RNGD instruction cost profile, 정밀 strided alias 분석, bank arbitration·공유 대역폭 유체 모델, 검증된 PE 재배치·전송 삽입, FP8/BF16 기능 에뮬레이션, 다중 NPU/서빙 모델, GNN/신경망 비용 모델과 자동 배포 승인은 아직 없습니다. 합성 단계 모델에서 latency/II를 구분하고 작은 실제 그래프의 유효 비용을 학습하지만, 이것을 물리 ISA 모델이라고 부르지 않습니다.

[설계](docs/ARCHITECTURE.md) · [검증 결과](docs/VALIDATION.md) · [개발 순서](docs/ROADMAP.md) · [보안](SECURITY.md) · [근거](docs/SOURCES.md)

Apache-2.0. Furiosa 공식 제품이 아니며 SDK·펌웨어·모델 가중치·사유 소스를 재배포하지 않습니다.

### Bounded diverse data collection (no training)

The Nov 6/7 collection-only workflow and remote stop/status commands are documented
in [Diverse collection runbook](docs/DIVERSE_COLLECTION_RUNBOOK.md). It preserves
prior checkpoints, uses a shared 100 GB admission budget, validates the 30-block
resident-output protocol on real RNGD, and does not fit/promote predictors or
publish models. Runtime traces, exact tensor bindings and source graphs are retained
for later feature/model research; coverage targets are not success claims.

### Catalog-driven whole-layer experiments

[Catalog L2 runbook](docs/CATALOG_L2_RUNBOOK.md) describes the supplied read-only
catalog integration, typed gated-MLP and eval Conv/BN/ReLU generators, independent
numerical oracles, per-program RNGD trace evidence and event-gated detached
collection. Research/native seed proposals remain separate from measured labels.

Latest [catalog L2 collection results](docs/CATALOG_L2_RESULT_2026_11_07.md):
144 plans processed, 56 approved RNGD observations, 88 rejected attempts;
configuration-derived component tests, not pretrained full-model validation.
[Failure repair evidence and procedure](docs/CATALOG_L2_FAILURE_REPAIR.md) records
the compiler precision/hint, tensor-store race and folding fixes, with bounded
representative replays before the original rejected cohort is retried.

[Expanded HF collection](docs/EXPANDED_COLLECTION_RUNBOOK.md): 65 new metadata-
admitted repositories queued after the repaired-layer regression, with real
checkpoint extraction, autonomous completion-event handoff and physical disk
reserve/100 GB protection. Model count is a target, not a support claim.

[Storage and regeneration policy](docs/STORAGE_LAYOUT.md): only reproducible bulk
training tensors and temporary compiler/replay/HF caches use
`/root/.cache/TCLMachine`. Reports, source snapshots and trained models remain
retained; pinned recipes support rebuilding data into a fresh campaign.

Multi-model scheduling and cache policy: [shared queue](docs/SHARED_MODEL_QUEUE.md).

[Fusion/partition selection and exact runtime binding](docs/RUNTIME_SELECTION.md):
whole-region measurements now produce a sealed winner consumed by an explicit
prepared-runtime entrypoint, with invoked-artifact and per-stage trace auditing.
Retained data includes a four-program variant faster than its one-program baseline;
no new NPU experiments were resumed for this change.

New [ATen→TCL planning and opt-in PyTorch dispatch](docs/ATEN_RULES.md):
`import tclmachine` exposes explicit `optimize(model, example_inputs=..., target='furiosa:0')`.
The legacy `tplmachine` API remains available. Static BF16 mm is validated on RNGD;
other generated candidates are not automatically executable or accepted as training labels.

[2026-11-07 checkpoint and predictor comparison](docs/CHECKPOINT_RESULT_2026_11_07.md):
collection paused at 38 complete and 4 partial models; 1,804 unique verified
observations retained. Held-out selection regret decreased from 12.28% to 5.24%.
This is predictor quality, not a whole-model throughput claim.
[Checkpoint/repair/training runbook](docs/CHECKPOINT_TRAINING_RUNBOOK.md) explains
root-cause deduplication, exact resumption and separate source/evidence scopes.

Optimizer experiments are isolated in [Optimization Playground](optimization_playground/README.md),
outside the installed FuryNo5 package. Convert verified observations, train
rankers and compare strategies there; results never auto-update serving.

### TCL 정적 비용 점검

`furyNo5 audit-tcl --sources ./tcl -o ./audit`로 모든 TCL의 공식 예상 사이클을 한 번에 평가하고
한국어 `REPORT.md`·전체 JSON을 생성합니다. EDF·NPU 없이 실행하며, 여러 모델의 중복 TCL은 재사용합니다.
컴파일 전 후보 선별의 보조 수단입니다. 실제 병목은 실행 추적·반복 실측으로 판단합니다.
`--plan`으로 호출 횟수·사용 위치, `--baseline`으로 이전 대비 증가 후보를 확인합니다.
[사용법과 예상 비용의 한계](docs/TCL_PERFORMANCE_AUDIT.md)를 참고하세요.

### Opt-in adaptive candidate optimization

`tplmachine adaptive-optimize --spec spec.json --output new-report [--cache previous/compile-cache.json]`
uses budget-aware paired racing and isolated reusable workers. It proposes a
verified candidate without changing serving selection. See
[requirements, evidence and limits](docs/ADAPTIVE_OPTIMIZATION.md).

### Shared weights and request state

`build_program` / `tclmachine.export_program` compose named functional calls into
one native FXB. `GraphFXB.new_state()` isolates request state while retaining
shared weights. See [official reuse, NPU evidence and limits](docs/OFFICIAL_STATE_REUSE.md).
Native FXB weights remain separate; functional state is not paged KV support.


### 생성부터 독립 실행 검증까지

FuryNo5이 생성과 검증 완료를 책임지고 fxbX의 기존 런타임으로 새 프로세스에서 재적재·실행합니다. [단일 호출 사용법과 검증 범위](docs/VERIFIED_BUILD.md)를 참고하세요.

### 반복 ATen 부분 그래프 융합

`region_fusion='pointwise'` 또는 `'partial'`을 지정하면 지원하는 ATen 연산의 연결을 분석해, 검사에 통과한 묶음을 하나의 TCL로 컴파일합니다. [사용법과 NPU 비교 결과](docs/ATEN_REGION_FUSION.md)를 참고하세요.

YOLO·SAM 3.1·FLUX.2에서 선택한 병목 구간의 변경과 실제 NPU 결과는 [모델별 최적화 비교](docs/REPRESENTATIVE_MODEL_OPTIMIZATIONS.md)에 기록했습니다.

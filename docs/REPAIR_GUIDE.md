# FuryNo5 수정 가이드

작은 모델(Sol 6.1 medium 등)이 **하나의 실패 계약**을 수정할 때의 진입점입니다.
특정 LLM이 모든 문제를 해결한다는 보장은 아닙니다. 모르는 의미·ABI·수명 문제는
숨기지 말고 아래 점검서에 표시합니다. 이 도구는 유료 LLM을 호출하지 않습니다.

실제 순서: **ATen 캡처 → 의미/경계 정규화 → 규칙 선택 → TCL → 공식 컴파일러 →
EDF·ABI 확인 → 실행 계획/패키징 → 독립 소비자 실행**.
컴파일 성공과 수치 정확성, 모델 전체 지원은 서로 다른 판정입니다.

## 시작: 한 장의 수정 카드

```bash
python -m tplmachine.repair route compile --kind fp32_contraction
```

반환된 파일·함수와 이 문서의 해당 절만 읽습니다. SDK 없이도 조회할 수 있습니다.
전체 코드·로그를 읽지 않습니다. 알려진 실패면 hf-librarian 배치를 새로 시작하지 않습니다.

1. 최초 실패 단계, 에러 코드, 정확한 shape/dtype/stride/offset, 속성, SDK·fusion·mesh,
   원본 커밋과 재현 파일 경로를 기록합니다. 값 범위 증명이 필요하면 그 근거도 보존합니다.
2. 같은 원인끼리 묶되, 다른 dtype/stride/ABI 계약은 별도 대표 사례로 남깁니다.
   막힌 선행 노드와 그 결과를 못 받아 실패한 후행 노드를 구분합니다.
3. 수정 가설을 한 문장으로 작성하고 해당 가족의 기존 helper를 고칩니다.
4. 재현 사례 → 이웃 계약/거부 사례 → 필요한 CPU/컴파일/NPU 검증 순으로 실행합니다.
   전체 모델은 작은 계약이 통과한 뒤, 별도 요청·범위에서만 검증합니다.

## 의존성을 늘리지 않는 수정 경계

| 책임 | 수정 위치/계약 | 추가하면 안 되는 의존성 |
|---|---|---|
| 캡처·정규화 | `graph_capture.py`, `vision_normalization.py` | 다운로드, 모델 ID, 컴파일 subprocess |
| 의미·기하/레이아웃 | 가족별 `*_rules.py`, `static_slices.py`, `tcl_layout.py` 등의 순수 `build_*` | FHA, fxbX 실행기, 환경 설치 |
| 컴파일 가족 등록 | `compiler_registry.py:SEMANTIC_COMPILERS`, `compiler_sources` | 모델명, NPU 실행, import 시 SDK 로딩 |
| 계획 조립 | `execution_plan.py:export_model` | 규칙 내부 수식을 또 복제하기 |
| TCL 컴파일·캐시 | `tcl_compiler.py`, `compile_job.py` | 모델별 예외, 수치 허용오차 결정 |
| EDF·패키지 계약 | `edf_export.py`, `fxb_export/execution_fxb.py` | 실패한 컴파일을 성공으로 표시 |
| 실행 검증 | `verified_build.py`, `verified_worker.py` | producer가 있다는 이유로 consumer 재컴파일 허용 |

새 가족은 `compile_*(specs, attrs, *, artifact_root) → EDF contract`를 지킵니다.
기존 가족의 연산·shape·dtype 범위 확장이면 새 가족을 만들지 않습니다. 순수 기하 검사와
TCL 생성, 컴파일 호출을 분리합니다. 입출력 메타데이터와 오류를 명시적으로 반환합니다.
새 공통 helper가 코드 생성에 영향을 주면 `compiler_sources(kind)`에도 넣습니다.
그 가족의 소스 변경은 캐시를 무효화하고, 무관한 가족 변경은 기존 EDF를 재사용해야 합니다.
예외 처리기는 실패 유형을 분류하고 기존 증거를 남겨야 합니다. 오류를 삼켜 성공시키지 않습니다.

## capture

`graph_capture.py:capture_for_export/normalize_exported`부터 봅니다.
원본 CPU → export 직후 → 각 변경 패스 후를 같은 입력으로 비교합니다.
처음 달라진 패스만 수정합니다. decomposition의 반올림·mask·중간 dtype을 보존합니다.
작은 참조: `tests/test_graph_capture.py`, `tests/test_norm_capture.py`.

## binding

`edf_export.py:bind_exported`가 소유합니다. tensor shape만 보지 말고 stride/offset,
alias·상수의 실제 users와 바인딩 순서를 함께 봅니다. 미사용 상수 제거와 사용 상수의
고정값 바인딩을 혼동하지 않습니다. 출력 packing은 `tcl_layout.py`를 재사용합니다.
작은 참조: `tests/test_value_alias_binding.py`, `tests/test_tcl_layout.py`.

## rule

카드의 `family`가 있으면 그 파일의 admission/build/compile 함수를 먼저 봅니다.
`execution_plan.py`에는 호출 연결만 넣고 dtype·broadcast·slice 계산을 중복하지 않습니다.
기하 guard를 넓힐 때 새 허용 사례, 가장 가까운 기존 허용 사례, 여전히 거부해야 하는
사례를 각각 검사합니다. unsupported는 그 계약의 한계이며 칩의 구조적 미지원 판정이 아닙니다.
작은 참조: 해당 `tests/test_<family>.py`, 필요할 때만 `tests/test_execution_plan.py`.

## compile

`.plan/compile-status.json`에서 failed key 하나를 고르고 다음으로 재현합니다.

```bash
python -m tplmachine.compile_recipe model.fxbx.plan/compile-requests.json \
  --key FAILED_KEY --output one-kernel.json
```

가중치 다운로드·전체 그래프 캡처 없이 기존 요청 하나를 재실행합니다. 반복 전에
`compile-attempts/<hash>/attempt-*/result.json`의 exit/timeout과 `compile.log`의 관련 단계만 봅니다.
`compiled_not_numerically_validated`는 수치 검증 전 상태입니다.

- timeout: 실제 진행 단계·메모리·과거 소요시간으로 예산을 결정합니다.
  `FURYNO5_COMPILE_TIMEOUT_S`와 외부 검사기의 `--timeout`을 함께 맞춥니다.
  느리다는 이유만으로 의미/정밀도를 바꾸지 않습니다.
- deterministic compiler rejection: 정확한 계약으로 공통 분할/packing 경계를 검토합니다.
- 환경/신호 종료: 환경·자원 원인부터 구분합니다. 이를 영구 미지원으로 캐시하지 않습니다.
- compiler host RAM 보호 종료/OOM: 실패한 큰 구간을 완전한 의미 경계로 먼저
  재분할합니다. 같은 그래프의 RAM·시간·스레드 조절은 그래프 수정으로 세지 않습니다.
  성공한 구간은 소스·ABI·SDK·정확한 replay key 검증으로 재사용합니다.
  고정된 네 구간 제한이나 1연산별 TCL로 대체하지 않습니다. 자세한 순서는 FHA의
  `optimization-workflow.md#compiler-memory-and-repartitioning`을 따릅니다.
- SDK `UnsupportedOpError` 안의 `memory explosion`은 guard 아래에서도 발생할
  수 있는 compiler planning 거부다. 이를 OOM/수학 연산 미지원으로 바꾸거나
  내부 index label을 실제 모델 차원으로 해석하지 않는다. 같은 수정 예산을 유지한다.
- ABI 불일치: `edf_export.py`의 실제 입출력 ABI와 비교합니다. manifest만 바꾸지 않습니다.

작은 참조: `tests/test_compile_job.py`, `tests/test_compile_dispatch.py`,
`tests/test_compile_source_dependencies.py`, `tests/test_compile_rejection_cache.py`.

## cache

`tcl_compiler.py`와 `execution_plan.py:_compile_kernel`의 기록을 확인합니다.
불완전 인덱스/사라진 파일은 원래 recipe로 복구할 수 있지만, **기존 EDF의 checksum 변경은
무시하지 않습니다**. 전체 캐시 삭제 대신 해당 키의 증거를 보존합니다.
진행 중인 다른 작업의 파일·캐시를 지우지 않습니다.
작은 참조: `tests/test_compile_source_dependencies.py`, `tests/test_compile_rejection_cache.py`.

## numerical

원본 CPU와 최종 준비 CPU를 먼저 비교하고, 이후 EDF NPU를 고정 oracle과 비교합니다.
최대 오차 하나뿐 아니라 허용오차 초과 수, 첫 좌표, reference/actual, 입력 seed/scale을
기록합니다. 정수·bool·인덱스는 정확히 일치해야 합니다. 평균만으로 국소 실패를 숨기지 않습니다.
dtype 변경, reduction 순서, mask, rounding 경계가 불명확하면 즉시 상위 모델에 요청합니다.
허용오차를 조용히 완화하거나 정답을 수정 후 구현으로 다시 생성하지 않습니다.

## runtime

`verified_worker.py:trace_evidence`를 재사용합니다. 임의 `print("NPU")`, 텐서 장치,
컴파일 반환 또는 SMI 수치로 실행을 증명하지 않습니다. 공식 trace의 실행 단계와 Task,
SDK CPU fallback, 누락된 단계를 구분합니다. NPU lease 대기는 커널 시간에서 제외합니다.
상태/KV 수명, alias 소유권, ABI 변경을 설명할 수 없다면 체크를 false로 남기고 넘깁니다.

## package

`fxb_export/execution_fxb.py`의 생산자 계약과 실제 fxbX 소비자 기능을 확인합니다.
패키지 크기/스키마 제한 실패는 먼저 기존 EDF로 재패키징할 수 있는지 봅니다.
이를 TCL 실패로 간주해 전부 재컴파일하지 않습니다. 가중치·계약·entry 연결과
새 프로세스 소비자 reload를 확인합니다. 확장자만 바꾸거나 manifest 값을 꾸미지 않습니다.
작은 참조: `tests/fxb_export/test_execution_fxb.py`, `tests/test_verified_build.py`.

## 기계적 점검과 상위 모델 요청

FHA의 기존 3회 journal을 사용합니다. 별도 재시도 엔진을 만들지 않습니다.
`route`의 required_checks마다 **실제 실패 계약을 검증하는 argv**를 배정합니다.
`regression`은 원래 실패 재현, `neighbors`는 이웃 허용·거부 계약,
`cpu_semantics`는 고정 원본 CPU 비교, `compile_abi`는 실제 컴파일/ABI,
`npu`는 실제 수치+공식 trace+fallback 검사, `consumer_reload`는 독립 소비자 재적재입니다.
mock 테스트를 compile_abi/npu로 제출하지 않습니다.

예: 캐시 수정의 `repair-plan.json` (설명·commit·계약은 실제 값으로 교체):

```json
{
  "schema": "furyno5.repair-plan.v1",
  "case_id": "cache-incomplete-index", "phase": "cache", "kind": "pointwise",
  "base_commit": "실제 기준 커밋", "contract": "원래 실패 키·SDK·shape/dtype/stride·고정 판정 기준",
  "hypothesis": "불완전 인덱스를 정상 캐시로 읽는다",
  "action": "불완전 인덱스를 보존하고 source cache로 복구한다",
  "declarations": {
    "cause_understood": null, "shared_rule_only": null, "semantics_preserved": null,
    "acceptance_unchanged": null, "integrity_preserved": null, "scope_bounded": null
  },
  "checks": [
    {"gate": "regression", "argv": ["python", "-m", "unittest", "discover", "-s", "tests", "-p", "test_compile_rejection_cache.py"]},
    {"gate": "neighbors", "argv": ["python", "-m", "unittest", "discover", "-s", "tests", "-p", "test_compile_source_dependencies.py"]}
  ]
}
```

FuryNo5 checkout에서, FuryNo5가 설치된 Python과 FHA 도구로 실행합니다:

```bash
python /path/to/Furiosa-Hug-Anything/tools/tclmachine_improve.py validate repair-plan.json \
  --repair-plan --case-root /path/to/repair-cases/cache-incomplete-index --timeout 900
```

점검표 의미: 원인을 설명할 수 있음 / 모델별 예외 없음 / 의미 보존 / 판정 기준 유지 /
checksum·증거 보존 / 수정 범위를 이해함. 확인한 것은 true, 모르는 것은 null,
위반 또는 스스로 해결하지 못할 것으로 판단한 것은 false로 기록합니다.
false가 있으면 테스트를 자동 실행하지 않고 `escalate`를 반환합니다.
3회 안에 필수 체크·점검표가 완료되지 않으면 상위 모델/사용자 결정이 필요합니다.
같은 case의 계약·검사 명령을 바꾸거나 새 case ID로 예산을 초기화해 통과시키지 않습니다.

성공 상태는 **ready_for_review**이지 자동 배포 승인이 아닙니다. 도구가 기계적으로 확인하는
것은 명령 일치·종료 코드·로그 존재이며, 체크 코드 자체와 점검표의 진실성은 리뷰 대상입니다.
전체 NPU/모델 검증이 없으면 그 범위는 미검증으로 남습니다. NPU가 없다는 이유만으로
CPU 테스트를 NPU 성공으로 기록하지 않습니다.

상위 모델에는 `history.json`, 해당 카드, 원본 계약, 변경 파일 목록, 실패 로그 경로와
가장 최근 오류의 짧은 차이만 넘깁니다. 이전 가설/수정/결과를 보존합니다.
더 강한 모델도 SDK/의미 증거가 없으면 보류할 수 있습니다. 유료 호출·병합·배포는 자동 수행하지 않습니다.

검증 기록(2026-11-15): 등록·캐시·컴파일 작업 관리 19개, 수정 카드/판정 8개,
FHA journal/제한 시간/중단/우회 방지 9개, 총 36개 작은 테스트 통과.
등록표 분리는 기존 `_compile_kernel` 소스와 캐시 의존성 계약을 유지했습니다.
실제 TCL 수식 변경·새 NPU 실행·Sol의 수정 성공률 벤치마크는 이번 검증 범위가 아닙니다.

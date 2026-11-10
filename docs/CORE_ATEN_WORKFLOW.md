# Core ATen 기준 추론 지원 현황과 구현 순서

**Torch 2.10 기준 Core ATen 192개 오버로드 중 추론 대상은 185개다. 실제 모델 빈도 기반 큐를 만들었으며, 이름만 다른 중복 오류를 303개 그룹에서 65개로 줄였다. 전체 모델 지원 완료를 뜻하지 않는다.**

PyTorch의 [Core ATen IR 설명](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_ir.html)은 약 180개 수준의 함수형 연산 집합을 설명하지만 버전별 목록은 달라진다. 설치된 `torch.Tag.core`에서 **163개 연산명 / 192개 오버로드**를 추출하고 schema·Torch/SDK 버전·목록 해시를 저장했다. 숫자를 180으로 맞추려고 연산을 누락시키지 않는다.

- 역전파 전용 7개는 구현 대상에서 제외한다. 이는 제품의 추론 범위 제한이며 하드웨어 불가능 판정이 아니다.
- 나머지 185개 중 BatchNorm·Dropout 계열 4개는 추론 조건을 확인해야 한다. 추론에도 쓰이는 연산 전체를 학습 전용으로 제외하지 않는다.
- 기본 분모는 정확한 Core 오버로드다. 실제 그래프의 `transpose`, `matmul`, `softmax.int`, `linear` 같은 상위 연산도 별도 추적한다. 분모에 없다고 수리 대상에서 버리거나 의미를 잃는 강제 분해를 하지 않는다.

## 현재 기록

2026-11-10 후속 [공통 attention 검증](COMMON_ATTENTION_20261110.md)에서 MiniLM
인코더 BF16 `[1,16]`의 native FXB가 실제 NPU·새 프로세스8회·수치 기준을
통과했다. 아래 Core 오버로드 표는 앞선 signature별 기준선이며, 이 모델
성공을 근거로 모든 shape/dtype 또는 정적 준비 노드를 NPU compute로 승격하지 않는다.
최신 [7모델 CPU 사전검사와 중복 제거 큐](validation/common-attention-20261110/cohort.json)는
105.34초에 완료됐다. MiniLM gap30→0, LFM2267→254, Whisper74→48,
Qwen3.5-0.8B7907→7888이다. 61개 연산/이유 triage 그룹이 남았으며
독립적인 근본 원인61개로 확정한 것은 아니다. LFM2의 causal mask/short-conv,
Whisper의 layout·전처리, Qwen의 recurrent select/scatter 영역은 아직 전체 NPU 검증 전이다.

[전체 192개 상태표](validation/core-aten-20261110/CORE_ATEN_SUPPORT.md), [기계식 결과](validation/core-aten-20261110/coverage.json), [고정 기준 목록](validation/core-aten-20261110/baseline.json).

| Core 상태 | 오버로드 수 | 의미 |
|---|---:|---|
| 작은 그래프 NPU·수치 증거 있음 | 13 | 특정 입력 사례만 검증됨. 이 중 6개는 다른 실제 모델 조건에서 규칙 실패도 존재 |
| 메타데이터 승인만 있음 | 7 | 컴파일·NPU·수치 성공 아님. 이 중 6개는 다른 조건의 규칙 실패도 존재 |
| 직접적인 규칙·계약 차단 관측 | 20 | 하드웨어 불가능이 아니라 현재 producer 규칙/입력 조건의 문제 |
| 미확인 | 145 | 미관측·미검증. 미지원 하드웨어로 분류하지 않음 |
| 학습·역전파 전용 제외 | 7 | 추론 구현 큐에서 제외 |

Corpus는 캐시된 MiniLM, LFM2, Whisper, DeiT, ResNet, SegFormer, Qwen3.5의 **7개 모델**, 그리고 집계에서 제외한 소형 양성 대조군 1개다. 배치 계약 수정 후 CPU-only 캡처/사전검사는 105.51초에 완료됐다. 실제 모델이 쓰는 추가 non-Core 오버로드는 28개다. 빈도는 이 작은 corpus의 정적 그래프 빈도이며 HF 전체의 인기도나 실행시간이 아니다.

| 우선순위 | 연산/공통 영역 | 막힌 모델 | 직접 차단 노드 | 주요 해결 조건 |
|---|---|---:|---:|---|
| 1 | expand / broadcasting 배치 계약 | 5 | 13 | bool 마스크, stride-zero 및 출력 물질화 조건 |
| 2 | matmul / contraction | 4 | 186 | 비연속 입력 packing, 고차원 geometry, FP32 입력 계약 |
| 3 | softmax | 4 | 30 | 축·누산·입출력 dtype·정밀도 계약 |
| 4 | zeros 등 상수 생성 | 4 | 22 | 스칼라/정적 생성 ABI, 준비 단계와 NPU 계산 구분 |
| 5 | boolean and / predicate | 4 | 8 | bool 표현과 마스크 연산 계약 |

첫 순위였던 transpose의 직접 차단은 공통 배치 경계 수정으로 5개 모델/317개 노드에서 3개 모델/183개 노드로 감소했다. [첫 구현·실제 NPU 검증](VALUE_MATERIALIZATION_20261110.md)과 최신 자동 생성 표를 함께 확인한다.

이는 명령어마다 독립 커널을 하나씩 작성하라는 뜻이 아니다. 기존 layout·pointwise·reduction·contraction 생성기를 확장하고, 같은 원인/별칭은 공통 규칙으로 해결한다. `transpose`는 일부 입력에서 이미 NPU 증거가 있지만 비연속 출력 계약까지 지원된 것은 아니다. `expand`의 첫 실패는 bool 텐서다. FP32 matmul 문제를 무단 BF16 변환으로 통과시키지 않는다.

## 기계식 실행 절차

현재 소스의 `tplmachine.research.core_aten`을 사용한다. 새로운 패키지 의존성은 없다. `snapshot`만 설치된 Torch를 읽으며 `report`는 저장된 JSON만 읽는다.

```bash
# Torch/SDK가 바뀌면 다시 생성. NPU·모델·컴파일러 실행 없음.
python -m tplmachine.research.core_aten snapshot --out baseline.json

# 신뢰하는 offline factory는 (frozen_model, inputs, provenance)를 반환한다.
# 앞 단계에서 다운로드/모델 크기 제한을 적용한다. 역전파/학습 없음.
python -m tplmachine.research.preflight \
  --factory /trusted/fixtures.py:fixture --cases CASE1 CASE2 --out /new/cohort

# NPU 증거 요약이 없으면 --evidence는 생략한다. 증거를 만들어내지 않는다.
python -m tplmachine.research.core_aten report \
  --baseline baseline.json --campaign /new/cohort \
  --evidence /path/qualified-feature-summary.json \
  --out /new/support --limit 3

# 기존 수리 큐를 빈도 기준으로 연결. 전체 로그를 LLM에게 주지 않는다.
python -m tplmachine.research.repair_queue \
  --campaign /new/cohort --coverage /new/support/coverage.json \
  --out /new/support/repair-queue.json --limit 3
```

`report`는 `coverage.json`, `priority.json`, `CORE_ATEN_SUPPORT.md`를 만든다. CLI에는 개수와 상위 몇 개만 출력한다. 여러 corpus는 `--campaign`을 반복 지정하고 합성 대조군은 `--exclude-case CASE`로 제외한다. 동일 모델을 여러 shape/버전으로 검사해도 각 연산의 모델 수는 한 번만 세고, 노드 빈도는 모델별 최대값을 사용한다. 오래된 admission 계측이나 누락된 캡처는 unknown/누락 사례로 남긴다.

`metadata_admitted`는 현재 그래프 규칙 검사를 통과했다는 뜻이다. 학습 데이터, 성능 정답 또는 NPU 실행 성공으로 사용하지 않는다. 뒤 연산의 binding dependency는 새 TCL 구현 과제와 분리한다. 수리 큐는 노드 이름만 다른 packing 오류를 하나로 묶되 원래 오류·노드·보고서 해시는 남긴다. 원인 그룹은 여전히 조사 가설이며 65개가 모두 독립 원인이라는 뜻은 아니다.

### 수정·검증·갱신 루프

1. 상위 연산의 실패 이유와 대표 shape/dtype/layout만 읽는다. 해당 의미 계열의 기존 구현·공식 SDK·공개 분해부터 재사용한다.
2. 쉬운/경계/어려운 대표 계약으로 작은 CPU/NPU 테스트를 만들고, 수치·반복 실행·공식 trace를 검사한다. 모든 dtype×shape 조합을 열거하지 않는다.
3. 영향받은 모델만 CPU-only preflight로 다시 검사한다. 하나의 원인을 수정해 줄어든 직접 실패와 의존 실패를 구별한다.
4. 상태표와 큐를 재생성한다. 이미 검증한 signature와 다른 계약은 부분 지원으로 남긴다. SDK가 다른 증거는 승계하지 않는다.
5. 전체 차단점이 해소된 모델은 독립 프로세스 `build_verified_model`로 실제 FXB·수치·NPU·반복 실행을 검증한다. 통과 전에는 모델 전체 지원을 선언하지 않는다.

첫 단계는 상태 관리·사전검사·큐 선택이며, 후속 단계에서 공통 배치 경계를 구현하고 작은 NPU 사례 4개를 검증했다. 상태표·수리 큐 단위 테스트 9개를 포함한 관련 CPU 테스트 총 57개가 통과했다. 전체 모델 NPU 실행 성공은 추가하지 않았다. 기존 SDK를 변경하거나 25번 서버에 접근하지 않았다.

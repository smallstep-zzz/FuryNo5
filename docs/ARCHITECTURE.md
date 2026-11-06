# 구현 구조와 신뢰 경계

0.3의 모델 계약→의미 분석→예측/실측 피드백→BuildBundle 흐름은 [RESEARCH_IMPLEMENTATION.md](RESEARCH_IMPLEMENTATION.md)에 있습니다. 아래 기존 IR v1 구조는 호환성을 위해 유지합니다.

## 1. 역할

```
명시적 Program IR + Profile
      │
      ├── validate: 순수 기계적 제약 검사 ── 실패 → 후보 거부
      │
      └── prepare: 비용 + 의존성 + 자원 점유
                         │
                  Python / Rust scheduler
                         │
                  independent event verifier
                         │
                    성능 예측 보고서
                         │
        잔차 ML (선택, 정확성 검사에 영향 없음)
                         │
            제한된 후보 비교 / advisory sidecar
```

`oracle.compare`는 독립 입력(기준 출력, 실제 출력)을 받습니다. 예측 모델이 comparator를 호출해서 결과를 조작하거나 허용 오차를 학습하는 경로가 없습니다. 불확실성은 성능 순위에만 영향을 주며, 수치 정확성과 실제 하드웨어 안전은 여전히 별도 증거가 필요합니다.

## 2. 메모리의 지역성

메모리 `region` 이름은 배치 단위입니다. 예: `spm.pe0`, `spm.pe1`, `hbm.chip0`. 각 region에 개별 capacity/alignment가 있으며, region 간 용량을 합산해 지역 초과를 허용하지 않습니다. cost entry의 `accessible_regions`는 해당 실행 경로가 실제 접근할 수 있다고 사용자가 선언한 영역입니다. 이 선언 자체의 실리콘 진위는 TPLMachine이 알 수 없습니다.

주소 충돌은 영역과 `[offset, offset+allocation_bytes)`로 검사합니다. 다른 buffer가 같은 범위를 쓰려면, 이전 buffer의 모든 사용이 다음 buffer의 모든 사용보다 DAG상 앞서야 합니다. 입력(`initialized=true`)은 시간 0부터 존재하고 출력(`output=true`)은 종료까지 보존합니다. 따라서 예측기가 임의로 정한 시작/종료 시간을 근거로 주소 alias를 허용하지 않습니다. 보수적이어서 일부 합법적인 정교한 sub-buffer 재사용도 거부합니다.

bank mapping은 `(byte_address // bank_width) % banks`라는 **profile에 명시한 간단한 모델**입니다. `model_bank_contention=true`일 때 전체 allocation이 건드리는 bank를 연산 동안 예약합니다. 이것은 실제 RNGD의 bank 해시·접근 빈도·burst·arbiter를 복원한 것이 아닙니다. 선택적으로 끌 수 있습니다.

초기 탐색은 동일 region 안의 offset만 바꿉니다. PE/region을 바꾸는 후보는 explicit transfer 삽입, 접근 경로와 compiler validation을 함께 다뤄야 하므로 자동 제공하지 않습니다.

## 3. 스케줄 의미

`deps`는 생산자/소비자 순서입니다. `context_order=true`이면 source order에 따라 같은 context의 추가 edge를 만듭니다. resource capacity는 서로 다른 context 간 공유 자원을 나타냅니다. 모든 operation은 원자적인 resource reservation입니다. latency와 initiation interval을 분리하는 세밀한 파이프라인 모델은 후속 과제입니다.

우선순위는 source order 또는 남은 DAG critical-path 길이입니다. 준비된 작업 중 자원이 허용하는 작업을 시작하고, 다음 완료 시점으로 이동합니다. 동일 입력에서 결과는 결정적입니다. Rust 실행 파일도 같은 protocol과 순서를 사용하고, Python이 반환된 event의 완전성·의존성·자원 capacity를 다시 검사합니다.

비용은 `startup + work / work_per_tick + transfer_bytes / bytes_per_tick`입니다. 개별 연산 내부의 계산/전송 overlap을 임의로 가정하지 않습니다. 겹침을 표현하려면 각각을 별도 node로 모델링해야 합니다. 프로파일의 uncertainty를 이용한 `sensitivity_interval`은 통계적 confidence interval이 아닙니다.

## 4. 비용 모델과 데이터

경계가 다른 시간을 혼합하지 않습니다. 커널 장치 시간, 그래프 실행 시간, Python API wall time, cold-load 시간은 각각 다른 측정 과제입니다. `environment`에 scope, SDK, compiler, firmware, device/fusion, frequency policy, shape regime, measurement policy를 기록할 것을 권합니다. 동일 profile hash/unit/environment만 보정에 사용할 수 있습니다.

공식 compiler schedule timing은 compiler estimate이지 실측 정답이 아닙니다. profile의 `hardware_measured` 분류도 그 상수의 출처를 뜻할 뿐, 이번 예측을 하드웨어에서 실행했다는 뜻이 아닙니다. 출력은 항상 `hardware_measured=false`입니다.

## 5. 크기와 범위

v1: 최대 operation 2000, buffer 2000, JSON 16 MiB. whole-buffer pairwise alias 검사는 제곱 비용이며 거대한 모델의 모든 instruction을 한 번에 넣는 용도가 아닙니다. kernel/subgraph 수준으로 나누세요. 검색은 caller의 명시적 후보 예산을 초과하면 중단합니다.

Python은 IR·검증·탐색·ML·CLI·외부 도구와의 계약을 담당합니다. Rust는 반복되는 resource scheduling에 한정했습니다. 네이티브 구현의 속도 이득은 아직 측정하지 않았으며 처음부터 모든 계층을 Rust로 옮기지 않았습니다.

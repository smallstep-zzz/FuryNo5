# FuryNo5vISA 그래프 백엔드

별도의 실험 진입점 `FuryNo5vISA`에서 신뢰할 수 있는 `torch.export` 캡처를 입력한다.
지원하는 전체 정적 그래프를 검사해 원래 ATen 연산과 vISA 진입점의 대응을
`plan.json` 및 패키지의 `execution_plan.json`에 저장한다.

    FuryNo5vISA graph build --exported model.pt2 --output graph-build --compile --schedules
    FuryNo5vISA graph observe graph-build/baseline.tc --tcc /path/to/furiosa-tcc \
      --output tcc-observation --rea-script /path/to/rea.mjs
    FuryNo5vISA graph package graph-build --output graph.fxbx \
      --tcl-observation tcc-observation/observation.json
    FuryNo5vISA graph validate graph.fxbx --exported model.pt2 \
      --runtime-python /path/to/sdk-venv/bin/python --output validation
    FuryNo5vISA graph rea graph.fxbx --rea-script /path/to/rea.mjs --output package-inventory
    FuryNo5vISA graph compare graph-build /path/to/crossed/comparison.json

SDK 2026.4 및 Furiosa Opt 0.10.0과 [기존 도구 체인 준비](VISA_V2_EXPERIMENT.md#실행)를
사용한다. `build`에서 `--compile`을 생략하면 코드, 모델 계획과 비교 TCL까지만
생성한다. 패키지에 TCL 관측을 붙이려면 원본 캡처에서 생성한 비교 TCL의 해시가
관측의 소스 해시와 같아야 한다. `observe`의 직접 EDF 생성과 정적 평가 결과는
따로 기록된다.

예제와 교차 측정 실행기는 구분되어 있다.

    python tests/hardware/visa_graph_abba.py fixture model.pt2
    FuryNo5vISA graph build --exported model.pt2 --output dm-build --dm --compile --schedules
    python tests/hardware/visa_graph_abba.py compare --build graph-build --exported model.pt2 \
      --output crossed --sdk-python /path/to/sdk-venv/bin/python

## 컴파일러에서 관측한 최적화

동일한 BF16 `Linear → ReLU → Linear`를 전체 TCL 또는 두 TCL 구간으로
제출했다. 공식 TCC 평가기에서 두 구간의 합은 9,376사이클, 전체는
8,188사이클이었다. 전체 LIR은 DPE 두 개와 Elementwise 하나를 보존하면서
메모리 읽기 4→3회, 쓰기 2→1회로 줄었고, 두 번째 가중치의 DMA 중
396사이클이 첫 DPE 계산과 겹쳤다. 중간값 두 개가 SRAM에 머물렀으며
수명이 겹치지 않는 동일 SRAM 주소 두 쌍이 보였다.

공식 TCC 로그는 TCL→DFG→primitive→kernelized→prelower→postlower
진행을 출력했다. 19번의 직접 uncached EDF 생성은
`prelower → postlower`에서 90초 진단 한도에 닿았다. REA 4.0.1은
관측 ZIP의 TCL, 공식 플롯, 출력, 로그, 기록 해시를 확인했다.
패스 내부 변환 규칙은 공개 근거상 미확인으로 남긴다.

## vISA가 지원하는 융합과 실행

- bias 없는 정적 BF16 Linear와 그 결과를 단독으로 소비하는 ReLU를 지원한다.
  연속 메모리의 앞쪽 배치 차원은 GEMM의 행으로 묶고 출력 ABI에서는 원래
  차원을 유지한다. ReLU는 DPE 결과의 BF16 변환과 같은 장치 epilogue에서 실행한다.
- INT32 또는 INT64 인덱스와 BF16 또는 FP32 테이블을 받는 `aten.embedding`을
  지원한다. 정적 모양과 인덱스 범위를 검사하고, 선택한 행은 NPU가 조회한다.
  같은 그래프에서 BF16 임베딩 출력을 다음 Linear에 전달할 수 있다.
- 같은 프로세스의 여러 vISA 커널은 HBM 핸들을 공유한다. 마지막 소비 이후
  중간값의 참조를 해제하고, 다른 분기나 최종 출력에서 쓰는 값은 보존한다.
  런타임에서 중간값의 호스트 전송 횟수를 기록한다. 새 패키지는 fxbX 세션당
  한 번만 워커를 열고 장치와 상수 가중치를 재사용한다.
- `--whole`은 연결된 두 Linear의 동일 ABI를 하나의 공식 vISA 진입점으로
  묶는 비교 후보를 만든다. 계획의 의미 구간 수와 물리 디스패치 수를
  각각 남긴다. 이 경로에서 중간값은 장치 HBM에 있다.
- `--aligned`는 연속 출력 폭이 256바이트 이상인 합법적인 매핑을 시도한다.
  `--dm`은 한 진입점에서 앞뒤 행 타일을 맞추고, 전체 중간 열을 다음
  DPE가 사용하는 DM 배치로 직접 생성한다. 공통 검사에서 모든 후보의 slice당
  TRF 상한을 확인한다. 정렬 후보가 용량을 넘으면 합법적인 기본 후보를 사용하고
  빌드 기록에 사유를 남긴다. 9번의 `M=512, N=512, K=1024` 검증에서
  32×32 타일로 컴파일한 fxbX의 두 출력이 CPU 기준과 비트 단위로 일치했다.
  뒤 프로젝션에서 필요한 slice가 중간값을 중복 계산할 수 있어
  절약한 메모리 이동과 늘어난 연산을 실측에서 함께 비교해야 한다.
- 패키지는 지정한 dtype의 정확한 바이트 길이, 유한 부동소수점 값과 인덱스
  범위를 요청 실행 전에 확인한다. 잘못된 요청을 수정해 같은 세션으로 다시
  호출할 수 있다. 네이티브 런타임은 GEMM 중간 누산 범위를 별도로 확인한다.
  ReLU epilogue는
  -0을 +0으로 바꿀 수 있으므로 수치 검증에서 0의 부호 차이와 실제 수치
  불일치를 각각 집계한다.

## 성능 비교 방법

`tests/hardware/visa_graph_abba.py`는 기존 SDK 전체 그래프, 직접 작성한 동일
TCL 영역, 그리고 vISA를 `SDK → TCL → vISA → vISA → TCL → SDK` 순서로
한 장치에서 실행한다. 입력·가중치가 장치에 상주한 뒤 완료를 기다리는 경계에서
첫 호출 및 워밍업 8회를 제외한다. 공식 프로파일은 별도 실행으로 수집한다.
각 경로의 CPU 기준 출력, 독점 NPU 실행과 기존 경로의 CPU 폴백 비활성화를
확인한다. `graph compare`는 일치하는 실행기·캡처에서 얻은 비교 자료로 결정한다.

기본 16×16 vISA 스케줄에서 두 출력 DMA가 각각 36,915사이클을 사용했다.
16×128을 적용하면 두 정적 스케줄이 41,609→7,023 및
49,674→20,821사이클로 단축됐다. 이후 병목은 RHS 전송으로 이동했다.

| 9번 같은 RNGD의 정렬 후보 비교 | p50 | p95 |
| --- | ---: | ---: |
| SDK 전체 그래프 | 78.74µs | 86.06µs |
| 동일 전체 TCL | 87.37µs | 95.96µs |
| vISA 16×128, 두 장치 진입점 | 49.91µs | 56.43µs |

각 경로의 유효 표본은 202개다. 별도의 vISA끼리의 ABBA에서는
16×16→16×128 p50이 141.73→50.83µs였다.

| 9번 같은 RNGD의 DM 후보 비교 | p50 | p95 |
| --- | ---: | ---: |
| SDK 전체 그래프 | 79.01µs | 85.06µs |
| 동일 전체 TCL | 87.03µs | 96.95µs |
| vISA DM 중간값, 한 장치 진입점 | 37.70µs | 43.87µs |

DM 후보도 경로별 유효 표본은 202개다. vISA 첫 호출은 138.16μs와
120.99μs였다. DM 공식 스케줄에서 최종 출력 쓰기만 남았고,
뒤쪽 가중치 DMA가 앞쪽 Main Tensor Unit의 2,313사이클 전체와 겹쳤다.
세 개의 입력 전송과 단일 출력 전송, 정적 span 25,891사이클을 기록했다.
별도 ABBA에서 16×128 두 진입점과 DM 한 진입점의 p50은
50.30→36.76µs, p95는 55.52→44.31µs였다. 두 개의 고정 입력에 대해
최종 DM fxbX를 새 프로세스에서 실행해 출력 131,072개를 원본 CPU 그래프와
비트 단위로 확인했다.
19번의 DM 빌드는 파일 캐시가 포함된 79GB 작업 한도에 닿아 멈췄으며,
동일 후보의 공식 빌드와 실측은 9번에서 완료했다.

이 실험의 검증 모델은 초기화한 두 프로젝션으로 이루어진 전체 정적 테스트 그래프다.
범용 HF 체크포인트의 attention, normalization, KV 상태, 동적 shape, bias, 복합
출력 트리에는 별도 lowering과 독립 검증이 필요하다.
[Julia-1의 실제 캡처 진단과 임베딩 검증](FURYNO5VISA_JULIA_1.md)을 참고한다.

- [Furiosa SDK의 Torch와 TCL 경로](https://developer.furiosa.ai/latest/en/whatsnew/release-2026.3.0.html)
- [Furiosa Opt 공식 DPE commit-cast ReLU](https://developer.furiosa.ai/furiosa-opt/book/computing-tensors/commit-adapter.html)
- [Furiosa Opt v0.10.0의 한 진입점 내 다중 연산 예제](https://github.com/furiosa-ai/furiosa-opt/blob/v0.10.0/furiosa-opt-examples/src/mnist/mod.rs#L185-L197)

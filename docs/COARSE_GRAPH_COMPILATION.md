# 큰 그래프 컴파일: 경로와 YOLO26 실측

11월 26일 후속 구현에서 stem 9연산의 단일 TCL 컴파일·NPU 검증과
패딩·depthwise·pool·scalar 경계 수정을 진행했습니다.
[최신 후속 결과](YOLO26_COARSE_FOLLOWUP_20261126.md)를 함께 확인하세요.
아래 표는 11월 25일 기준의 실패를 보존한 기록입니다.

기준 소스는 main `ff83effda39ab2467126bf55534c393557754212`, SDK는
Furiosa 2026.4.0입니다. PR #26·#34는 main에 병합했습니다.
9번의 로컬 CPU 회귀 검사는 863개 통과·3개 건너뜀, FXB 검사는 102개 통과입니다.
GitHub CI는 결제·지출 한도로 시작되지 못해 사용자 지시에 따라 로컬 검증 후
병합했습니다. Rust 도구가 없어 별도 Rust 검사는 실행하지 않았습니다.

## 경로를 구분하기

- `execution_plan.export_model`(개별 커널 컴파일, 기본 차단): 국소 수정 확인·성능 측정에만
  `per_kernel=True` 또는 `FURYNO5_ALLOW_PER_KERNEL=1`로 허용합니다. `preflight_only=True`는 제한 없습니다.
  연산을 지원 규칙으로 낮춘 뒤 EDF 실행 계획을
  만듭니다. `region_fusion="whole"`도 `tcl_region.emit_region`의 최대 8연산
  제한을 받으므로 큰 YOLO 전체를 컴파일러에 제공했다는 뜻이 아닙니다.
- `furyno5.prepare_model_direct` / `direct_runtime.prepare_model`: export된
  그래프 전체를 `compiler.compile`에 제출합니다. `spatial_convolutions=True`는
  공간 합성곱을 패킹·행렬곱으로 표현합니다. 개별 EDF 실행 계획을 만들지 않습니다.
- 공식 `CompileModule.from_exported`는 제출 전에 SDK 전처리도 수행합니다.
  기존 직접 경로의 낮은 수준 `compiler.compile` 호출과 같지 않습니다.
  아래 실험은 두 경로를 모두 실제로 호출했습니다.

큰 단위 요청에서는 먼저 전체를 제출하고 실제 거부 경계만 나눕니다. 작은 부분
융합으로 대체하거나 `max_ops`만 무작정 높이지 않습니다. SDK가 받는 큰 그래프,
작성된 TCL 함수, 외부에서 호출하는 Runnable, 내부 NPU Task는 서로 다른 수입니다.
하나의 SDK 그래프가 하나의 작성 TCL 파일이라는 주장도 피합니다.

## Adaptive whole-graph compilation

`tests/hardware/build_coarse_bundle.py --captured CAPTURE --output RUN`은
분할 수를 지정하지 않으면 전체 **1구간**으로 시작합니다. 실제 SDK 컴파일 거부나
컴파일 중 cgroup 보호 종료가 확인되면, 실패한 구간 하나만 완결된 모듈 경계에서
절반 가까운 두 자식으로 교체합니다. 따라서 전체 수는 1→2→3…으로 증가하며,
이미 성공한 구간은 원본 연산·SDK·입력 ABI와 payload hash가 같은 exact replay로
재사용합니다. 매번 모델 전체를 2개·3개로 다시 균등 분할하지 않습니다.

`RUN/history.json`은 전체 원본 hash, 부모 실패 근거, 두 자식의 원본 연산과
경계 선택 근거를 보존합니다. `RUN/result.json`의 `final_bundle`이 완성한
실행 묶음 경로입니다. 명시한 분할 예산 소진, 의미 경계 부족, 수치·준비·replay
실패는 별도 pending/repair 상태로 멈추며, 최종 최소 분할이나 NPU 검증 완료로
표시하지 않습니다. 기본 cgroup 보호 한도는 77GB이고 clock cutoff는 없습니다.
자동 분할 수에는 고정 상한을 두지 않습니다. `--split-budget`은 운영자가
별도로 한도를 정할 때만 씁니다. 이 제어기는 SDK/수식/코드를 자동 수정하거나
유료 LLM을 호출하지 않으며, 공통 규칙의 코드 수정에는 기존 bounded journal을 유지합니다.
큰 작업은 SSH 종료에 영향받지 않도록 기존 detached 실행 방식을 사용합니다.

`--parts N`은 기존 고정 분할 실험을 재현하는 **명시적 진단 경로**로 남깁니다.
그 경로의 결과는 `partition_policy=explicit_fixed_diagnostic`이며 전체부터의
이분할 이력을 대신하지 않습니다. 자동 경로에서 기본 4구간은 제거했습니다.

## Fragmentation review

컴파일/패키징 반환값과 `preflight.json`/`result.json`의 `fragmentation_review`는
producer 구간·실행 계획 단계·고유 EDF 등의 개수가 **50 이상**이면
`code=FRAGMENTATION_REVIEW_REQUIRED,status=review_required`를 반환합니다.
큰 구간 묶음 CLI도 요청 구간이 50 이상이면 이 메시지를 stderr에 출력합니다.
기존 파일 생성과 컴파일 성공 여부는 보존하며, 경고가 최적화 완료를 뜻하지 않습니다.

개수는 지침 검토를 요청하는 신호이며 위반 판정이나 하드웨어 타일 수가 아닙니다.
실제 측정하지 않은 `runtime_calls`는 null로 남깁니다. NPU Task 수, 작성 TCL 수,
병합 그룹 수를 실제 외부 호출 수로 바꾸어 쓰지 않습니다. VE/DPE 생성 코드만으로
EDF 내부 명령·메모리 이동·타일 스케줄을 확인했다고 주장하지 않습니다.

FHA의 `optimization-workflow.md#fragmentation-review`를 따릅니다. 실패한 큰
구간만 유효한 의미 경계에서 절반에 가깝게 나누고 성공한 자식은 보존합니다.
실패한 자식만 반복 재분할합니다. 수정 예산은 초기화하지 않습니다. 실패 증거 하나,
경고 확인 표시, 예산 소진으로 검토를 완료하지 않습니다. 컴파일/실행/NPU/수치
판정은 계속 별도로 검증합니다.

## 원본 FP32 YOLO26n 결과

고정된 공식 ONNX 체크포인트와 640×640 실제 이미지 두 장을 사용했습니다.
모델 dtype을 바꾸거나 CPU 모델 폴백을 켜지 않았습니다. 모든 행은 실제 컴파일
호출 결과이며 dry-run이 아닙니다.

| 제출 단위 | 제출된 연산 | 결과 |
|---|---:|---|
| 전체, 직접 경로 | 447 | `upsample_nearest2d.vec`를 DFG로 읽지 못함 |
| 전체, SDK 전처리 포함 | 480 | `remainder`가 primitive 단계까지 남아 검증 거부 |
| 백본·넥·디코드 전체 | 446 | `Concrete(4)` / `Concrete(3)` 라벨 충돌 |
| stem 전체 | 9 | `TensorOperation must not have non-tile operations` |
| 나머지 백본 | 168 | 같은 TensorOperation 오류 |
| 넥 전체 | 187 | 같은 TensorOperation 오류 |
| 디코드 전체 | 76 | 같은 concrete 라벨 충돌 |
| 순위 헤드 전체 | 40 | 같은 remainder 검증 거부 |

각 행은 컴파일러에 한 그래프로 제출했습니다. 5개 구간도 완성되지 않았으므로
이 모델이 5개 Runnable로 실행된다는 뜻은 아닙니다. 전체 모델 산출물과 추론
속도는 아직 없습니다. 이전 7,189단계 패키지의 속도를 이번 결과로 재사용하지 않습니다.

stem에 공개 Vision 정책을 적용해도 TensorOperation 오류는 같았습니다.
기존 공간 합성곱 분해 옵션에서는 세 Conv의 CPU 결과가 원본 오차 기준을 통과했고,
137연산을 한 그래프로 제출했습니다. 실제 컴파일 78.43초 뒤
`Inconsistent tensor group offsets for T2181 and T2080`에서 거부됐습니다.
작업의 peak cgroup 메모리는 71,716,302,848 bytes였습니다. 메모리 감시·시간 제한이
중단한 작업이 아니며, 실패한 작업이 NPU에서 실행됐다고 기록하지 않습니다.

`Concrete(4)`와 `Concrete(3)`은 오류 문자열입니다. 실제 입력 크기가 4와 3으로
잘못 연결됐다는 원인은 아직 입증하지 못했습니다. 후기 텐서 ID도 원본 ATen
노드와의 대응을 확인하기 전에는 임의로 특정 노드에 붙이지 않습니다.

## 전체 모델 없이 첫 실패 재현

실제 첫 Conv를 활성화 없이 단독 제출해도 같은 TensorOperation 오류가 납니다.

- 입력: FP32 `[1,3,640,640]`
- 가중치: FP32 `[16,3,3,3]`, bias `[16]`
- stride `[2,2]`, padding `[1,1]`, dilation `[1,1]`, groups `1`
- 출력: FP32 `[1,16,320,320]`
- fixture SHA256: `d769b154e73c45f4753b76250666eca36b303e387c9f9ca5797398e5bad88de5`

9번에서 검증한 SDK Python과 런타임 경로를 사용합니다. 입력·가중치는 서버 캐시에
있으며 저장소에 포함하지 않습니다. ONNX, 변환기, 전체 YOLO 가중치를 다시
로드할 필요가 없습니다. 실패를 재현하면 명령은 비정상 종료합니다.

```bash
SDK=/root/miniconda3/envs/furiosa02/bin/python
CASE=/root/.cache/fury-coarse-conv-repro-20261125
export PYTHONPATH="$PWD:/root/.cache/fury-dual-flux3-20261124/runtime-099"
RAYON_NUM_THREADS=16 OMP_NUM_THREADS=2 "$SDK" tests/hardware/repro_coarse_conv.py \
  --fixture "$CASE/conv-fixture.safetensors" --contract "$CASE/result.json" \
  --output "$CASE/new-fp32-repro"
```

대조군인 FP32 `[32,32,1,1]` Conv→Sigmoid→Mul은 단일 Runnable로 NPU 실행과
독립 재현을 통과했습니다. 두 입력의 최대 절대오차는 각각 1.526e-5, 2.289e-5,
허용오차는 `1e-4 + 1e-4×|CPU|`입니다. 공식 추적은 한 호출·NPU Task 2개,
미확인 그래프 0개·CPU 폴백 0건입니다. 이것은 전체 YOLO 실행 검증이 아닙니다.

## 보완할 경계

1. **SDK 전처리 연결:** 큰 그래프의 전처리와 실제 컴파일 ABI·가중치 바인딩·캐시
   계약을 함께 연결해야 합니다. 공식 전처리는 resize/repeat를 통과시켰으므로
   이 문제만을 위해 별도 수학 구현을 중복 추가하지 않았습니다.
2. **FP32 공간 합성곱과 패킹:** 기존 검증된 No5 경로가 있다는 이유로 개별 EDF를
   수천 번 호출하지 말고, 그 패킹·수축 규칙을 큰 컴파일 단위 안에 연결할 방법을
   검증해야 합니다. 단순 패킹·행렬곱 대체도 후기 offset 오류가 나므로 소유 버퍼,
   strided view·별칭 경계가 다음 점검 대상입니다. `.contiguous()` 호출만으로
   소유권이 증명되지는 않습니다. offset 검사를 무시해서는 안 됩니다.
3. **순위 인덱스 remainder:** 현재 실패는 TopK 인덱스의 나머지 연산입니다.
   음수가 아닌 범위·양의 제수·곱셈 비오버플로를 증명한 계약에서는
   `i - trunc(i / d) * d`를 후보로 검토할 수 있습니다. 아직 구현·NPU 검증을
   완료한 규칙이 아니며, 임의 int64를 int32나 부동소수로 바꾸는 해법이 아닙니다.

이 결과만으로 NPU가 FP32 공간 합성곱을 원천적으로 지원하지 못한다고 판단하지
않습니다. 현재 SDK 경로·컴파일 정책에서의 거부와 No5 통합 보완을 구분합니다.
정밀도 완화나 작은 시험 성공으로 전체 모델 성공을 대신하지 않습니다.

[기계 판독 기록](validation/yolo26-coarse-graph-20261125.json)에 소스 커밋,
구간별 결과·오류·fixture 해시와 원본 경로를 보존했습니다. 19번의 원본 실행
폴더는 `/root/.cache/fury-yolo26-coarse-main-20261125/`입니다. 각 `result.json`,
`graph-1.py`, `graph-1.json`, `traceback.log`를 이용하면 전체 모델을 훑지 않고
해당 구간부터 확인할 수 있습니다. 성공한 대조군만 공식 추적과 NPU 검증 기록이 있습니다.

## RF-DETR 후속 준비 경로, 11월 27일

`tests/hardware/build_coarse_bundle.py`는 캡처의 `cpu_threads`를 사용해 원본
CPU 결과를 bit 단위로 재검사합니다. 예전 캡처에는 기본값2를 적용합니다.
스레드 수를 바꿔 생긴 reduction 차이를 컴파일러 실패로 분류하지 않습니다.

세 준비 옵션은 기본적으로 꺼져 있습니다. `--materialize-state`는 functional
그래프의 불변 CPU state view를 offset0 contiguous 버퍼로 복사하고 원본 CPU
bits를 다시 검사합니다. `--spatial-sampling`은 기존 FP32 grid-sampling TCL을
큰 SDK 그래프 안에 연결하며 필요한 strided operand 복사만 명시합니다.
resize 규칙은 바꾸지 않습니다. `--rotary-layout`은 엄격히 일치하는 FP32
RoPE 패턴의 transpose 위치만 이동하는 실험 옵션입니다. BF16 변환이나
허용오차 완화는 하지 않습니다.

`--keep-going`은 실제 컴파일 단계의 SDK `UnsupportedOpError`를 보존하고
다른 독립 구간의 컴파일을 계속합니다. 준비·무결성·replay·환경 오류는 계속
즉시 실패합니다. 한 구간이라도 거부되면 종료코드는1이고
`stage.partial.json`만 남습니다. `stage.json`이나 NPU 검증 성공을 만들지 않습니다.
재사용은 원본 계약·SDK·정책·payload checksum과 정확한 compiler replay를
계속 요구합니다. FHA의 같은 원인별 수정 예산도 유지합니다.

CPU 단위 검사는 스레드/실패 분류3개, state2개, sampling2개, RoPE5개를
통과했습니다. sampling 연결은19번 SDK에서 두 입력의 실제 작은 NPU probe를
통과했습니다(최대 절대오차5.96e-8, CPU 폴백·소비자 컴파일0). 이는 전체
RF-DETR 지원의 증거가 아닙니다. RF FP32 전체 후보는 아직 컴파일/packing
경계에서 막혀 있으며, Julia RoPE 옵션도 실제 projection 거부를 해결하지
못했습니다. 완성된 모델이나 성능 개선으로 보고하지 않습니다.

## Compile modes (EDF count)

`build_whole(compile_mode=...)`, or `compile_mode` in the split plan FuryFast serves:

| mode | starts from |
|---|---|
| `whole` (default) | one EDF |
| `split_lossless` | at most 15 EDFs |
| `split_saving` | at most 25 EDFs |

Split modes balance weight bytes over the coarsest module boundaries (no unit under 300 MiB of weights,
a chosen value) and compile one unit per process. The plan is made from shapes: it does not predict that a
unit compiles. A unit over the memory limit is bisected, so the count can pass the mode's number
(`over_edf_limit` in `result.json`).

A layer (the pieces of a split layer, an attention with its projections) stays in one EDF, and a
matmul-elementwise-matmul run is cut only when there is no other place. When such a unit alone is over the
limit, `build_whole` first splits its linears into three column pieces and builds again (the first try is
kept as `*-before-layer-split`); still over, it stops with `user_choice_required` and a question. Only
`part_layers=True` lets a layer's parts go to different EDFs.

Run time of split builds against a whole build has not been measured.

# 반복 ATen 부분 그래프를 하나의 TCL로 컴파일

FuryNo5는 모델을 ATen으로 캡처한 뒤 이미 지원하는 연산의 데이터 의존성을 추적합니다. 연속 체인과 분기 후 다시 합쳐지는 부분 그래프를 찾고, 결과를 외부에서 쓰는 중간 텐서는 경계에 둡니다. 같은 TCL 레시피가 여러 층이나 모델에서 나오면 shape·dtype·stride, SDK와 컴파일러 버전이 일치할 때 기존 EDF를 재사용합니다.

## 사용법

이미 빌드 중인 Torch 모델에 `region_fusion` 옵션을 추가합니다. 가중치를 고정한 eval 모델과 고정 크기 CPU 입력을 사용합니다.

```python
from tclmachine import build_verified_model

report = build_verified_model(
    model, example_inputs, "model.fxbx",
    validation_inputs=[changed_inputs],
    atol=0.02, rtol=0.02,
    region_fusion="pointwise",
)
```

허용 오차는 모델에 맞춰 명시합니다. 이 호출은 새 프로세스에서 CPU 기준 출력과 비교하고 NPU 추적 검사를 통과해야 산출물을 공개합니다. `export_model`에서도 같은 옵션을 사용할 수 있으며, 해당 API는 실행 검증 전 산출물을 반환합니다.

| 설정 | 동작 |
| --- | --- |
| `pointwise` | BF16·FP32의 같은 shape 점별 산술·활성화 `add`, `sub`, `mul`, `relu`, `sigmoid`를 조합합니다. 4차원 dense 산술은 외부 shape과 stride를 유지하며 내부를 1차원으로 펼칩니다. |
| `partial` | 점별 산술에 더해 BF16 `linear`, `mm`, `bmm`와 연결된 묶음도 시도합니다. |
| `whole` | 기존 기본값입니다. 자격 조건에 맞는 작은 전체 그래프를 융합합니다. |
| `off` | 이 TCL 융합을 끕니다. 같은 입력과 SDK로 비교할 때 사용합니다. |

`partial`에서는 같은 MLP에 속한 두 선형 투영과 그 사이 곱셈을 자동으로 찾습니다. bias 없는 정적 BF16 `linear → mul → linear`에는 세 연산의 출력 반올림을 유지하는 TCL을 생성합니다. 병합 Runnable을 지원하는 fxbX에서는 Furiosa SDK로 이 TCL을 한 번 컴파일하고, 반복되는 모든 동일 계약에서 재사용합니다. FXBX에는 원래 EDF와 병합 Runnable을 함께 보존합니다. `build_verified_model`은 별도 프로세스에서 원래 단계와 병합 실행의 수치·NPU 실행을 모두 확인한 뒤 산출물을 공개합니다.

부분 융합은 한 묶음에 최대 8개 연산과 16개 입출력 텐서, 논리적 중간 텐서 합계 64 MiB를 허용합니다. 모델 출력과 외부 소비자, 별칭, 레이아웃, 모듈 경계를 확인합니다. 연산마다 원래 dtype으로 쓰는 경계를 TCL에 유지합니다. 일반 브로드캐스팅, 동적 shape, 비연속 뷰, 상태 갱신, 별도 상주 실행 조각은 기존 경로로 처리합니다.

`sigmoid(x) → mul(x, sigmoid(x))`는 같은 부모 아래의 서로 다른 연산 래퍼
모듈에서도 조합합니다. 부모가 다른 모듈, 다른 피연산자를 곱하는 경우, sigmoid
중간값을 외부에서 사용하는 경우에는 이 경계 예외를 적용하지 않습니다. sigmoid의
원래 dtype 반올림을 유지하므로 `x / (1 + exp(-x))`로 대체하지 않습니다. 같은
범위에 이어지는 지원 산술이 있으면 세 연산 이상도 기존 부분 그래프 검색으로
조합합니다. 이는 Conv를 포함한 전체 블록의 융합 지원을 의미하지 않습니다.

2026-11-25 검증에서는 두 연산 gate의 기존 축 스케줄을 유지하고, sigmoid를
포함한 세 연산 이상에서만 축을 공유했습니다. 합성 FP32 `[409600]`의
`sigmoid → mul → add`는 3단계에서 1단계로 줄고 0.729→0.665ms였으며,
유한 출력은 기존 NPU 결과와 비트 일치했습니다. NaN·무한대·부호 있는 0도
독립 소비자에서 검사했습니다. 전체 BF16 모델에 대한 검증은 아닙니다.

19번의 기존 검증 FP32 보완 소스에 이 공통 규칙을 적용한 YOLO26n은 활성화
87곳이 묶였습니다. 실제 체크포인트와 이미지 두 장으로 새 프로세스 네 개를
ABBA 순서로 실행했고, 백본+고정 탐지 헤드의 상주 입력→CPU 결과 P50은
727.36→712.75ms였습니다. 전처리·초기 H2D·로드·컴파일은 제외했습니다.
전체 CPU 기준 오차 검사를 통과했고, NPU 단계는 8,047→7,960개로 모두 확인,
CPU 폴백·소비자 컴파일은 0건이었습니다. 일반 main만의 빌드, 전체 데이터셋
mAP 또는 40 FPS 달성을 검증한 결과는 아닙니다.

처음 만든 세 연산 스케줄은 느렸고, 모든 두 연산에 축 공유를 적용한 후보도
전체 YOLO에서 느려 채택하지 않았습니다. 묶음 크기만으로 성능을 보장하지
않으며 모델별 전체 실행 비교가 필요합니다.
[FHA 시험 기록](https://github.com/smallstep-zzz/Furiosa-Hug-Anything/blob/main/docs/validation/fusion-gap-repair-20261125.json)에 채택·보류 결과와 재현 경로를 보존합니다.

후보는 최대 512개까지 검사합니다. 특수 세 연산 계약을 우선 시험하고, 다른 후보는 반복 사용을 포함해 제거 가능한 실행 단계 수로 순위를 매깁니다. 후보가 거부되면 같은 구간에서 더 작은 묶음도 다시 검토합니다. `region_compile_limit`으로 추가 컴파일을 시도할 서로 다른 레시피 수를 정합니다. 기본값은 8이며 허용 범위는 1–32입니다. 선택된 후보가 없으면 원래 커널을 사용합니다. 캐시 무결성 오류는 빌드를 실패시킵니다. 한도를 바꿔 실패한 계약을 다시 조사하려면 `FURYNO5_RETRY_REJECTED=1`을 설정할 수 있습니다.

기본 빌드에서는 조밀한 정적 BF16 선형의 `출력 원소 수 × 입력 폭`이 2³⁰을 넘으면 독립 토큰 또는 출력 채널 타일을 먼저 검토합니다. 각 타일은 원래 입력 폭 전체에 걸쳐 곱을 누산하고 편향을 더한 뒤 BF16으로 반올림합니다. 결과를 연결해 원래 출력 형상과 순서를 복구합니다. 분할은 8개 이내의 타일을 기존 연결 커널로 조립할 수 있을 때 적용됩니다. 이 수치는 컴파일 전에 어떤 후보를 제출할지 결정하는 기준입니다.

여러 수축을 묶은 후보에도 수축 크기의 합으로 같은 기준을 적용합니다. 큰 합성 커널은 TCC와 SDK에 제출하기 전에 더 작은 구간으로 나눠 검토합니다. `preflight.json`의 `bf16_linear_tiles`와 `aten-fusion.json`의 `oversized_regions_split`에서 결정 근거를 확인할 수 있습니다. `export_model(..., strict=True)`는 이 사전 분할을 해제합니다. 컴파일러 오류가 남으면 기존의 계층 및 노드 단위 재시도가 이어집니다.

## 후보 조사

```python
from tclmachine import export_model

report = export_model(
    model, example_inputs, "model.fxbx",
    preflight_only=True, region_fusion="partial",
)
print(report["partial_fusion"])
```

`model.fxbx.plan/aten-fusion.json`에 연산 순서별 빈도, 반복 레시피, 후보 검색 한도 도달 여부, 컴파일 결과와 실제 적용 건수를 남깁니다. 이미 저장된 실행 계획은 아래 도구로 한꺼번에 조사할 수 있습니다.

`sdk_merged_regions`는 패키지에 봉입한 세 연산 묶음 수입니다. `removed_steps`에는 원래 계획에서 실제 삭제한 단계만 들어갑니다. SDK 병합 시 원래 계획의 세 단계는 추적과 호환성 확인에 쓸 수 있도록 보존합니다.

```bash
PYTHONPATH=. python tests/hardware/bench_aten_regions.py \
  --plan 'MiniLM=/path/to/minilm.fxbx.plan' \
  --plan 'Qwen=/path/to/qwen-prefill.fxbx.plan' \
  --output inventory.json
```

실제 모델 8종의 이전 실행 계획 9개에서 `linear → add`가 5종에 걸쳐 241회, `mul → linear`가 3종에 걸쳐 109회, `linear → mul → linear`가 2종에 걸쳐 99회 발견됐습니다. 후보 구간이 겹칠 수 있습니다. RF-DETR-Seg는 남아 있는 컴파일 요청으로 확인 가능한 범위만 집계했습니다. 모델별 원본 경로와 범위는 [후보 조사 결과](validation/aten-region-inventory-20261124.json)에 있습니다.

## 5번 서버 RNGD 검증

Furiosa SDK 2026.4.0과 Torch 2.10.0+cpu를 사용했습니다. 같은 입력으로 `off → partial → partial → off` 순서로 교대 실행했습니다. 로드와 워밍업은 아래 추론 시간에서 제외했습니다. CPU에서 완료 결과를 받는 시간까지 측정했고, NPU 추적은 별도 호출로 수집했습니다.

| 실제 체크포인트 | 고정 입력 | 실행 계획 단계 | 추론 중앙값 | 결과 |
| --- | --- | ---: | ---: | --- |
| all-MiniLM-L6-v2 | 16토큰 | 360 → 359 | 4.419 → 4.431 ms | 속도 차이는 작았습니다. 두 문장 출력이 융합 전후 일치했습니다. |
| Julia-1 | 40토큰 | 1,960 → 1,960 | 50.873 → 51.093 ms | 후보 컴파일 거부 후 기존 커널로 실행했습니다. 선택 결과와 출력이 일치했습니다. |

두 모델 모두 새 패키지에서 원본 체크포인트를 읽었습니다. 상수 준비를 제외한 모든 계산 단계에 NPU 이벤트가 있었고 CPU 폴백은 0건이었습니다. CPU FP32 기준 대비 출력의 최대 상대 L2 오차는 MiniLM 0.01213, Julia-1 0.00810입니다.

별도로 독립 검증 API에 `pointwise`를 적용했습니다. 출력이 두 개인 BF16 예제에서 CPU 기준과 오차 0으로 일치했고, fxbX 0.9.4에서 6번 재생했습니다. 관련 회귀 테스트 141개가 통과했습니다.

다음 시험은 각 모델의 실제 dtype과 shape을 사용하고, 값은 고정 시드로 합성한 부분 그래프입니다. 각각 실행 계획 2단계가 1단계로 줄었고, CPU 기준 및 융합 전후 출력이 시험한 입력에서 비트 단위로 일치했습니다. CPU 폴백은 0건이었습니다.

| 부분 그래프 | 산술 | 추론 중앙값 | 시간 감소 |
| --- | --- | ---: | ---: |
| MiniLM | BF16 `add → add` | 0.637 → 0.609 ms | 4.3% |
| RF-DETR-Seg | BF16 `mul → add` | 0.594 → 0.563 ms | 5.3% |
| Depth Anything V2 Small | BF16 4차원 `add → add` | 0.791 → 0.765 ms | 3.3% |
| Qwen-Image-2.1 prefill | FP32 `mul → add` | 1.035 → 1.009 ms | 2.6% |

Depth Anything의 4차원 산술은 처음에 컴파일러의 prelower → postlower에서 120초 상한에 걸렸습니다. 내부를 펼친 뒤에는 같은 외부 계약으로 컴파일과 실행이 끝났습니다. Julia-1·Laya·FLUX3 text의 `linear → add` 재현 입력은 120초 상한 내에 융합 컴파일이 끝나지 않았습니다. YOLO11·SAM 3.1·MiniMax H3-Image는 이번 실측에 포함되지 않았습니다. 이 자료로 전체 이미지 생성·영상 추적의 시간 단축을 추정할 수는 없습니다.

[수치·타이밍 원본](validation/aten-region-fusion-20261124.json)에 모델과 재현 입력의 측정값을 보관했습니다. 부분 그래프를 다시 실행하려면 이 JSON의 `shape_reproducers` 아래 각 `region`을 이름과 함께 별도 JSON에 저장하고 아래 도구에 전달합니다.

```bash
PYTHONPATH=. python tests/hardware/compare_aten_regions.py cases.json results \
  --artifact-root "$HOME/.local/share/tclmachine/artifacts"
```

## 실제 모델의 세 연산 검증

FLUX.3 Klein의 32개 텍스트 MLP를 단일 TCL 묶음으로 바꾸고 같은 원본 가중치와 두 프롬프트로 512×512 이미지 생성을 6쌍 교대 실행했습니다. 원시 `furiosa-tcc`의 180초 기준과 600초 재시험은 스케줄 결정 중 종료됐습니다. 공개 SDK의 `TclModule` 경로는 동일 3차원 ABI의 Runnable을 생성했습니다. 전체 비교 범위는 텍스트 인코더, 디노이저 16스텝, VAE이며 토큰화·로드·PNG 저장은 제외했습니다.

| 범위 | 원본 P50 | 융합 P50 |
| --- | ---: | ---: |
| 텍스트 인코더 | 124.357ms | 122.845ms |
| 전체 이미지 생성 | 9,842.009ms | 9,841.572ms |

텍스트 단계의 호출은 4,274→4,210회, 전체 NPU Task는 93,462→93,334개였고 CPU 폴백은 양쪽 모두 0건이었습니다. 첫 MLP에서 기준과 최대 0.001953125 차이로 허용오차를 통과했으나, 32곳을 적용한 두 최종 VAE 출력에서 기존 NPU 대비 상대 L2가 4.280%와 4.718%였습니다. `0.02 + 0.02×|기준|` 밖 원소는 각각 15,828/786,432개와 44,946/786,432개였습니다. 전체 지연 차이는 0.437ms로 측정 변동 안에 있었으며 이 모델의 적용은 보류했습니다. [전체 A/B 수치](validation/aten-gated-linear-20261124/flux3-image-ab.json) · [단일 FXBX 재생](validation/aten-gated-linear-20261124/flux3-embedded-package.json)

Qwen3-Embedding-0.6B의 첫 MLP에서는 원본 체크포인트와 실제 두 8토큰 입력을 사용했습니다. FuryNo5가 생성한 TCL을 공개 SDK로 13.06초에 컴파일했고, 상주 상태에서 세 호출과 단일 TCL을 교대로 실행한 P50은 **0.1667 → 0.1014ms**였습니다. 출력 모두 허용오차 안에 있었고 CPU 최대 절대오차는 0.0009765625였습니다. [첫 MLP 수치와 추적](validation/aten-gated-linear-20261124/qwen3-embedding-region-19.json) · [컴파일 기록](validation/aten-gated-linear-20261124/qwen3-compile-19.json)

같은 원본의 28개 층 전체를 36쌍 실행한 진단 비교에서는 CPU 토큰 입력부터 CPU 출력까지 P50이 **79.244 → 77.072ms**로 2.74% 줄었습니다. 양쪽은 같은 SDK 기반 구현을 쓰고 후보의 28곳만 융합했습니다. 단일 EDF 기본 빌드는 일부 연산의 컴파일 중 막혀 이 비교는 SDK 실행 계획 재생으로 진행했습니다. 확인된 NPU Task는 4,106→3,994개이고 CPU 폴백은 0건입니다. CPU 기준과의 허용오차 초과 수는 두 입력 각각 기준 2,980/3,097개, 융합 2,913/3,127개였으며 입력별 전체 원소는 8,192개입니다. 양쪽 모두 전체 수치 검증을 통과하지 못해 모델 적용은 보류했습니다. [28층 전체 비교와 추적](validation/aten-gated-linear-20261124/qwen3-embedding-full-19.json)

5번의 합성 BF16 작은 모델에서 정상 `build_verified_model` 진입점으로 생성한 FXBX도 별도 프로세스에서 확인했습니다. 원래 EDF와 병합 Runnable의 출력이 모두 CPU 오차 기준을 통과했고 총 4회 재생에서 매회 병합 NPU Task 2개와 CPU 폴백 0건을 확인했습니다. 소비자에서 FuryNo5 import와 재컴파일은 0건이었습니다. [독립 재생 기록](validation/aten-gated-linear-20261124/verified-producer-smoke-5.json)

별도 분할 검증에서는 FLUX.3 Klein의 MLP 규격과 합성 BF16 입력으로 출력 채널 9,728개를 1,216개씩 8개 타일로 나눴습니다. CPU에서 출력 2,334,720개와 원래 형상·stride가 일치했습니다. 작은 합성 토큰 분할과 출력 채널 분할 FXBX는 각각 9개와 7개 실행 단계가 모두 NPU에서 확인됐고 출력이 CPU와 비트 단위로 일치했습니다. CPU 폴백은 0건이었습니다. 실제 크기의 BF16 단일 타일 TCC 시험 두 건은 72초 안에 완료되지 않았습니다. [분할 검증 기록](validation/aten-gated-linear-20261124/bf16-preemptive-split-5.json)

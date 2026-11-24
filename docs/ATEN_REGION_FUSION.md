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
| `pointwise` | BF16·FP32의 같은 shape 점별 산술 `add`, `sub`, `mul`, `relu`만 조합합니다. 4차원 dense 산술은 외부 shape과 stride를 유지하며 내부를 1차원으로 펼칩니다. |
| `partial` | 점별 산술에 더해 BF16 `linear`, `mm`, `bmm`와 연결된 묶음도 시도합니다. |
| `whole` | 기존 기본값입니다. 자격 조건에 맞는 작은 전체 그래프를 융합합니다. |
| `off` | 이 TCL 융합을 끕니다. 같은 입력과 SDK로 비교할 때 사용합니다. |

부분 융합은 한 묶음에 최대 8개 연산과 16개 입출력 텐서, 논리적 중간 텐서 합계 64 MiB를 허용합니다. 모델 출력과 외부 소비자, 별칭, 레이아웃, 모듈 경계를 확인합니다. 연산마다 원래 dtype으로 쓰는 경계를 TCL에 유지합니다. 일반 브로드캐스팅, 동적 shape, 비연속 뷰, 상태 갱신, 별도 상주 실행 조각은 기존 경로로 처리합니다.

후보는 최대 512개까지 검사합니다. 같은 레시피를 여러 번 쓰는 경우 제거 가능한 실행 단계 수를 합산해 순위를 매깁니다. `region_compile_limit`으로 추가 컴파일을 시도할 서로 다른 레시피 수를 정합니다. 기본값은 8이며 허용 범위는 1–32입니다. 컴파일러가 후보를 거부하거나 기존 컴파일 상한에 걸리면 해당 묶음의 원래 커널을 사용합니다. 캐시 무결성 오류는 빌드를 실패시킵니다. 한도를 바꿔 실패한 계약을 다시 조사하려면 `FURYNO5_RETRY_REJECTED=1`을 설정할 수 있습니다.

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

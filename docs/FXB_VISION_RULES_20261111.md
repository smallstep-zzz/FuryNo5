# 이미지 모델의 FXB 생성 규칙 검증

서버 5의 Furiosa SDK 2026.4.0, fusion 8, Single mesh에서 같은 캐시 체크포인트와 BF16 입력으로 비교했다. CPU 수치 기준 계산은 장치 실행의 프로파일 구간 밖에서 수행했다.

| 모델 | 고정 입력 | 기존 차단 | 수정 후 사전 검사 |
|---|---|---|---|
| DeiT tiny | `[1,3,224,224]` | 63개, 첫 `conv2d` | 0개, 683단계·고유 커널 33개가 컴파일 후보 |
| ResNet-18 | `[1,3,224,224]` | 62개, 첫 `conv2d` | 0개, 349단계·고유 커널 68개가 컴파일 후보 |
| SegFormer-B0 | `[1,3,64,64]` | 최종 logits `conv2d_19`의 channels-last stride | 명시적 출력 packing으로 바인딩 통과. 후속 사전 검사 차단은 resize 4개, SDPA 2개, BatchNorm과 tuple 출력 2개 |

사전 검사와 파일 생성, 공식 reader 통과, NPU 실행, 수치 비교를 별도 단계로 기록한다. DeiT의 기본 SDPA 그래프를 시험했다. 저장된 SDK `.runnable`은 공개 EDF 로더에서 역직렬화가 거부됐다. FXB 빌드는 공식 EDF를 새로 생성하는 경로를 사용한다.

DeiT와 ResNet-18 전체 FXB 빌드를 서버 5에 별도 작업으로 시작했다. DeiT는 공식 컴파일러의 prelower→postlower 단계에서 Linear, FP32 attention contraction, softmax 및 layout 커널에 CPU 시간을 사용했다. 이 단계의 결과를 전체 FXB 생성이나 장치 실행으로 집계하지 않는다. 최신 상태는 `rev3-run/deit/result.json`과 `rev4-run/resnet/result.json`에서 확인한다.

## 규칙 선택과 ABI

- Conv2d는 양의 정적 NCHW shape와 BF16을 기준으로 입력·가중치·출력 stride를 대조한다. 겹치지 않는 패치는 reshape와 순열을 선택한다. 일반 stride·padding은 범위가 검증된 spatial gather와 BF16 contraction을 선택한다. Depthwise는 채널당 필터 하나의 계약을 사용한다. FP32, 일반 그룹 합성곱, dilation에는 별도 검증이 필요하다.
- 작은 padded Conv2d에서 바뀐 유한 입력 3건은 CPU와 비트 단위로 일치했다. 별도의 NaN 시험에서는 영 가중치에 해당하는 출력 1개가 달랐다. 기존 BF16 DPE Linear에서도 `0 × NaN` 차이가 재현됐다. 새 Conv2d의 수치 근거는 유한 BF16에 한정한다.
- DeiT의 실제 패치 임베딩을 원본 체크포인트 가중치로 별도 FXB로 만들었다. BF16 `[1,3,224,224]` → `[1,192,14,14]`, 변경 입력 3회, CPU 기준 최대 절대 오차 0.00390625, CPU route 0개였다. EDF를 재사용한 패키징 포함 빌드는 6.21초였다. 산출물과 trace 요약은 아래 서버 디렉터리의 `deit-patch-verified/`에 있다.
- SegFormer에서 추출한 dense BF16 depthwise `[1,1024,2,2]`, K3/S1/P1/D1, groups1024는 새 적재 2회와 변경 입력 4회에서 비트 차이 0개, NPU Task 8개, CPU route 0개였다. 이 시험의 입력은 packing 후 계약이다.
- MaxPool2d는 현재 BF16 K3/S2/P1/D1 floor 모드의 정적 NCHW 계약을 처리한다. 작은 `[1,4,16,16]`에서 2회 적재와 변경 입력 12회를 수행했다. 부호 있는 0, 무한대, subnormal을 포함한 non-NaN 값의 비트 차이 0개, NaN 위치 일치, NPU Task 24개, CPU route 0개였다. 실제 ResNet stem `[1,64,112,112]` 컴파일은 별도 기록으로 구분한다.
- 동일 배치 rank-4 SDPA에서 요청·가중치·버퍼 값에 의존하지 않는 항상 참인 bool mask는 제거할 수 있다. score 및 weighted sum은 FP32로 계산한다. 원본 출력 stride를 재현할 수 있는 경우에만 분해를 적용한다. 작은 FP32 safe softmax의 all-`-inf`, NaN, 혼합 행은 CPU 기준과 일치했고 공식 NPU Task가 관측됐다.
- BF16 SDPA `[1,2,8,8]` FXB는 변경 입력 3개로 두 번 새로 적재했다. 두 적재 모두 실행 계획 12단계의 공식 NPU Task가 확인됐고 CPU route는 0개였다. 원래 Torch SDPA 대비 최대 절대 오차는 0.015625, 모든 출력이 사전에 지정한 `atol=0.004, rtol=0.008` 범위였다.
- `output_layout='contiguous'`는 명시적으로 선택한 상태 없는 내보내기에서만 rank-4 channels-last BF16/FP32 출력을 조밀하게 만든다. 원래 stride와 결과 stride가 JSON에 기록된다. SegFormer 시험에서 logits stride는 `[38400,1,2400,150]`에서 `[38400,256,16,1]`로 바뀌었다. 독립 BF16 layout FXB에서 공식 reader 두 개, 새 적재 2회, 변경 입력 6회, 비트 차이 0개, NPU Task 12개, CPU route 0개를 확인했다.
- Int32와 BF16/FP32를 함께 쓰는 nonscalar add/sub/mul은 연산 전에 PyTorch와 같은 dtype으로 변환한다. 내부 transpose나 slice는 닫힌 layout 규칙으로 packing할 수 있는 경우에만 조밀한 입력으로 바뀐다. 외부 ABI에 노출되는 stride와 alias 경계는 검사한다.
- BF16+int32 rank-5 브로드캐스트 덧셈과 FP32−int32 전치 입력 뺄셈의 FXB를 생성했다. 5회씩 변경 입력으로 실행해 오차 0, 계획 전체의 NPU Task 및 CPU route 0개를 확인했다. 단일 원소 int32는 Torch의 scalar 처리 경로와 구분한다.

## 다시 실행

서버에서 matching fxbX 소스를 `PYTHONPATH`에 지정한다. 사용자 출력이 조밀한 모델에는 기본 `output_layout='preserve'`를 사용한다.

```python
from tclmachine import export_model

report = export_model(
    model, example_inputs, "candidate.fxb",
    output_layout="contiguous",
    preflight_only=True,
)
```

사전 검사 후에는 새 출력 경로에서 `preflight_only`를 빼고 기존 EDF 디렉터리를 `artifact_root`로 제공한다. 장시간 작업은 `python -m tplmachine.research.jobs start`로 맡기고 `jobs wait`로 종료를 받는다.

서버 5 증거는 `/root/.cache/hf-librarian/vision-fxb-20261111-SRT9Ay/`와 `/root/fxbx_tclmachine_test/segformer-output-policy-20261111-01/`에 있다. 이 작업은 Qwen의 `cumsum`과 LFM2·Whisper의 수치 문제를 별도 항목으로 유지한다.

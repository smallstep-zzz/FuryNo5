# 원래 의미를 유지할 상위 연산

ATen 분해는 하나의 원래 연산을 여러 작은 연산으로 나눈다. 원래 의미를 알면
RNGD의 Contraction Engine(BF16·FP8·INT 수축)과 한 번의 정규화·활성화로
처리할 수 있어 최적화 방향을 잡기 쉽다. 이 문서는 어떤 연산을 원본 그대로
받을지와 그 근거를 정리한다. NPU 실행 근거가 없는 항목은 기본값으로 켜지 않는다.

## 경로별 현재 상태

| 경로 | 그래프 | 상위 연산 |
| --- | --- | --- |
| TCL 규칙 경로 (`execution_plan.export_model`) | `torch.export` 결과에 빈 분해 테이블 | `linear`, `conv2d`, `scaled_dot_product_attention`, `gelu`, `softmax`, `upsample`이 이미 원본으로 들어온다. `layer_norm`은 `normalize_layer_norm`이 공개 분해로 푼다. |
| 공식 SDK 직접·분할 경로 (`direct_runtime`, `partition_runtime`) | `inference_decompositions()` = 기본 분해 + `layer_norm`·`gelu`·`softmax`·`addmm` 분해 | 원래 의미가 대부분 사라진다. |

직접 경로의 분해에는 이유가 있다. 공식 SDK importer는 `native_layer_norm`을
거부했고(`SAM31_CAPTURE_20261112.md`, `STAGES8_11.md`), bias가 있는 BF16
`addmm`도 지원하지 않았다(`CHECKPOINT_RESULT_2026_11_07.md`). 그래서 원본 유지는
`preserve_ops`로 명시할 때만 적용한다.

## 빈도와 우선순위

설정만으로 만든 무작위 가중치 모델 26개(HF 20개: BERT, RoBERTa, GPT-2, Llama,
Qwen2, Qwen3, Gemma, T5 encoder, ViT, DeiT, DINOv2, CLIP·SigLIP vision, ConvNeXt,
ResNet, Swin, MobileViT, SegFormer, DPT, Whisper encoder / torchvision 6개: ResNet50,
MobileNetV3, EfficientNet-B0, ConvNeXt-T, RegNetY, DeepLabV3)를 `torch.export`로
캡처해 셌다. 층 수를 줄였으므로 호출 수는 상대 비교용이다.

| 우선 | 연산 | 사용 모델 | 호출 | 직접 경로에서 바뀌는 형태 | 원본으로 받을 때 이점 |
| ---: | --- | ---: | ---: | --- | --- |
| 1 | `linear` | 23/26 | 328 | 전치 + `mm` + bias 덧셈 | 수축 한 번에 bias 결합 |
| 2 | `scaled_dot_product_attention` | 17/26 | 36 | `bmm` + `exp` + `sum` + 나눗셈 | attention 단위로 타일링·softmax 결합 |
| 3 | `layer_norm` | 15/26 | 131 | `sum` + `rsqrt` 등 | 통계와 정규화를 한 번에 |
| 4 | RMSNorm (모델 코드가 풀어 씀) | 5/26 | 층당 2 | 애초에 `pow`·`mean`·`add`·`rsqrt`·`mul` | 위와 같음. `recover_rms_norm`으로 복원 |
| 5 | `gelu` | 13/26 | 51 | `erf` 근사 연산들 | 활성화 한 번 |
| 6 | `conv2d` | 16/26 | 454 | `convolution`으로 유지됨 | 이미 유지 |
| 7 | `batch_norm`(추론) | 7/26 | 290 | 직접 경로가 affine으로 접음 | 현재 처리가 적절 |
| 8 | `silu` | 5/26 | 89 | `sigmoid` × x | 활성화 한 번 |
| 9 | `softmax` | 2/26 | 10 | 분해 | attention 밖의 softmax |
| 10 | `upsample_bilinear2d` | 2/26 | 6 | 유지됨 | 이미 유지 |

이 표본에는 확산 모델이 없어 `group_norm` 빈도가 0이다. UNet·VAE를 포팅할 때는
`group_norm`이 상위 우선순위가 된다. 한 연산으로 오지 않는 다른 모델 코드 패턴으로는
rotary embedding(Llama 계열 4/26, coarse 경로의 `coarse_rotary.py`)과 SiLU gated MLP
(영역 융합 `partial`의 `linear → mul → linear`)가 있다.

## 사용법

```python
from tplmachine.direct_runtime import prepare_model

prepared = prepare_model(model, inputs, artifact_root=root,
                         preserve_ops=['aten.scaled_dot_product_attention.default',
                                       'aten.rms_norm.default'])
```

- 이름은 `tplmachine.semantic_ops.CANDIDATES`의 키만 받는다. 모르는 이름은 오류다.
- `aten.rms_norm.default`를 넣으면 분해 전에 `recover_rms_norm`을 실행한다.
  `h * rsqrt(mean(h**2, -1, keepdim=True) + eps)` 형태의 FP32 핵심 부분만
  `aten.rms_norm`으로 바꾸며, 결과는 비트 단위로 같다. 앞뒤의 형 변환과
  weight 곱은 반올림 위치가 바뀌지 않도록 그대로 둔다. Llama·Qwen2·Gemma는
  층마다 2개와 마지막 1개, Qwen3는 q/k norm까지 복원되고, T5처럼 FP32 통계를 원래
  BF16 입력에 곱하는 형태는 복원하지 않는다.
- 원본 유지 목록은 컴파일 캐시 키에 들어간다. 목록이 비어 있으면 기존 캐시 키와 같다.

## 기본값으로 켜기 전 확인할 것

각 연산을 서버에서 작은 모델로 켜고 다음을 확인한 뒤 기본값 여부를 정한다.

1. 공식 importer와 컴파일 통과 여부(EDF 생성까지)
2. CPU 기준 대비 수치(같은 dtype 계약)
3. 공식 trace의 NPU Task 확인과 CPU route 0건
4. 분해한 경우와 교차 반복한 지연 비교

`native_layer_norm`과 bias 있는 BF16 `addmm`은 과거 거부 기록이 있으므로 SDK
버전이 바뀐 경우에만 다시 확인한다.

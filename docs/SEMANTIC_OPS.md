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

## 퓨리오사 공식 TCL 커널로 연결

SDK의 `furiosa-kernels`는 퓨리오사가 직접 작성한 TCL 커널 모음이다(attention,
RMSNorm, Linear, MLP, convolution, softmax 등). 원본 연산을 유지하는 것에서 한 걸음
더 나가, 조건이 맞는 노드를 이 공식 커널 호출로 바꾼다. FuryNo5는 이 연산의 TCL을
새로 쓰지 않는다. 치환은 coarse 경로와 같은 방식이다: 노드를 `TclModule` 호출로
바꾸고 다시 export한다.

| family | ATen 원본 | 공식 커널 | 조건 |
| --- | --- | --- | --- |
| `sdpa` | `scaled_dot_product_attention` | `furiosa.tcl.examples.attention.attention_kernel` | BF16 `[B,H,S,D]`, dropout 0, GQA 아님, mask 없음·bool `[B 또는 1,1,Sq,Sk]`·`is_causal`(Sq=Sk) |
| `swiglu_mlp` | `linear`→`silu`, `linear`, `mul`, `linear` (bias 없음) | `furiosa.kernels.common.naive.dense_mlp_bf16.dense_mlp_bf16_naive` | BF16, 입력 `[T,D]` 또는 `[B,S,D]` |
| `layer_norm` | `layer_norm`(마지막 축) | `furiosa.kernels.common.layer_norm.layer_norm_{2,3}d_bf16_last_naive` | BF16, weight·bias 있음, 2·3차원 |

```python
prepared = prepare_model(model, inputs, artifact_root=root,
                         official_kernels=['sdpa', 'swiglu_mlp', 'layer_norm'])
```

설정만으로 만든 HF 모델(BF16)에서 연결된 수는 다음과 같다.

| 모델 | 연결 | 남은 이유 |
| --- | --- | --- |
| BERT, ViT, DINOv2, Whisper encoder | layer_norm 5, sdpa 2 | 없음 |
| CLIP·SigLIP vision | layer_norm 6, sdpa 2 | 없음 |
| SegFormer | layer_norm 19, sdpa 4 | 없음 |
| Llama, Qwen3 | swiglu_mlp 2 | attention이 GQA |
| Gemma | 없음 | GQA, MLP가 tanh-GELU(GeGLU) |

로컬 테스트는 공식 커널 자리에 같은 인자 순서의 PyTorch 참조 구현을 넣고, 치환한
그래프의 출력이 원본과 오차 0으로 같은지 확인한다. 이는 인자 순서·mask 변환·reshape
같은 연결만 검증한다. 실제 공식 커널은 PyTorch와 계산 방식이 다르다(LayerNorm의
`E[x²]−E[x]²`, MLP 투영 사이의 BF16 반올림, `erf`·`exp` 근사). 그래서 NPU에서
family별 수치 기준을 통과해야 기본값이 된다. 아직 SDK가 있는 서버에서 `Kernel.from_edsl`과
`TclModule` 호출을 실행해 보지 않았다.

다음 후보는 공식 블록이 이미 있는 것들이다: `linear`+bias(+GELU/SiLU) →
`contract.einsum_dpe_bias(_gelu/_silu)`, RMSNorm → `rms_norm.rms_norm_bf16_naive`,
grouped `conv2d` → `convolution.grouped_conv2d`. 이들은 `@tcl.tensor_operation`이라
감싸는 `@tcl.kernel`을 FuryNo5가 써야 하므로 서버에서 바로 확인하며 추가한다. GQA는
키·값 복제 비용을 측정한 뒤 다룬다.

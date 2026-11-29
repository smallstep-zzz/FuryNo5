# FuryCharm — Semantic Pattern Registry

FuryCharm은 ATen으로 잘게 쪼개진 그래프에서 원래 의미 연산을 되찾고, 그 연산마다 RNGD에 더 맞는 구현 후보
(공식 TCL 커널, 원본 ATen 유지, 그래프 재작성, 기존 FuryNo5 규칙)를 만들어 선택하는 계층이다.
구성 요소: Semantic IR(`semantic_ir.py`), 패턴(`semantic_patterns.py`), 공식 커널 연결(`official_kernels.py`),
그래프 재작성(`semantic_rewrites.py`), 보존 연산(`semantic_ops.py`). 코드에서는 `tplmachine.furycharm`으로 모아 부른다.

**선택 원칙:** 퓨리오사 공식 지원 여부에 묶이지 않는다. 공식 커널, SDK 전체 그래프 분해, FuryNo5 자체 TCL
(`tcl_region` 등)을 같은 입력·같은 기준(수치 게이트 통과 후 첫 호출·워밍업 제외 지연)으로 측정하고 가장 좋은 쪽을 고른다.
측정 없이 "공식이니까" 또는 "융합이니까" 기본값으로 올리지 않는다.

ATen 그래프는 원래 함수 하나를 여러 작은 연산으로 나눈다. FuryNo5는 이 조각을
원래 의미 연산으로 다시 묶은 뒤, RNGD에서 어떤 구현이 유리한지 후보를 만든다.
인식했다고 무조건 하나의 커널로 합치지 않는다.

## 구조

| 요소 | 파일 | 내용 |
| --- | --- | --- |
| `Pattern` | `tplmachine/semantic_ir.py` | ID, 이름, 단계, 분류, 복원할 의미 연산, 매처, 하위 구현 후보, 허용오차, 상태 보유 여부, 우선순위 |
| `Lowering` | 같음 | `official_kernel`·`preserve_aten`·`graph_rewrite`·`furyno5_tcl`·`decompose`·`pending` 중 하나와 적용 조건 검사 |
| 매처 | `tplmachine/semantic_patterns.py` | 연결 관계·단일 사용·shape·dtype·축을 함께 검사. 그래프는 읽기만 한다 |
| `recognize` | `semantic_ir.py` | Semantic IR(어떤 ATen 노드들이 어떤 의미 연산인지)을 만든다. 큰 블록이 먼저 노드를 차지해 겹치지 않는다 |
| `plan` | 같음 | 의미 연산마다 각 후보의 적용 여부와 이유 |
| `selections` | 같음 | 지금 적용할 수 있는 후보를 `prepare_model`의 `official_kernels`·`preserve_ops`·`rewrites`로 변환 (재작성은 적용 가능한 것을 모두, 나머지는 노드당 첫 후보) |

export가 붙이는 `aten._assert_tensor_metadata`는 값을 쓰지 않으므로 단일 사용 판정에서 뺀다.

```python
from tplmachine.semantic_ir import recognize, selections
from tplmachine.direct_runtime import prepare_model

ir = recognize(model, inputs)          # 그래프는 바뀌지 않는다
report = ir.report()                   # JSON: 노드별 의미 연산, 속성, 후보와 이유
prepared = prepare_model(model, inputs, artifact_root=root, **selections(ir))
```

## 등록된 패턴

`구현 후보`의 굵은 항목은 지금 바로 적용할 수 있는 경로다. `pending`은 인식만 하고
하위 구현은 아직 없다.

### 1단계 — 공통 연산

| ID | 의미 연산 | 인식하는 형태 | 구현 후보 |
| --- | --- | --- | --- |
| `linear.bias` | GEMM+Bias | `linear`/`addmm` + 1D bias | pending `einsum_dpe_bias`, **preserve `linear`**(FP32), FuryNo5 linear |
| `linear.activation` | Fused Linear | linear → GELU/SiLU/ReLU/… 단일 사용 | 위와 같음 |
| `norm.layer` | LayerNorm | `aten.layer_norm`, 모델이 풀어 쓴 mean·sub·pow/var·rsqrt·mul(·w·b) | **공식 `layer_norm`**(BF16 2·3D), preserve(검증 필요), 분해 |
| `norm.rms` | RMSNorm | `aten.rms_norm`, pow·mean·add·rsqrt·mul(·cast·w) | **preserve `rms_norm`**(FP32 통계를 같은 텐서에 곱할 때만), pending 공식 블록 |
| `norm.residual_layer` / `norm.residual_rms` | AddNorm / AddRMSNorm | add → (cast) → norm | pending 융합 + 해당 norm의 후보 |
| `softmax` | Stable Softmax | `softmax`, exp(x−amax)/sum | FuryNo5 softmax, preserve |
| `activation` | Activation | GELU/SiLU/… 와 x·sigmoid(x) | FuryNo5 규칙 |
| `mlp.swiglu` | SwiGLU | down(silu(gate(x))·up(x)), split 형태 | **공식 `swiglu_mlp`**(bias 없음, BF16), FuryNo5 MLP 영역 융합 |
| `mlp.geglu` | GeGLU | 같은 구조 + GELU | pending |
| `layout.cast_roundtrip` | 캐스트 제거 | BF16→FP32→BF16 사이 연산 없음(정확히 항등) | **재작성 `cast_roundtrip`** |
| `layout.chain` | Layout 전파 | 단일 사용 view/reshape/transpose/permute/contiguous 2개 이상 | FuryNo5 `collapse_dense_view_chains` |

### 2단계 — 모델 핵심 구조

| ID | 의미 연산 | 인식하는 형태 | 구현 후보 |
| --- | --- | --- | --- |
| `attention` | Attention | `scaled_dot_product_attention`, matmul→(scale)→(mask)→softmax→(dropout)→matmul | **공식 `sdpa`**(MHA, BF16), **preserve SDPA**, FuryNo5 `static_sdpa`, **재작성 `gqa_kv`**(HF `repeat_kv`의 K/V 복사 제거 → `enable_gqa=True`), 분해 |
| | | 속성: `kind`(MHA/GQA/MQA, HF `repeat_kv`·`repeat_interleave` 추적), `causal`(is_causal 또는 tril/triu mask), `masked`, `scale` | |
| `attention.rope` | RoPE | x·cos + rotate_half(x)·sin | FuryNo5 `coarse_rotary`, pending `mrope` |
| `attention.qkv_projection` | QKV Projection | 같은 입력의 세 linear → 한 attention의 q·k·v(view·RoPE·q/k norm 경유), 한 linear의 split(fused) | **재작성 `qkv_fusion`**(세 가중치를 하나로 합친 linear + split) |
| `vision.conv_bn_act` | ConvBNAct | conv → (BN) → 활성화(x·sigmoid 포함) | FuryNo5 `coarse_convolution`, pending `grouped_conv2d` |
| `vision.depthwise_separable` | DW 분리 합성곱 | groups=C conv → (BN·act) → 1×1 conv | FuryNo5 규칙 |
| `vision.sppf` | SPP/SPPF | 연쇄 또는 병렬 max pool → cat | FuryNo5 규칙 |
| `vision.fpn_merge` | FPN | upsample → add/cat | FuryNo5 규칙 |
| `vision.pixel_shuffle` | PixelShuffle | `pixel_shuffle`/`unshuffle` | FuryNo5 규칙 |
| `vision.msdeform_attn` | MSDeformAttn | grid_sample 여러 개 → stack/view → ×가중치 → sum | FuryNo5 `spatial_sampling`, pending |

### 3단계 — 특수 구조와 메모리

| ID | 의미 연산 | 비고 |
| --- | --- | --- |
| `vision.grid_sample` | GridSample | MSDeformAttn에 속하지 않은 것 |
| `vision.roi_align` | ROIAlign/RoIPool | torchvision 연산 |
| `memory.gather_reduce` | GatherReduce | gather/index_select/index → (×) → sum |
| `llm.embedding` | Embedding | 출력 linear와 가중치를 공유하면 `tied_output` |
| `llm.kv_cache_update` | KV Cache Append | **상태 보유**: 실행 계획의 상태 ABI가 필요 |
| `llm.moe_routing` | Expert Routing | topk ↔ softmax |

아직 매처가 없는 항목(목록 순서): Sliding Window·Differential Attention, Batched/Reduced/
Transposed GEMM, LoRA, Quantized GEMM, Slice+Concat·Expand+MatMul·Padding+Conv·Mask 생성,
Detection Decode·Anchor·NMS, MoE Expert/Combine, KV Cache Read, Quantize/Dequantize·INT4 Unpack,
Logits·Sampling·Speculative. 레지스트리에 `register(Pattern(...))`로 추가한다.

## 그래프 재작성 (`tplmachine/semantic_rewrites.py`)

`graph_rewrite` 후보는 `prepare_model(..., rewrites=[...])`·`partition_runtime.prepare(..., rewrites=[...])`가
export 직후(분해 전)에 적용한다. 레지스트리의 매처로 위치를 찾고, 조건이 맞을 때만 바꾼다.
기본값은 비어 있다. 정책 캐시 키와 파티션 identity에는 비어 있지 않을 때만 들어간다.

| 이름 | 하는 일 | CPU 검증 |
| --- | --- | --- |
| `cast_roundtrip` | BF16→FP32→BF16(사이에 연산 없음) 제거 | 비트 단위 동일 |
| `qkv_fusion` | 같은 입력의 q/k/v linear 셋 → 가중치(·bias)를 합친 linear 하나 + split. 원래 가중치는 신호·state dict에서 지운다 | 단순 모델 1e-6, 실제 Llama(층 2, GQA) 최대 오차 1.5e-7, `run_decompositions` 후에도 유지 |
| `gqa_kv` | `unsqueeze(2)→expand→reshape`(HF `repeat_kv`) 제거, SDPA를 `enable_gqa=True`로 호출 | 위와 같음 |

CPU에서 확인한 것은 수치 동일성과 그래프 유효성뿐이다. RNGD에서 더 빠른지는 NPU가 필요하다.
특히 `gqa_kv`는 SDK가 `enable_gqa`를 어떻게 컴파일하는지, `qkv_fusion`은 합친 contraction이
기존보다 나은지 측정해야 한다. 그때까지 기본값으로 켜지 않는다.

## 실제 모델 인식 결과

설정만으로 만든 무작위 가중치 모델(BF16, torch 2.10, 층 2개 수준)이다. 괄호는 의미
연산으로 덮인 ATen 연산 수 / 전체 연산 수.

| 모델 | 인식 | 지금 적용 가능한 선택 |
| --- | --- | --- |
| Llama (126/188) | GQA attention 2, QKV 2, RoPE 4, SwiGLU 2, AddRMSNorm 4, RMSNorm 1 | 공식 `swiglu_mlp`, 재작성 `qkv_fusion`·`gqa_kv` (preserve는 SDK가 거부) |
| Qwen3 (146/228) | 위 + q/k RMSNorm | 같음 |
| Gemma (121/201) | GQA, RoPE, GeGLU 2, AddRMSNorm 4 | preserve `rms_norm`·SDPA |
| BERT·ViT·DINOv2 | MHA 2, QKV 2, AddNorm 4~5, Linear+Act, Linear+Bias | 공식 `sdpa`·`layer_norm` |
| GPT-2 | fused QKV 2(Conv1D split), MHA 2, AddNorm 4 | 공식 `sdpa`·`layer_norm` |
| ResNet (45/51) | ConvBNAct 16 | — |
| MobileViT (346/380) | 직접 작성한 MHA 9, ConvBNAct 18, DW 분리 7, AddNorm 18 | 공식 `layer_norm` |
| RT-DETR (218/655) | MSDeformAttn 1(grid_sample 3), ConvBNAct 42, AddNorm 5 | — |

## NPU 검증 (2026-11-29, RNGD 서버 1, SDK 2026.4.0, BF16)

`tests/hardware/validate_semantic_candidates.py MODEL VARIANT`로 후보를 켜고, 그래프 전체를 SDK 컴파일
한 번에 넘겨 CPU 기준과 비교했다(첫 호출·워밍업 3회 제외, 300회, 새 프로세스). 모델은 작은 BF16
(LayerNorm+MHA+GELU MLP 2층 / Llama 1층, GQA 8:4, 길이 64) 이다.

| 후보 | 결과 |
| --- | --- |
| 공식 `layer_norm`·`sdpa` (encoder) | **통과.** 커널 6개(LN 4, SDPA 2)를 한 번의 `ft.compiler.compile`에 넣어 컴파일·실행. 상대 L2 오차 0.0028(기본 0.0021) |
| 공식 `swiglu_mlp` (단독 MLP) | 통과. 오차 0.00406(기본 0.00406). 지연은 0.359 vs 0.329ms로 느림 |
| 공식 `swiglu_mlp` (Llama 1층 전체) | **컴파일러 `memory explosion`.** 같은 그래프의 기본 경로는 컴파일됨 |
| 재작성 `qkv_fusion`+`gqa_kv` (Llama) | 통과, 출력 동일(오차 0.00084 그대로) |
| 재작성 `qkv_fusion` (encoder) | 통과, 오차 0.00209 |
| preserve `rms_norm` / preserve SDPA | **SDK 가져오기 실패**(`dfg_import/marker_ops`). 두 후보를 선택에서 제외했다 |
| 큰 모델(Llama 2층, 길이 128) 기본 경로 | `memory explosion` — 이 크기에서는 분할이 필요하다(후보와 무관) |

ABBA 반복 측정에서 지연 차이는 잡음(±8%) 안이다: encoder 기본 0.378~0.404ms vs 공식 0.411~0.413ms,
Llama 기본 0.304~0.318ms vs 재작성 0.308~0.332ms. 이 크기의 그래프는 호출 오버헤드(약 0.3ms)가
지배하므로, **정확성과 연결은 확인했지만 속도 이득은 입증하지 못했다.** 실제 모델 크기에서 측정해야 한다.

연결 중 고친 것: 라우팅된 모델에 `eval()` 호출(TclModule이 거부), SDPA 마스크 버퍼를 영속 버퍼로
(비영속은 바인딩 불가 상수), 공식 커널 그래프 상수(`._dfg_tensor`)를 런타임 인자에서 제외
(SDK가 컴파일에 내장). 아직 남은 것: `official_kernels`로 SDPA를 바꾸면 그 뒤의 `qkv_fusion`·`gqa_kv`는
어텐션을 찾지 못해 적용되지 않는다(재작성을 라우팅 앞으로 옮겨야 함).

## `tcl_region` Softmax·Norm (2026-11-29, 서버 1, SDK 2026.4.0, BF16)

`tcl_region.py`에 행 단위 연산(`row_sum`·`row_mean`·`softmax`·`layer_norm`·`rms_norm`, 마지막 축, FP32 계산)과
브로드캐스트(`[...,1]` 행 통계, `[W]` 벡터)·스칼라 pointwise(`add/sub/mul/div` + 상수, `neg`·`square`·`rsqrt`)를 넣었다.
플래너의 `softmax`·`rowwise_sum`·스칼라 pointwise 그룹은 `region_fusion='partial'|'pointwise'`에서만 region에 들어간다
(기본 `'whole'` 정책은 그대로). `tests/hardware/probe_region_rows.py`로 같은 연산을 SDK 전체 그래프 경로와 비교했다.

| 연산(shape) | `tcl_region` | SDK 직접 | `tcl_region` 상대 L2 |
| --- | ---: | ---: | ---: |
| Softmax [8,128,128] | 0.419ms | 0.380ms | 1.3e-7 |
| LayerNorm+affine [4,145,384] | 0.730ms | 0.706ms | 1.2e-5 |
| RMSNorm+weight [1,128,2048] | 0.673ms | 0.594ms | 4.8e-7 |
| 분해된 LayerNorm 7연산 [4,145,384] | 0.490ms | 0.448ms | 3.5e-3 |

네 경우 모두 NPU에서 컴파일·실행되고 수치가 맞는다. 단독 연산에서는 SDK 직접 경로가 3~13% 빠르다.
분해형은 연산마다 BF16으로 쓰므로 오차가 크다(복합 `layer_norm` 쪽이 정확하다). `tcl_region`의 쓸모는
FuryNo5 실행 계획(연산별 EDF) 안에서 단계 수를 줄이는 데 있고, 아래가 그 비교다.

### 실행 계획 안에서 (`region_fusion` off ↔ partial, `tests/hardware/compare_region_rows.py`)

같은 모델·입력·CPU 기준, off→partial→partial→off 순서, NPU trace 확인, CPU 폴백 0건.

| 모델 | 실행 단계 | NPU 태스크 | 지연 | 상대 L2(off / partial) |
| --- | ---: | ---: | ---: | --- |
| 어텐션 핵심 bmm→×0.125→softmax→bmm [8,145,64] | 4 → 1 | 8 → 2 | 0.779 → 0.706ms (1.10배), 재측정 0.715 → 0.659ms | 3.8e-5 / 6.1e-5 |
| LayerNorm(affine)+Linear [1,145,384] | 16 → 7 | 32 → 14 | 0.473 → 0.410ms (1.16배), 재측정 0.530 → 0.447ms | 1.26e-4 / 6.7e-5 |

어텐션은 네 연산이 TCL 하나(`bmm, mul, softmax, bmm`)로 묶였다. LayerNorm은 처음에 행 합계가 빠져 16 → 10단계였다.
원인은 두 가지였다: (1) 이 shape의 마지막 축 합계는 플래너가 `rowwise_sum`이 아닌 `reduction` 그룹으로 분류하고,
`_closed_region`이 `reduction`을 region 연산으로 바꾸지 않았다. (2) BF16 LayerNorm은 FP32 캐스트로 둘러싸여 있는데 region에
`cast`가 없어 사슬이 끊겼다. (`rowwise_sum` 그룹은 상주 조각이라 선택기가 계속 제외한다. 그 경로는 NPU 검증 전이다.) 고친 뒤 `sub, mul, row_sum, mul, add, rsqrt, mul, mul`(8연산)과 `row_sum, mul`, `cast, add`가 묶였다.
`cast, add, cast`와 `add, cast` 후보는 SDK 컴파일러가 거부해 원래 단계로 남는다. region이 FP32로 계산해 기준과의 오차가 오히려 줄었다. FuryNo5 실행 계획 경로에서는 region이
분명히 이득이지만, 같은 연산을 SDK 전체 그래프로 컴파일한 경로(위 표)와 어느 쪽이 빠른지는 모델 단위로 따로 재야 한다.

## 테스트 환경과 남은 검증

Mac(Apple Silicon)에서는 작업 폴더의 `envs/furyno5` conda 환경(Python 3.11, torch 2.10.0,
transformers 5.20.2, `furiosa-kernels` 2026.4.0)으로 실행한다. `furiosa-torch`는 Linux 전용이라
설치되지 않으므로, 이 환경에서 FuryNo5 기본 그룹의 5개 테스트는 원래부터 실패한다.

- 가능: 그래프 분석, 패턴 인식·계획, 공식 커널의 실제 shape 특수화와 TCL 생성
  (`furiosa.tcl.specialize_kernel`), 연결 검증(참조 구현 대입)
- 서버 필요: 공식 커널의 CPU 계산과 NPU 컴파일·실행(`furiosa-torch`), family별 수치 기준,
  성능 비교

NPU 서버가 돌아오면 패턴별로 작은 모델에서 선택된 후보를 켜고 원래 경로와 수치·trace·지연을
교차 비교한 뒤, 통과한 후보만 기본값으로 승격한다.

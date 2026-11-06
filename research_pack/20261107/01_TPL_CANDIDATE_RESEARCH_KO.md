# 유망한 TPL·커널 확보 조사서
조사 기준일: 2026-11-07
## 핵심 결론

우선 **Furiosa의 실제 타일링·GEMV·정규화·Gated MLP**를 기준 후보로 확보하고, **AWS NKI의 복합 MLP/QKV/decode와 Google Tokamax의 GLU·ragged GEMM**을 구현 전략의 공급원으로 사용한다. GPU 자료는 scalar/loop/memory/fusion 전략으로 옮기며 바이너리나 GPU 타일 상수를 RNGD에 그대로 적용하지 않는다.

이 조사에서 확보한 것은 **소스와 근거가 연결된 23개 후보군**이다. 완성된 RNGD 실행 파일 23개가 아니다. 해당 소스가 존재한다는 사실, 우리가 필요한 호출 경로까지 읽었다는 사실, 로컬 SDK에서 컴파일했다는 사실, 로컬 RNGD에서 정확하고 빠르다는 사실은 서로 다르다. 이번 작업에서 마지막 두 단계는 수행하지 않았다.

`TPL`은 이 문서에서 프로젝트가 사용하는 ‘실행 구현·템플릿·변환 전략’의 총칭이다. 공식 Furiosa TCL(Python), furiosa-opt Rust 커널, vISA, CUDA/Triton/NKI/Pallas는 서로 다른 언어·계층이다. 외부 코드를 모두 TPL이라 부르더라도 동일 compiler로 실행되는 것으로 취급하지 않는다.

## 1. 이번에 직접 확인한 중요한 발견

### 1.1 Furiosa에는 이미 실제 후보 설정과 비교 시간 일부가 있다

`specialize/contraction.rs`에는 `MEASURED[43]`, `ROW_TILES[22]` 선언이 있다. 전자는 입력/출력 폭, parts, blocks, passes, routing, rows와 일부 listed/derived 실행시간을 가진다. 후자는 row tile 설정이며 그 시간은 기록되지 않았다고 명시한다. 43개 모두 성공 실측이나 독립 하드웨어 명령의 duration table이라는 뜻은 아니다. [S01]

그 안에는 Replicated/Transposed/Ring/Chunk라는 서로 다른 데이터 전달 방식도 있다. 최초 탐색은 이 설정과 합법적 파생 규칙을 기준으로 하고, 후보별 변경이 실제 커널에 반영됐는지 확인해야 한다. `tiling`은 현재 `pub(crate)`이므로 공개 API에 옵션 하나 추가하면 된다고 볼 수 없다. 작은 version-pinned adapter 또는 명시적인 커널 생성 단계가 필요할 수 있다. [S01,S02]

별도 JSON에 43개 contraction 설정 전체와 22개 row-tile 설정 전체를 옮겼다. Contraction 설정 42개에는 listed/derived 시간이 있고 한 개는 둘 다 null이며, row tile에는 시간이 없다. 이것은 upstream 증거로 분리되어 있고 로컬 학습 Y로 가져오지 않는다. 예를 들어 input=1024, output=6144의 listed/derived 값은 소스에 79/161 μs로 기록되어 있지만, 현재 서버에서 같은 개선을 보장하지 않는다. 먼저 동일 환경으로 재측정한다. [S01]

### 1.2 ‘모듈 있음’과 ‘해당 호출이 구현됨’은 다르다

- generic attention의 broadcast additive-bias overload에는 `todo!`가 남아 있다. 별도의 특화 attention 구현과 혼동하면 안 된다. [S08]
- convolution의 time-major frame 구현은 있지만, 읽은 경로는 channel-first signal/image 구현이 없다고 경고한다. 일반 Conv2d용으로 완료 처리할 수 없다. [S10]
- diffusion의 `Adaptive`·`Conditioned`는 실제 조합 코드다. 그러나 타입 조합만으로 모든 leaf와 shape의 NPU 지원이 증명되는 것은 아니다. [S09]
- furiosa-opt-models README는 preview compiler/std 의존성과 실험적 호환성을 명시한다. 현재 torch SDK와 native runtime을 무단으로 합치거나 업그레이드하지 않는다. [S11]

### 1.3 타사에서 특히 가져올 만한 것은 ‘복합 연산의 경계’다

AWS MLP는 residual/norm→gate/up→activation/product→down을 구성하고 output의 로컬 보관 옵션까지 드러낸다. QKV는 residual, norm, RoPE, block KV와 입출력 layout을 구분한다. GDN decode 부분 megakernel은 out_proj/all_reduce가 밖에 남으며 HBM 중간 결과를 사용한다고 명시한다. **호출이 하나라는 것과 중간 메모리가 사라진다는 것은 다르다.** [S13,S14,S16]

Tokamax GLU는 두 weight 또는 fused weight와 backend를 분리하고, ragged dot은 group sizes와 activation을 계약에 넣는다. 이 형태는 TPLMachine의 구현 registry와 후보 생성 규칙에 적합하다. XLA fallback은 참고 구현일 수 있지만 RNGD 실행 성공은 아니다. [S17,S18]

## 2. 우선순위와 활용 경로

- **P0:** 초기 도입 후보. 의미 계약·실행 방법을 좁혀 비교 가능한 데이터를 빨리 만들 수 있다고 판단했다. 모두 이미 실행 가능하다는 뜻은 아니다.
- **P1:** L2 복합 그래프 및 boundary 확장 후보. 추가 포팅·compiler 기능 확인이 필요하다.
- **P2:** 상태·MoE·분포·장치 구조가 복잡한 후속 후보. 초기 데이터셋에 억지로 성공 표본을 채우지 않는다.

native_seed는 현재 환경 호환성을 확인한 뒤 직접 재사용을 검토한다. strategy_port는 알고리즘·접근 패턴을 RNGD로 옮긴다. composition_reference는 현실형 기준 그래프를 구성한다. documented_pattern은 공개 문서의 패턴이지 구현 소스가 확보된 커널이 아니다.

## 3. 전체 후보 요약

| ID | 후보군 | 우선순위 | 활용 유형 | 관련 시나리오 |
|---|---|---|---|---|
| F01 | RNGD resident Linear: 4종 routing과 측정 기반 타일 후보 | P0 | `native_seed` | R01, R02, R03, R04 |
| F02 | RNGD streaming row projection: HBM행/DM행 경로 | P0 | `native_seed` | R01, R02, R10 |
| F03 | RNGD normalization→Linear의 공유 feature 배치 | P0 | `native_layout_seed` | R03, R05, R12 |
| F04 | Furiosa Glu/Mlp 모듈과 oracle의 재사용 | P0 | `native_composition_seed` | R02, R04, R05 |
| F05 | RNGD bidirectional Flash-style Attention | P1 | `native_specialized_seed` | R07, R08, R09 |
| F06 | Furiosa Adaptive/Conditioned diffusion 블록 | P1 | `composition_reference` | R14, R15 |
| F07 | Furiosa time-major temporal convolution | P1 | `native_specialized_seed` | R17, R18 |
| F08 | 공식 BF16 GEMV: 작은 token 수의 대안 | P0 | `native_template_seed` | R01, R06 |
| A01 | AWS MLP: norm/residual/GLU/down 복합 전략 | P0 | `strategy_port` | R02, R03, R04, R05 |
| A02 | AWS QKV: residual/norm/RoPE 결합과 layout | P1 | `strategy_port` | R06, R07, R10 |
| A03 | AWS decode Attention: prior KV·새 토큰·mask | P1 | `strategy_port` | R10, R11 |
| A04 | AWS Gated DeltaNet 부분 megakernel + 상태 계약 | P2 | `experimental_strategy_port` | R18, R19 |
| G01 | Tokamax GLU: fused/unfused weights와 구현 dispatcher | P0 | `strategy_port` | R02, R04 |
| G02 | Tokamax ragged/grouped GEMM + activation | P1 | `strategy_port` | R20, R21 |
| N01 | CUTLASS GEMM epilogue visitor와 LayerNorm 통계 | P1 | `strategy_port` | R03, R12 |
| N02 | CUTLASS 계층형 타일·staging·pipeline 전략 | P1 | `documented_strategy` | R01, R02 |
| T01 | Triton blocked GEMM·grouped 방문순서 | P1 | `tutorial_strategy` | R01, R02 |
| T02 | Triton row-resident fused Softmax | P0 | `tutorial_strategy` | R07, R08, R13 |
| T03 | Triton FlashAttention-v2의 online softmax 전략 | P1 | `tutorial_strategy` | R07, R08, R09 |
| I01 | FlashInfer Residual Add + RMSNorm | P0 | `documented_strategy` | R05, R12 |
| P01 | PyTorch eval Conv+BatchNorm folding | P0 | `portable_graph_rewrite` | R22, R23, R24 |
| D01 | TensorRT식 Conv·pointwise fusion 패턴 | P1 | `documented_pattern_not_kernel` | R22, R23, R24, R25 |
| TT01 | TT-NN sharded matmul의 입출력 경계 계약 | P2 | `documented_strategy` | R26 |

## 4. 후보별 적용 카드

각 카드에서 ‘확인 사실’은 source 내용이고, RNGD 후보·검증 계획은 작성자의 설계 제안이다. 전체 소스와 모든 테스트를 감사했다고 주장하지 않는다. 읽은 구간은 source lock JSON에 있다.

### F01 · RNGD resident Linear: 4종 routing과 측정 기반 타일 후보

**우선순위:** P0 · **활용:** `native_seed` · **로컬 RNGD 실측:** 미수행

**소스 위치**
- [S01] [crates/furiosa-opt-models/src/specialize/contraction.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/ee1ab54e1e23630703c483e97408ef3cc67730d0/crates/furiosa-opt-models/src/specialize/contraction.rs) · `ee1ab54e1e23`
- [S02] [crates/furiosa-opt-models/src/ops/linear/kernel.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/ee1ab54e1e23630703c483e97408ef3cc67730d0/crates/furiosa-opt-models/src/ops/linear/kernel.rs) · `ee1ab54e1e23`
- [S03] [crates/furiosa-opt-models/src/ops/linear/mod.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/ee1ab54e1e23630703c483e97408ef3cc67730d0/crates/furiosa-opt-models/src/ops/linear/mod.rs) · `ee1ab54e1e23`

**확인한 심벌/항목:** `MEASURED`, `tiling`, `Routing`, `Config::new`

**계산 계약:** BF16 X[rows,in] × W[out,in]^T; 출력·누산·반올림 계약을 고정한다.

**선정 이유:** 43개 shape/구성 레코드(42개 시간쌍, 1개 시간 없음), Replicated/Transposed/Ring/Chunk routing이 공개돼 있다. 무작정 chunk를 쪼개는 대신 실제 커널의 설계 공간에서 시작할 수 있다.

**만들어 비교할 RNGD 후보:** 동일 shape의 listed 설정과 derived 설정 / 검증된 제약 내 chunk/block/passes/routing 이웃 후보 / Linear→activation→Linear에서 경계 layout까지 함께 비교

**적용 조건·막히는 부분:**
- pub(crate) 정책이므로 안정적인 외부 tuning API라고 가정하지 않는다.
- row·shape 제약과 메모리 정책을 코드에서 추출한다.
- SDK/preview 차이 확인. upstream 시간은 실험 우선순위 참고일 뿐 새 환경의 정답이 아니다.

**필수 검증:** 출력 oracle; partial sum 반올림; compiler legality; 실제 schedule 차이; subgraph 전체 latency.

**실험 시나리오:** R01, R02, R03, R04

**추가 판단:** 가장 먼저 적용할 native 후보. 공개 duration 자료가 있지만 모든 명령의 cycle 표는 아니다.

### F02 · RNGD streaming row projection: HBM행/DM행 경로

**우선순위:** P0 · **활용:** `native_seed` · **로컬 RNGD 실측:** 미수행

**소스 위치**
- [S01] [crates/furiosa-opt-models/src/specialize/contraction.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/ee1ab54e1e23630703c483e97408ef3cc67730d0/crates/furiosa-opt-models/src/specialize/contraction.rs) · `ee1ab54e1e23`
- [S03] [crates/furiosa-opt-models/src/ops/linear/mod.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/ee1ab54e1e23630703c483e97408ef3cc67730d0/crates/furiosa-opt-models/src/ops/linear/mod.rs) · `ee1ab54e1e23`

**확인한 심벌/항목:** `ROW_TILES`, `RowTile`, `Linear::forward`

**계산 계약:** 같은 Linear의 많은 rows를 처리한다. 입력·출력 저장 경로를 명시한다.

**선정 이유:** 22개 row-tile 레코드와 HBM 행을 block별 처리하는 별도 경로가 있다. 작은 decode와 큰 prefill의 구현을 구분할 근거다.

**만들어 비교할 RNGD 후보:** resident envelope 대 HBM streaming / 허용된 half/parts/kept/passes / producer와 consumer의 row-block layout 유지 여부

**적용 조건·막히는 부분:**
- ROW_TILES에는 실측 시간이 기록되지 않았다고 주석에 명시됨.
- 반쪽 행수·group·tile 조건은 구현을 통해 검증.

**필수 검증:** tail rows; live-row masking; 메모리 peak; prefill 단위 출력.

**실험 시나리오:** R01, R02, R10

### F03 · RNGD normalization→Linear의 공유 feature 배치

**우선순위:** P0 · **활용:** `native_layout_seed` · **로컬 RNGD 실측:** 미수행

**소스 위치**
- [S06] [crates/furiosa-opt-models/src/ops/normalization/mod.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/ee1ab54e1e23630703c483e97408ef3cc67730d0/crates/furiosa-opt-models/src/ops/normalization/mod.rs) · `ee1ab54e1e23`
- [S03] [crates/furiosa-opt-models/src/ops/linear/mod.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/ee1ab54e1e23630703c483e97408ef3cc67730d0/crates/furiosa-opt-models/src/ops/linear/mod.rs) · `ee1ab54e1e23`

**확인한 심벌/항목:** `Spread`, `Chunk`, `TileParts`, `TileRows`

**계산 계약:** LayerNorm/RMSNorm의 의미를 구분하고, 이어지는 projection의 입력을 보존한다.

**선정 이유:** norm 출력이 후속 projection과 같은 feature placement를 사용하도록 한 타입·mapping이다. 각각 빠른 커널을 단순 합산하지 않고 연결 비용을 줄일 출발점이다.

**만들어 비교할 RNGD 후보:** norm→HBM→Linear 기준 / norm→호환 DM layout→Linear / 지원되는 row tile별 norm/projection 조합

**적용 조건·막히는 부분:**
- 공개 norm layout을 확인했으나 모든 norm leaf 몸체를 감사한 것은 아니다.
- width가 16의 배수인 등 해당 mapping 조건 적용; 임의 폭은 별도 backend 지원 필요.
- DM을 Python tensor와 공유할 수 있다고 가정하지 않는다.

**필수 검증:** eps·통계 축; FP32 accumulation; BF16 round point; residual branch 사용 이후 생존.

**실험 시나리오:** R03, R05, R12

### F04 · Furiosa Glu/Mlp 모듈과 oracle의 재사용

**우선순위:** P0 · **활용:** `native_composition_seed` · **로컬 RNGD 실측:** 미수행

**소스 위치**
- [S04] [crates/furiosa-opt-models/src/modules/feedforward/glu.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/ee1ab54e1e23630703c483e97408ef3cc67730d0/crates/furiosa-opt-models/src/modules/feedforward/glu.rs) · `ee1ab54e1e23`
- [S05] [crates/furiosa-opt-models/src/modules/feedforward/mod.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/ee1ab54e1e23630703c483e97408ef3cc67730d0/crates/furiosa-opt-models/src/modules/feedforward/mod.rs) · `ee1ab54e1e23`

**확인한 심벌/항목:** `Glu`, `Mlp`, `tests::oracle`, `tests::projected`

**계산 계약:** down(activation(gate(x))*up(x)); 일반 MLP와 gated MLP를 분리한다.

**선정 이유:** 실제 모듈 조합과 BF16 중간 반올림을 포함한 CPU oracle·device 테스트가 있다. realistic subgraph 기준 구현으로 강하다.

**만들어 비교할 RNGD 후보:** gate/up 개별 projection / packed gate/up projection을 지원하는 구현 / activation·multiply 결합 / down 입력의 materialization 변경

**적용 조건·막히는 부분:**
- Glu 타입의 존재가 모든 shape의 고성능 실행 보장은 아님.
- Silu/GELU 교체는 같은 query의 후보가 아니다.

**필수 검증:** gate/up/down별 중간 출력; live rows=1/partial/full; 원본 정밀도 정책; 전체 블록의 끝단 출력.

**실험 시나리오:** R02, R04, R05

### F05 · RNGD bidirectional Flash-style Attention

**우선순위:** P1 · **활용:** `native_specialized_seed` · **로컬 RNGD 실측:** 미수행

**소스 위치**
- [S07] [crates/furiosa-opt-models/src/ops/attention/flash.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/ee1ab54e1e23630703c483e97408ef3cc67730d0/crates/furiosa-opt-models/src/ops/attention/flash.rs) · `ee1ab54e1e23`
- [S08] [crates/furiosa-opt-models/src/ops/attention/mod.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/ee1ab54e1e23630703c483e97408ef3cc67730d0/crates/furiosa-opt-models/src/ops/attention/mod.rs) · `ee1ab54e1e23`

**확인한 심벌/항목:** `SpanStep`, `KeyRegister`, `ValueRegister`

**계산 계약:** bidirectional softmax(QK^T*scale)V; 이 소스의 지원 geometry·정밀도에 한정한다.

**선정 이유:** 키/값 span을 레지스터에 유지하고 query를 흘리며 softmax 통계를 합치는 구체적인 배치가 공개돼 있다.

**만들어 비교할 RNGD 후보:** 지원 geometry에서 dense materialized reference 대 specialized path / 키 tail/지원 query tile / 주변 projection과 layout 경계

**적용 조건·막히는 부분:**
- 헤더 기본 Head=128, query tile 4096, span 2048 등 특화 구조.
- causal·arbitrary bias까지 지원한다고 확대하지 말 것.
- S08 generic additive-bias overload는 todo!이므로 선택 금지.

**필수 검증:** mask 의미; running max·sum 안정성; tail key; 큰 값 입력·정밀도; KV layout.

**실험 시나리오:** R07, R08, R09

### F06 · Furiosa Adaptive/Conditioned diffusion 블록

**우선순위:** P1 · **활용:** `composition_reference` · **로컬 RNGD 실측:** 미수행

**소스 위치**
- [S09] [crates/furiosa-opt-models/src/modules/diffusion/block.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/ee1ab54e1e23630703c483e97408ef3cc67730d0/crates/furiosa-opt-models/src/modules/diffusion/block.rs) · `ee1ab54e1e23`

**확인한 심벌/항목:** `Adaptive::forward`, `Conditioned::forward`, `Sandwich`

**계산 계약:** condition modulation→norm→attention/FFN→gated residual; 원래 블록 순서를 고정한다.

**선정 이유:** diffusion을 단순 GEMM으로 축약하지 않고 condition·gate·두 residual 경로를 포함하는 현실형 블록으로 수집 가능.

**만들어 비교할 RNGD 후보:** modulation 공통 계산 재사용 / norm+scale+shift+gate 부분 결합 / attention/FFN 경계 분리 / condition 입력 layout 재사용

**적용 조건·막히는 부분:**
- 모듈 조합의 구현이지 모든 leaf가 실행 가능한 완성 diffusion 모델이라는 보장은 아님.
- denoise timestep마다 조건이 달라지면 이전 modulation을 잘못 캐시하지 않는다.

**필수 검증:** condition batch broadcast; scale/shift 적용 순서; residual round point; 여러 timestep 검증.

**실험 시나리오:** R14, R15

### F07 · Furiosa time-major temporal convolution

**우선순위:** P1 · **활용:** `native_specialized_seed` · **로컬 RNGD 실측:** 미수행

**소스 위치**
- [S10] [crates/furiosa-opt-models/src/ops/convolution/mod.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/ee1ab54e1e23630703c483e97408ef3cc67730d0/crates/furiosa-opt-models/src/ops/convolution/mod.rs) · `ee1ab54e1e23`

**확인한 심벌/항목:** `Convolution::forward`, `Coefficients`, `Strategy`

**계산 계약:** time-major frame의 Conv1d/temporal 필터와 bias; 원래 padding·stride·dilation 유지.

**선정 이유:** dense/banded/depthwise 전략과 가중치 레지스터 유지, window 재사용을 명시한다. 음성·상태형 블록의 씨앗이다.

**만들어 비교할 RNGD 후보:** dense/banded/depthwise 중 계약상 같은 경우의 구현 선택 / window staging과 input packing / conv→activation 결합 검토

**적용 조건·막히는 부분:**
- 해당 파일은 channel-first image 경로의 커널 미구현을 경고한다.
- 일반 Conv2d 드롭인으로 등록하지 않는다.
- 그룹 수·tap·dilation·LEAD 제약을 준수.

**필수 검증:** temporal padding; dilation; chunk boundary; 과거 state 사용; 출력 frame 길이.

**실험 시나리오:** R17, R18

### F08 · 공식 BF16 GEMV: 작은 token 수의 대안

**우선순위:** P0 · **활용:** `native_template_seed` · **로컬 RNGD 실측:** 미수행

**소스 위치**
- [S12] [base-template/src/kernel/gemv_kernel.rs](https://github.com/furiosa-ai/furiosa-opt/blob/3d43bc9d20f324af60e3006c3f1541938d7f5097/base-template/src/kernel/gemv_kernel.rs) · `3d43bc9d20f3`

**확인한 심벌/항목:** `gemv_kernel`

**계산 계약:** matrix[I,J] @ vector[J] -> [I]; 기본 예제 I=256,J=2048.

**선정 이유:** 단일 입력을 여러 row로 복제하는 경로와 비교할 native 출발점. vector TRF 적재와 출력 축 slice mapping이 명확하다.

**만들어 비교할 RNGD 후보:** 기존 padded Linear 기준 / 동일 계산의 GEMV 포팅 / shape별 합법 mapping specialization

**적용 조건·막히는 부분:**
- 고정 예제를 모든 Qwen shape로 즉시 일반화하지 않는다.
- native↔torch 왕복 비용과 ABI를 포함한다.
- 코드 복사 전 해당 pinned 저장소/패키지 license 확인.

**필수 검증:** 작은/큰 J; shape tail; 배포 경로 전송 포함 비용; 정확성.

**실험 시나리오:** R01, R06

### A01 · AWS MLP: norm/residual/GLU/down 복합 전략

**우선순위:** P0 · **활용:** `strategy_port` · **로컬 RNGD 실측:** 미수행

**소스 위치**
- [S13] [src/nkilib_src/nkilib/core/mlp/mlp.py](https://github.com/aws-neuron/nki-library/blob/ad2f1b921d8e5949fa3b9a186e5f9130269353dc/src/nkilib_src/nkilib/core/mlp/mlp.py) · `ad2f1b921d8e`

**확인한 심벌/항목:** `mlp`

**계산 계약:** 선택적 residual/norm 이후 gate/up→activation×→down. 의미 변경 옵션은 별도 query.

**선정 이유:** CTE/TKG 분리, gate/up·down column tiling, weight layout, SBUF 출력 유지가 API에 드러난다.

**만들어 비교할 RNGD 후보:** 원래 분리 MLP / norm+gate/up 부분 결합 / activation× product 결합 / 최종 projection과 메모리 절약 경계 비교

**적용 조건·막히는 부분:**
- NKI는 Trainium용이며 즉시 RNGD 실행 불가.
- SBUF/PSUM을 DM/TRF와 동등하다고 치환하지 않는다.
- quantization/clamp/skip_gate를 단순 성능 옵션으로 바꾸지 않는다.

**필수 검증:** 동일 weights와 activation; precision pass; store_output 옵션에 따른 boundary; prefill/decode 분리.

**실험 시나리오:** R02, R03, R04, R05

### A02 · AWS QKV: residual/norm/RoPE 결합과 layout

**우선순위:** P1 · **활용:** `strategy_port` · **로컬 RNGD 실측:** 미수행

**소스 위치**
- [S14] [src/nkilib_src/nkilib/core/qkv/qkv.py](https://github.com/aws-neuron/nki-library/blob/ad2f1b921d8e5949fa3b9a186e5f9130269353dc/src/nkilib_src/nkilib/core/qkv/qkv.py) · `ad2f1b921d8e`

**확인한 심벌/항목:** `qkv`, `_attach_qk_norm_weights`

**계산 계약:** 동일 입력의 Q/K/V projection과 정의된 QK norm/RoPE/캐시 쓰기.

**선정 이유:** 세 projection을 묶는 것에서 나아가 입력 residual·norm, RoPE, output layout, block KV 처리를 명시적으로 분리한다.

**만들어 비교할 RNGD 후보:** Q,K,V 개별 / packed QKV / norm+QKV / QKV+정확한 RoPE / 지원되는 cache-write 결합

**적용 조건·막히는 부분:**
- Q head와 KV head 수가 다른 경우 packing 계약 필수.
- RoPE 전/후 norm은 모델 의미가 다르면 교환 금지.
- NKI SEQLEN_THRESHOLD=96을 RNGD 임계값으로 복사하지 않는다.

**필수 검증:** QKV 순서; head layout; position offset; cache slot; mutation·alias.

**실험 시나리오:** R06, R07, R10

### A03 · AWS decode Attention: prior KV·새 토큰·mask

**우선순위:** P1 · **활용:** `strategy_port` · **로컬 RNGD 실측:** 미수행

**소스 위치**
- [S15] [src/nkilib_src/nkilib/core/attention/attention_tkg.py](https://github.com/aws-neuron/nki-library/blob/ad2f1b921d8e5949fa3b9a186e5f9130269353dc/src/nkilib_src/nkilib/core/attention/attention_tkg.py) · `ad2f1b921d8e`

**확인한 심벌/항목:** `attention_tkg`, `AttnTKGConfig`

**계산 계약:** 작은 active sequence와 prior KV에 대한 decode attention.

**선정 이유:** K-stationary/Q-stationary 조건, block KV·inactive slot·RoPE layout 등을 실험 축으로 분리할 수 있다.

**만들어 비교할 RNGD 후보:** 연속 KV 기준 / 페이지/블록 KV 접근 / 지원되는 Q/K 배치 / 단계 분리 대 부분 결합

**적용 조건·막히는 부분:**
- foreign layout 그대로 사용 불가.
- 각 시도는 동일 prior state에서 시작.
- active length와 cache length를 혼동하지 않는다.

**필수 검증:** cache prefix 보존; slot mapping; masked positions; 출력 및 새 cache; 여러 decode step.

**실험 시나리오:** R10, R11

### A04 · AWS Gated DeltaNet 부분 megakernel + 상태 계약

**우선순위:** P2 · **활용:** `experimental_strategy_port` · **로컬 RNGD 실측:** 미수행

**소스 위치**
- [S16] [src/nkilib_src/nkilib/experimental/gdn/gdn_block_tkg.py](https://github.com/aws-neuron/nki-library/blob/ad2f1b921d8e5949fa3b9a186e5f9130269353dc/src/nkilib_src/nkilib/experimental/gdn/gdn_block_tkg.py) · `ad2f1b921d8e`

**확인한 심벌/항목:** `gdn_block_tkg`, `_in_proj_channel_partition`

**계산 계약:** in_proj→causal conv/SiLU→GQA repeat→gated delta recurrence; out_proj는 별도.

**선정 이유:** 상태형 subgraph와 실행 경계의 매우 구체적인 사례. projection·conv·recurrence를 묶되 final projection은 밖에 둔다.

**만들어 비교할 RNGD 후보:** 단계별 기준 / projection+conv / conv+recurrence / 지원되는 부분 megakernel

**적용 조건·막히는 부분:**
- experimental이며 Qwen3.5 설명 geometry에 제약.
- 단일 kernel call에도 HBM 중간 텐서가 남음.
- out_proj/all_reduce 제외.
- conv_state와 recurrent_state를 출력으로 돌려주는 functional 경로.

**필수 검증:** 출력과 두 state 모두; state reset vs trajectory; 다음 token 결과; chunk/prefill와 decode 동등성 범위.

**실험 시나리오:** R18, R19

### G01 · Tokamax GLU: fused/unfused weights와 구현 dispatcher

**우선순위:** P0 · **활용:** `strategy_port` · **로컬 RNGD 실측:** 미수행

**소스 위치**
- [S17] [tokamax/_src/ops/gated_linear_unit/api.py](https://github.com/openxla/tokamax/blob/1dc0149a34b09d7c559c04533029eb550e2c7027/tokamax/_src/ops/gated_linear_unit/api.py) · `1dc0149a34b0`

**확인한 심벌/항목:** `gated_linear_unit`, `IMPLEMENTATIONS`

**계산 계약:** activation(x@w_gate)*(x@w_up); MLP의 down projection 미포함.

**선정 이유:** weight packing과 backend별 구현 선택을 공개 API에서 분리한다. 의미 계약을 공유하는 대체 구현 registry 설계에 적합.

**만들어 비교할 RNGD 후보:** 두 projection / fused weights [K,2,N]의 joint projection / gate activation·product fused 포팅

**적용 조건·막히는 부분:**
- activation 종류 고정.
- XLA fallback을 RNGD 검증 성공으로 세지 않는다.
- cute backend 의존 조건과 파일 license 별도.

**필수 검증:** packed weight permutation; rounding·output dtype; fallback 차단; down을 붙인 subgraph.

**실험 시나리오:** R02, R04

### G02 · Tokamax ragged/grouped GEMM + activation

**우선순위:** P1 · **활용:** `strategy_port` · **로컬 RNGD 실측:** 미수행

**소스 위치**
- [S18] [tokamax/_src/ops/ragged_dot/api.py](https://github.com/openxla/tokamax/blob/1dc0149a34b09d7c559c04533029eb550e2c7027/tokamax/_src/ops/ragged_dot/api.py) · `1dc0149a34b0`

**확인한 심벌/항목:** `ragged_dot`, `ragged_dot_general`

**계산 계약:** [M,K] 입력을 group_sizes로 나누고 [G,K,N] expert weights와 곱한다.

**선정 이유:** 불균형 expert 부하, grouped launch, optional activation·gateup fusion을 모델링할 수 있다.

**만들어 비교할 RNGD 후보:** expert별 loop 기준 / grouped/ragged 포팅 / activation epilogue / 지원되는 정렬·packing

**적용 조건·막히는 부분:**
- group_sizes가 데이터 의존이면 routing 분포를 저장.
- expert 순서·token gather/scatter 비용 포함.
- zero_initialize 의미 보존.

**필수 검증:** 빈 expert; 한 expert 편중; ragged tail; routing weights; 최종 scatter 결과.

**실험 시나리오:** R20, R21

### N01 · CUTLASS GEMM epilogue visitor와 LayerNorm 통계

**우선순위:** P1 · **활용:** `strategy_port` · **로컬 RNGD 실측:** 미수행

**소스 위치**
- [S19] [examples/37_gemm_layernorm_gemm_fusion/gemm_with_epilogue_visitor.h](https://github.com/NVIDIA/cutlass/blob/b2f249acd20392beeb16f5e5a31f4f1a4e38b3bd/examples/37_gemm_layernorm_gemm_fusion/gemm_with_epilogue_visitor.h) · `b2f249acd203`
- [S20] [LICENSE.txt](https://github.com/NVIDIA/cutlass/blob/b2f249acd20392beeb16f5e5a31f4f1a4e38b3bd/LICENSE.txt) · `b2f249acd203`

**확인한 심벌/항목:** `GemmWithEpilogueVisitor`

**계산 계약:** GEMM 결과와 LayerNorm 부분 reduction을 함께 계산하는 구성요소.

**선정 이유:** GEMM 완료 후 별도 reduction 대신 epilogue에서 일부 통계를 생성하는 전략. 중간 결과/통계 전달 비용을 비교할 수 있다.

**만들어 비교할 RNGD 후보:** GEMM→독립 norm→GEMM / GEMM+부분 통계→norm→GEMM / 경계·workspace별 조합

**적용 조건·막히는 부분:**
- 검토 파일은 예제의 일부; 전체 예제 실행 검증 아님.
- partial reduction만 보고 norm 전체가 단일 kernel이라 판단 금지.
- CUDA warp/CTA를 RNGD 단위로 그대로 대응 금지.

**필수 검증:** 통계 병합; variance 안정성; 전체 norm 축; precision; 실제 fusion 확인.

**실험 시나리오:** R03, R12

### N02 · CUTLASS 계층형 타일·staging·pipeline 전략

**우선순위:** P1 · **활용:** `documented_strategy` · **로컬 RNGD 실측:** 미수행

**소스 위치**
- [S27] [CUTLASS Efficient GEMM](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html) · 문서/브랜치 기준
- [S20] [LICENSE.txt](https://github.com/NVIDIA/cutlass/blob/b2f249acd20392beeb16f5e5a31f4f1a4e38b3bd/LICENSE.txt) · `b2f249acd203`

**확인한 심벌/항목:** `hierarchical GEMM loop nest`

**계산 계약:** 동일 GEMM의 메모리 계층별 tile과 누산.

**선정 이유:** 타일을 계층화하고 계산과 이동을 조직하는 설계. RNGD에서 지원되는 mapping에 맞춰 cost/후보 생성 규칙을 만들 수 있다.

**만들어 비교할 RNGD 후보:** single-stage staging / 공식 runtime이 표현 가능한 double buffering / 합법 reduction split와 partial merge

**적용 조건·막히는 부분:**
- CUDA shared-memory/warp 수치를 복사하지 않음.
- runtime synchronization과 SRAM safety 제약을 우회하지 않음.

**필수 검증:** partial sum 의미; 실제 overlap; HBM·로컬 공간; tail 처리.

**실험 시나리오:** R01, R02

### T01 · Triton blocked GEMM·grouped 방문순서

**우선순위:** P1 · **활용:** `tutorial_strategy` · **로컬 RNGD 실측:** 미수행

**소스 위치**
- [S21] [Triton Matrix Multiplication](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html) · 문서/브랜치 기준
- [S34] [LICENSE](https://github.com/triton-lang/triton/blob/main/LICENSE) · `main`

**확인한 심벌/항목:** `matmul_kernel`

**계산 계약:** C=A@B; tile와 pointer stride 명시.

**선정 이유:** 재사용을 고려한 tile 방문순서와 masking을 공개된 짧은 코드로 설명한다.

**만들어 비교할 RNGD 후보:** 기본 blocked iteration / 합법적인 grouped traversal / epilogue activation 포함 여부

**적용 조건·막히는 부분:**
- GPU L2 개선 주장을 RNGD 개선으로 전용 금지.
- Triton binary 직접 호출 불가.
- layout와 boundary correction 포함.

**필수 검증:** 비연속 입력; M/N/K tail; mask; activation 의미.

**실험 시나리오:** R01, R02

### T02 · Triton row-resident fused Softmax

**우선순위:** P0 · **활용:** `tutorial_strategy` · **로컬 RNGD 실측:** 미수행

**소스 위치**
- [S22] [Triton Fused Softmax](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html) · 문서/브랜치 기준
- [S34] [LICENSE](https://github.com/triton-lang/triton/blob/main/LICENSE) · `main`

**확인한 심벌/항목:** `softmax_kernel`

**계산 계약:** max 제거→exp→sum→divide의 stable row Softmax.

**선정 이유:** 전체 reduction 사슬을 로컬에 유지하는 작은 현실형 subgraph로, 단일연산 자료와 fusion 자료의 연결 실험에 적합.

**만들어 비교할 RNGD 후보:** 분리 max/exp/sum/div / 지원되는 row-resident fusion / 큰 row를 chunk/merge하는 정확한 대안

**적용 조건·막히는 부분:**
- row fits 조건 필요.
- GPU의 power-of-two 제약은 그대로 RNGD 요구로 쓰지 않음.
- exp approximation과 all-masked 정책 고정.

**필수 검증:** 큰 magnitude; 길이 1·tail; negative infinity mask; 합계와 오차; 정규화 축.

**실험 시나리오:** R07, R08, R13

### T03 · Triton FlashAttention-v2의 online softmax 전략

**우선순위:** P1 · **활용:** `tutorial_strategy` · **로컬 RNGD 실측:** 미수행

**소스 위치**
- [S23] [Triton Fused Attention](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html) · 문서/브랜치 기준
- [S34] [LICENSE](https://github.com/triton-lang/triton/blob/main/LICENSE) · `main`

**확인한 심벌/항목:** `_attn_fwd_inner`

**계산 계약:** 정의된 mask/scale의 attention, N×N score 전체 materialization을 피하는 방식.

**선정 이유:** tile별 max/sum/출력 누적을 유지하는 reference 전략으로 F05와 상호 비교 가능.

**만들어 비교할 RNGD 후보:** QK→softmax→V 기준 / blocked online softmax / supported fusion boundary

**적용 조건·막히는 부분:**
- 타사 throughput를 RNGD Y로 쓰지 않는다.
- causal/noncausal 분리.
- online merge와 dtype 변환이 수치 영향을 준다.

**필수 검증:** mask edge; tail keys; running max merge; scale; query/key 길이 차이.

**실험 시나리오:** R07, R08, R09

### I01 · FlashInfer Residual Add + RMSNorm

**우선순위:** P0 · **활용:** `documented_strategy` · **로컬 RNGD 실측:** 미수행

**소스 위치**
- [S24] [FlashInfer fused_add_rmsnorm](https://docs.flashinfer.ai/generated/flashinfer.norm.fused_add_rmsnorm.html) · 문서/브랜치 기준

**확인한 심벌/항목:** `fused_add_rmsnorm`

**계산 계약:** residual ← residual+input; input ← RMSNorm(residual)*weight; 두 입력이 갱신됨.

**선정 이유:** 짧지만 alias·상태·fusion·메모리 이동이 모두 드러나는 residual block 후보.

**만들어 비교할 RNGD 후보:** add와 norm 분리 / 지원 backend로 add+norm 결합 / functional wrapper 대 in-place 경로

**적용 조건·막히는 부분:**
- in-place API 의미를 순수 출력 함수와 혼동 금지.
- CPU reference에서는 clone/alias 정책을 통일.
- 직접 복사 전 해당 코드 license pin 필요.

**필수 검증:** 두 출력/갱신 대상; alias input; eps; 누산 dtype; 반복실행 state 초기화.

**실험 시나리오:** R05, R12

### P01 · PyTorch eval Conv+BatchNorm folding

**우선순위:** P0 · **활용:** `portable_graph_rewrite` · **로컬 RNGD 실측:** 미수행

**소스 위치**
- [S25] [PyTorch fuse_conv_bn_eval](https://docs.pytorch.org/docs/2.13/generated/torch.nn.utils.fusion.fuse_conv_bn_eval.html) · 문서/브랜치 기준

**확인한 심벌/항목:** `torch.nn.utils.fusion.fuse_conv_bn_eval`

**계산 계약:** eval Conv→BN을 변환한 Conv weights/bias로 표현.

**선정 이유:** 장치 전용 DSL보다 먼저 재사용할 수 있는 현실적인 그래프 변환. CNN 시나리오의 강한 기존 후보로 적합.

**만들어 비교할 RNGD 후보:** Conv→BN→activation / folded Conv→activation / 지원되는 activation fusion

**적용 조건·막히는 부분:**
- Conv와 BN 모두 eval, BN running buffers 존재.
- training BN과 입력 의존 통계는 folding 금지.
- weights 변환 provenance·hash 유지.

**필수 검증:** random/nontrivial running statistics; bias 유무; epsilon; residual 분기; 고정 tolerance.

**실험 시나리오:** R22, R23, R24

### D01 · TensorRT식 Conv·pointwise fusion 패턴

**우선순위:** P1 · **활용:** `documented_pattern_not_kernel` · **로컬 RNGD 실측:** 미수행

**소스 위치**
- [S26] [TensorRT Layer Fusion Catalog](https://docs.nvidia.com/deeplearning/tensorrt/11.4.1/performance/fusion-catalog.html) · 문서/브랜치 기준

**확인한 심벌/항목:** `Conv+activation`, `Conv+ElementWise`, `Padding+Conv`, `pointwise fusion`

**계산 계약:** 출처가 확인된 일반 CNN/elementwise 사슬의 의미 보존.

**선정 이유:** 어떤 경계가 결합 후보가 되는지와 broadcast/padding 같은 금지 조건을 정하는 reference다.

**만들어 비교할 RNGD 후보:** Conv+activation / Conv+residual add / pad folding / 서로 인접한 pointwise 사슬

**적용 조건·막히는 부분:**
- TensorRT builder 구현 소스를 확보했다는 뜻이 아니다.
- NVIDIA에서 되는 fusion을 RNGD 지원으로 표시 금지.

**필수 검증:** broadcast semantics; negative padding 제외 규칙; activation 순서; compiler-confirmed 경계.

**실험 시나리오:** R22, R23, R24, R25

### TT01 · TT-NN sharded matmul의 입출력 경계 계약

**우선순위:** P2 · **활용:** `documented_strategy` · **로컬 RNGD 실측:** 미수행

**소스 위치**
- [S28] [TT-NN matmul](https://docs.tenstorrent.com/tt-metal/latest/ttnn/ttnn/api/ttnn.matmul.html) · 문서/브랜치 기준

**확인한 심벌/항목:** `ttnn.matmul`, `memory_config`, `program_config`, `core_grid`

**계산 계약:** 같은 matmul을 서로 다른 shard/layout 구성으로 실행.

**선정 이유:** 앞 레이어의 출력 memory layout과 다음 입력 layout의 비용을 포함하는 시나리오를 설계하는 좋은 사례.

**만들어 비교할 RNGD 후보:** RNGD 지원 topology의 legal placement / layout 유지 대 변환 삽입 / 두 인접 projection의 end-to-end 선택

**적용 조건·막히는 부분:**
- TT tiled layout·DRAM/L1/sharding 조건은 TT 전용.
- RNGD 공개 API에 해당 조절 기능이 없으면 analysis-only.

**필수 검증:** 전체 두 레이어 시간; 변환/복사 포함; local capacity; 동일 output boundary.

**실험 시나리오:** R26

## 5. 현실형 시나리오 26개

아래는 실제 모듈·공식 API에 근거한 연구용 구조이다. 명시된 shape 값은 캠페인의 시작 후보이며 SDK 지원 목록이 아니다. HF 모델의 정확한 block/config를 사용할 때 세부 순서·eps·mask·activation·state를 그대로 가져오고 모델 revision을 추가 고정한다. 네트워크 아키텍처를 새로 만드는 NAS 작업이 아니다.

| ID | 실제로 구성할 계산 | 우선순위 | 상태 |
|---|---|---|---|
| R01 Linear/GEMM 기준과 layout | X→Linear(+bias)→Y | P0 | stateless |
| R02 Dense MLP | X→Linear→GELU→Linear→Y | P0 | stateless |
| R03 Norm→Projection | X→LayerNorm 또는 RMSNorm→Linear→Y | P0 | stateless |
| R04 Gated MLP | X→{GateLinear→SiLU,UpLinear}→Mul→DownLinear | P0 | stateless |
| R05 Pre-norm MLP residual | X→Norm→GatedMLP→Add(X) | P1 | stateless |
| R06 QKV projection | X→{Q,K,V} projection→reshape | P1 | stateless |
| R07 QKV+RoPE | X→Norm?→QKV→QK norm?→RoPE | P1 | stateless |
| R08 Bidirectional attention | QKᵀ→Scale→Softmax→V | P1 | stateless |
| R09 Cross attention | Q(image)×K(text)ᵀ→Softmax→V(text) | P2 | stateless |
| R10 Causal prefill | QKV→causal attention→output projection | P2 | attention_kv |
| R11 Decode with KV | new token+prior KV→attention→new output/state | P1 | attention_kv |
| R12 Add→Norm | branch+residual→RMSNorm/LayerNorm | P0 | mutation_if_inplace |
| R13 Stable softmax chain | Scale/Mask→Max→Exp→Sum→Divide | P0 | stateless |
| R14 Adaptive diffusion transformer | condition→modulation; norm→attention→gated add; norm→MLP→gated add | P2 | stateless |
| R15 Diffusion/VAE local residual | GroupNorm→SiLU→Conv→condition add?→GroupNorm→SiLU→Conv→residual | P1 | stateless |
| R16 UNet skip merge | skip,hidden→Concat→Conv→activation | P1 | stateless |
| R17 Audio temporal conv block | frame→Conv1d→activation→residual? | P1 | stateless |
| R18 Causal depthwise convolution state | x,state→depthwise conv→SiLU→new state | P2 | conv_state |
| R19 Gated DeltaNet decode block | in_proj→conv/SiLU→qk normalization→delta recurrence→gate/norm→out_proj | P2 | hybrid_recurrent |
| R20 Expert grouped MLP | routed token batches→grouped gate/up→activation×→down | P2 | routing_distribution |
| R21 Router+dispatch+experts+combine | router→topk→gather→grouped MLP→weighted scatter | P2 | routing_distribution |
| R22 Conv-BN-activation | Conv→eval BN→ReLU | P0 | stateless |
| R23 CNN residual bottleneck | 1x1 Conv→norm/act→3x3 Conv→norm/act→1x1 Conv→norm→residual | P1 | stateless |
| R24 Depthwise-pointwise block | expand 1x1→depthwise→project 1x1→residual? | P1 | stateless |
| R25 Vision patch/elementwise block | patch projection→norm→attention/MLP 또는 pointwise chain | P2 | stateless |
| R26 인접 블록의 경계 layout | block A→layout boundary→block B | P1 | stateless |

## 6. 초기 도입 순서 — 전부 조합하지 않는다

**트랙 A: 현재 torch 경로를 보존하는 portable graph 전략.** R22의 eval Conv-BN folding, R13의 stable-softmax 사슬, R02/R04의 MLP/GLU 기준과 합법적인 packed projection 비교부터 시작한다. 모듈 몇 개를 하나의 graph에 넣었다고 실제 kernel fusion이 된 것으로 표시하지 않는다.

**트랙 B: native RNGD 직접 후보.** F01의 listed/derived 타일 설정, F08의 GEMV, F03의 norm/projection layout, F04의 GLU를 version-pinned native 환경에서 검증한다. torch에 직접 끼워 넣는 연결이 없으면 독립 비교와 해당 서브그래프 전체의 배포 경계를 평가한다. 미세 커널마다 CPU 왕복이 생기면 그 비용을 포함하거나 통합을 보류한다.

**트랙 C: composite attention/diffusion.** R06–R11/R14–R16 중 backend가 표현하는 것부터 진행한다. GDN/MoE는 충분한 상태·routing fixture가 갖춰진 뒤 수행한다. native attention 범용 todo, channel-first convolution 공백을 우회한 가짜 성공을 만들지 않는다.

각 시나리오에는 기존 성공 기준, 확보한 우수 구현, 결합 경계가 다른 후보, 메모리 절약 후보 등을 선택한다. 4–8개는 상한을 정하는 시작 정책이며, 실행 가능한 후보가 둘뿐이면 둘이라고 보고한다. 동일 compiled artifact와 binding은 중복 관계로 기록한다.

## 7. 세 가지 학습 용도의 자료

**Finder:** graph/contract에 적용 가능한 rule/implementation과 적용 불가 이유. 규칙 조회를 기준으로 시작한다. 한 후보가 빠르다는 이유로 유일한 정답 label을 만들지 않는다.

**Selector:** 같은 의미·입력·상태·측정 목적에서 여러 후보의 실제 평균시간, 변동성, 상대 성능. source prior와 로컬 실측은 분리한다. 실패한 후보에 가상의 긴 시간을 넣지 않는다.

**Repair/Replacement:** 부모 후보, 실패 단계, 명시적인 repair rule, 새 후보, 수치/state 결과, 시간/메모리 변화. layout 변환·safe split·검증된 padding/crop은 가능한 예지만 모델 의미·정밀도 허용치를 몰래 변경하는 것은 금지한다.

이 세 종류의 자료를 수집한다고 신경망을 지금 반드시 세 개 훈련해야 하는 것은 아니다. 부족한 연산 생성 규칙은 FHA가 추가하고, 후보 구성·실험 선택은 TPLMachine이 소유한다. 최종 실행과 PyTorch 라이브러리 연결은 FXBEX가 맡는다.

## 8. 구조·코드·가중치와 공개 범위

구조 연구는 상용 가중치 허용 목록만으로 막지 않는다. 가중치가 불필요하면 config/공개 라이브러리에서 block만 초기화한다. 값에 의존하는 routing·sparsity·정밀도는 generated/observed를 구분한다.

이번 첨부에는 제3자 소스 전체나 컴파일된 바이너리를 복제하지 않았다. pinned 경로·심벌·분석·실험 설계를 제공한다. 실제 코드 복사 시 해당 파일과 의존성의 고지를 보존한다. Furiosa models, AWS에서 읽은 파일, Tokamax에서 읽은 파일은 Apache-2.0 근거를 확인했다. CUTLASS의 읽은 C++ 예제는 BSD-3-Clause이며 root LICENSE는 python/CuTeDSL에 별도 EULA 예외를 명시한다. Triton LICENSE 텍스트는 MIT형 조건을 확인했으나 tutorial 복사 시 실제 source revision을 고정해야 한다. [S11,S13–S20,S34]

‘비상용 연구이니 모든 코드·가중치를 자유롭게 복제할 수 있다’고 일반화하지 않는다. 반대로 공개 원리의 분석까지 전체 모델 가중치의 상용 배포 조건으로 차단하지 않는다. 파일 조건이 불명확하면 직접 복사를 보류하고 알고리즘 참고·독립 구현 경로를 선택한다.

## 9. 이번 조사에서 구분하여 제외한 것

- **NetsPresso:** 공개 문서는 hardware-aware graph/quantization 파이프라인의 근거다. 이번 확인만으로 독자 optimizer의 실제 rewrite/kernel 구현을 가져올 수 있다고 할 근거는 없다. Trainer 모델 구성 자료와 상용 optimizer를 혼동하지 않는다. [S30,S31]
- **KernelBench:** 현실형/합성 reference 문제와 oracle 공급원이지, 모든 문제에 최적 커널이 이미 제공된다는 뜻은 아니다. 새 revision과 file license를 고정해 필요한 reference만 선별한다. [S36]
- **TpuGraphs:** graph/config/runtime 데이터 설계를 참고한다. TPU 실측시간을 RNGD label로 합치지 않는다. [S37]
- **Quantization·pruning:** 같은 수치 계약의 구현 비교와 별도 task로 관리한다. dtype 변경·top-k 변경·activation 교체로 만든 속도를 동등 최적화로 보고하지 않는다.
- **불명확한 attention/conv overload:** 함수 이름이나 module import만으로 등록하지 않는다. source-inspected와 callable/validated는 다른 상태다.

## 10. 출처와 재현

`05_SOURCE_LOCK_AND_EVIDENCE.json`에는 확인 경로, 심벌, 읽은 구간, 가능한 경우 commit과 blob SHA를 기록했다. 동적 문서는 확인 URL/날짜만 있으며 immutable code pin이 없다. 그런 자료를 코드로 복사할 때만 경로를 따라 source revision을 추가 고정한다. pinned source에 대해서는 넓은 자료 조사를 반복할 필요가 없고, 파일 hash와 실제 적용 조건을 확인하면 된다.

`06_FURIOSA_UPSTREAM_SEEDS.json`에는 pinned S01의 43개 contraction 설정과 22개 row-tile 설정을 전사했다. 42개 contraction 항목의 upstream 시간쌍은 참고 근거이며 한 항목과 row-tile 전체는 시간이 없다. 설정과 일부 산술 관계를 확인했으나 로컬 SDK 컴파일·NPU 재실측을 대신하지 않는다. Codex는 소스 해시와 필드를 대조한 뒤 후보 seed로 사용한다.

최종적으로 ‘유망하다’는 것은 공개 구현에 구체적인 최적화 전략·계약·테스트 단서가 있다는 판단이다. 해당 RNGD 환경에서 가장 빠름은 아직 측정할 문제다. 이 보고서 자체가 local NPU validation이나 라이브러리 호환성 인증서는 아니다.

## 출처 목록

### S01
- furiosa-ai/furiosa-opt-models
- https://github.com/furiosa-ai/furiosa-opt-models/blob/ee1ab54e1e23630703c483e97408ef3cc67730d0/crates/furiosa-opt-models/src/specialize/contraction.rs
- 확인 수준: `source_excerpt_inspected`
- revision: `ee1ab54e1e23630703c483e97408ef3cc67730d0`
- blob SHA: `7a34ba5596d82779617c25b7a96d38f4f6203171`
- 제한: All 43 MEASURED and 22 ROW_TILES entries transcribed in file 06. 42 measured-table entries have timing pairs; one is null. ROW_TILES has no recorded timing. Constants are version-specific policies, not universal hardware specifications.

### S02
- furiosa-ai/furiosa-opt-models
- https://github.com/furiosa-ai/furiosa-opt-models/blob/ee1ab54e1e23630703c483e97408ef3cc67730d0/crates/furiosa-opt-models/src/ops/linear/kernel.rs
- 확인 수준: `source_excerpt_inspected`
- revision: `ee1ab54e1e23630703c483e97408ef3cc67730d0`
- blob SHA: `4c1c3b6143a71792b130ffa9c2155000e81213da`

### S03
- furiosa-ai/furiosa-opt-models
- https://github.com/furiosa-ai/furiosa-opt-models/blob/ee1ab54e1e23630703c483e97408ef3cc67730d0/crates/furiosa-opt-models/src/ops/linear/mod.rs
- 확인 수준: `source_excerpt_inspected`
- revision: `ee1ab54e1e23630703c483e97408ef3cc67730d0`
- blob SHA: `ca2a958d6695da559894eb02eebadb9640f7cafa`

### S04
- furiosa-ai/furiosa-opt-models
- https://github.com/furiosa-ai/furiosa-opt-models/blob/ee1ab54e1e23630703c483e97408ef3cc67730d0/crates/furiosa-opt-models/src/modules/feedforward/glu.rs
- 확인 수준: `source_excerpt_inspected`
- revision: `ee1ab54e1e23630703c483e97408ef3cc67730d0`
- blob SHA: `c6e2b47f97ec6ba6c44211b68ce3b3dcae1f0fe1`
- 제한: Test bodies were inspected, not executed; full test coverage is not asserted.

### S05
- furiosa-ai/furiosa-opt-models
- https://github.com/furiosa-ai/furiosa-opt-models/blob/ee1ab54e1e23630703c483e97408ef3cc67730d0/crates/furiosa-opt-models/src/modules/feedforward/mod.rs
- 확인 수준: `source_excerpt_inspected`
- revision: `ee1ab54e1e23630703c483e97408ef3cc67730d0`
- blob SHA: `b1ffa1ea67d14ce862595eed88ebb7e006d3766d`
- 제한: Composition types do not by themselves establish availability of every leaf implementation.

### S06
- furiosa-ai/furiosa-opt-models
- https://github.com/furiosa-ai/furiosa-opt-models/blob/ee1ab54e1e23630703c483e97408ef3cc67730d0/crates/furiosa-opt-models/src/ops/normalization/mod.rs
- 확인 수준: `source_excerpt_inspected`
- revision: `ee1ab54e1e23630703c483e97408ef3cc67730d0`
- blob SHA: `d0fcb14bd4cce6e59595003e2ab70fc04fa9f9e5`
- 제한: Layout/interface source inspected; individual norm leaf bodies not fully audited.

### S07
- furiosa-ai/furiosa-opt-models
- https://github.com/furiosa-ai/furiosa-opt-models/blob/ee1ab54e1e23630703c483e97408ef3cc67730d0/crates/furiosa-opt-models/src/ops/attention/flash.rs
- 확인 수준: `source_excerpt_inspected`
- revision: `ee1ab54e1e23630703c483e97408ef3cc67730d0`
- blob SHA: `7a8324a52c6824e1b61660bc6edffeeffe41f9d9`
- 제한: Specialized bidirectional attention geometry; not blanket support for causal, arbitrary bias, arbitrary head sizes.

### S08
- furiosa-ai/furiosa-opt-models
- https://github.com/furiosa-ai/furiosa-opt-models/blob/ee1ab54e1e23630703c483e97408ef3cc67730d0/crates/furiosa-opt-models/src/ops/attention/mod.rs
- 확인 수준: `source_excerpt_inspected`
- revision: `ee1ab54e1e23630703c483e97408ef3cc67730d0`
- blob SHA: `1ff4dcc51bd95b115a5a693ea31d0983b5b066c6`
- 제한: The inspected generic HBM/additive-bias overload reaches todo!; do not advertise that overload as implemented.

### S09
- furiosa-ai/furiosa-opt-models
- https://github.com/furiosa-ai/furiosa-opt-models/blob/ee1ab54e1e23630703c483e97408ef3cc67730d0/crates/furiosa-opt-models/src/modules/diffusion/block.rs
- 확인 수준: `source_excerpt_inspected`
- revision: `ee1ab54e1e23630703c483e97408ef3cc67730d0`
- blob SHA: `bde2a583d45881f40eb2ef88d7d1782b96a25d2b`
- 제한: Real composition definitions; full model/leaf execution compatibility not verified.

### S10
- furiosa-ai/furiosa-opt-models
- https://github.com/furiosa-ai/furiosa-opt-models/blob/ee1ab54e1e23630703c483e97408ef3cc67730d0/crates/furiosa-opt-models/src/ops/convolution/mod.rs
- 확인 수준: `source_excerpt_inspected`
- revision: `ee1ab54e1e23630703c483e97408ef3cc67730d0`
- blob SHA: `7396f1cf781f844e1f8cdd4267460e9fe50aab8e`
- 제한: Time-major frames path has implementations; header explicitly warns channel-first signals/images are not implemented in that path.

### S11
- furiosa-ai/furiosa-opt-models
- https://github.com/furiosa-ai/furiosa-opt-models/blob/ee1ab54e1e23630703c483e97408ef3cc67730d0/README.md
- 확인 수준: `source_excerpt_inspected`
- revision: `ee1ab54e1e23630703c483e97408ef3cc67730d0`
- blob SHA: `2570c6478135cf0ea546f808654e59509b8d07d7`
- 제한: Experimental; uses furiosa-opt-preview compiler/std features not yet in the latest release. Not proof of torch 2026.4.0 ABI compatibility.

### S12
- furiosa-ai/furiosa-opt
- https://github.com/furiosa-ai/furiosa-opt/blob/3d43bc9d20f324af60e3006c3f1541938d7f5097/base-template/src/kernel/gemv_kernel.rs
- 확인 수준: `source_excerpt_inspected`
- revision: `3d43bc9d20f324af60e3006c3f1541938d7f5097`
- blob SHA: `9814629d441a1640e480fa9f5414b0b8dc4614b2`
- 제한: Historical pinned revision, not claimed latest; dimensions I=256,J=2048 in example; direct torch interop not established.

### S13
- aws-neuron/nki-library
- https://github.com/aws-neuron/nki-library/blob/ad2f1b921d8e5949fa3b9a186e5f9130269353dc/src/nkilib_src/nkilib/core/mlp/mlp.py
- 확인 수준: `source_excerpt_inspected`
- revision: `ad2f1b921d8e5949fa3b9a186e5f9130269353dc`
- blob SHA: `e1dd9274b73ee6d2d11bbb089ff3392466130f56`
- 제한: Entry signature, documented flow and options inspected. Subkernels are dependencies; not all were inspected.

### S14
- aws-neuron/nki-library
- https://github.com/aws-neuron/nki-library/blob/ad2f1b921d8e5949fa3b9a186e5f9130269353dc/src/nkilib_src/nkilib/core/qkv/qkv.py
- 확인 수준: `source_excerpt_inspected`
- revision: `ad2f1b921d8e5949fa3b9a186e5f9130269353dc`
- blob SHA: `db517e7afbc2a4892869bf95d3658fc795880df9`
- 제한: QKV CTE threshold is upstream policy, not RNGD constant. qkv_cte/qkv_tkg implementation bodies were not fully inspected.

### S15
- aws-neuron/nki-library
- https://github.com/aws-neuron/nki-library/blob/ad2f1b921d8e5949fa3b9a186e5f9130269353dc/src/nkilib_src/nkilib/core/attention/attention_tkg.py
- 확인 수준: `source_excerpt_inspected`
- revision: `ad2f1b921d8e5949fa3b9a186e5f9130269353dc`
- blob SHA: `488142e6cd20fa99d5967b148855e4c94af40832`
- 제한: Decode-oriented API and layouts inspected. NKI engine/memory primitives need RNGD translation.

### S16
- aws-neuron/nki-library
- https://github.com/aws-neuron/nki-library/blob/ad2f1b921d8e5949fa3b9a186e5f9130269353dc/src/nkilib_src/nkilib/experimental/gdn/gdn_block_tkg.py
- 확인 수준: `source_excerpt_inspected`
- revision: `ad2f1b921d8e5949fa3b9a186e5f9130269353dc`
- blob SHA: `1bbbab99becd8570ed282253d45ec84b359b6348`
- 제한: Partial megakernel, decode only; out_proj/all_reduce excluded. Conv and recurrent states returned functionally. HBM intermediates remain.

### S17
- openxla/tokamax
- https://github.com/openxla/tokamax/blob/1dc0149a34b09d7c559c04533029eb550e2c7027/tokamax/_src/ops/gated_linear_unit/api.py
- 확인 수준: `source_excerpt_inspected`
- revision: `1dc0149a34b09d7c559c04533029eb550e2c7027`
- blob SHA: `d40fddd1414f18ed4399ef94bbe4603fbd6bec40`
- 제한: API dispatcher and semantics inspected; does not include final down projection of full MLP. XLA fallback is not evidence of RNGD execution.

### S18
- openxla/tokamax
- https://github.com/openxla/tokamax/blob/1dc0149a34b09d7c559c04533029eb550e2c7027/tokamax/_src/ops/ragged_dot/api.py
- 확인 수준: `source_excerpt_inspected`
- revision: `1dc0149a34b09d7c559c04533029eb550e2c7027`
- blob SHA: `030061722dd7b9be9382e541b4e4f6dc24dbafd5`
- 제한: Entry API inspected; grouped/ragged semantics and optional activation documented. Not a portable RNGD binary.

### S19
- NVIDIA/cutlass
- https://github.com/NVIDIA/cutlass/blob/b2f249acd20392beeb16f5e5a31f4f1a4e38b3bd/examples/37_gemm_layernorm_gemm_fusion/gemm_with_epilogue_visitor.h
- 확인 수준: `source_excerpt_inspected`
- revision: `b2f249acd20392beeb16f5e5a31f4f1a4e38b3bd`
- blob SHA: `914365b03491e1dad2bad69f95c3b8d606bff90c`
- 제한: Inspected epilogue visitor component, not whole example benchmark. Partial layernorm reduction does not mean complete layernorm in one GEMM.

### S20
- NVIDIA/cutlass
- https://github.com/NVIDIA/cutlass/blob/b2f249acd20392beeb16f5e5a31f4f1a4e38b3bd/LICENSE.txt
- 확인 수준: `source_excerpt_inspected`
- revision: `b2f249acd20392beeb16f5e5a31f4f1a4e38b3bd`
- blob SHA: `e971c5d22b9dafa2b83deaedff8350ca7e653d26`
- 제한: Do not apply root BSD license indiscriminately to CuTeDSL subtree.

### S21
- Triton Matrix Multiplication
- https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html
- 확인 수준: `official_documentation_inspected`
- 제한: matmul_kernel: blocked GEMM, stride-aware pointers, grouped program ordering and autotuning; CUDA cache/warp parameters are not RNGD properties.

### S22
- Triton Fused Softmax
- https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html
- 확인 수준: `official_documentation_inspected`
- 제한: softmax_kernel; row-resident reduction/exp/normalization, power-of-two masked tile in this backend; GPU SRAM capacity is not RNGD capacity.

### S23
- Triton Fused Attention
- https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html
- 확인 수준: `official_documentation_inspected`
- 제한: _attn_fwd_inner; FlashAttention-v2 tutorial source embedded in official docs; no GPU timing imported.

### S24
- FlashInfer fused_add_rmsnorm
- https://docs.flashinfer.ai/generated/flashinfer.norm.fused_add_rmsnorm.html
- 확인 수준: `official_documentation_inspected`
- 제한: 0.6.18 documentation; updates residual and input in place. Wrapper-level license/source must be checked before vendoring; algorithm/reference port here.

### S25
- PyTorch fuse_conv_bn_eval
- https://docs.pytorch.org/docs/2.13/generated/torch.nn.utils.fusion.fuse_conv_bn_eval.html
- 확인 수준: `official_documentation_inspected`
- 제한: Both modules eval, BatchNorm running statistics required; API use is not a native RNGD kernel.

### S26
- TensorRT Layer Fusion Catalog
- https://docs.nvidia.com/deeplearning/tensorrt/11.4.1/performance/fusion-catalog.html
- 확인 수준: `official_documentation_inspected`
- 제한: Supported-pattern/constraint reference; not source code for proprietary builder fusion.

### S27
- CUTLASS Efficient GEMM
- https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html
- 확인 수준: `official_documentation_inspected`
- 제한: Hierarchical blocked computation, memory staging, pipeline; GPU execution assumptions must not be transferred as constants.

### S28
- TT-NN matmul
- https://docs.tenstorrent.com/tt-metal/latest/ttnn/ttnn/api/ttnn.matmul.html
- 확인 수준: `official_documentation_inspected`
- 제한: program_config, memory_config, core_grid, output_tile; backend-specific layout constraints and optional fused activation.

### S29
- Tokamax Autotuning and Heuristics
- https://openxla.org/tokamax/autotuning
- 확인 수준: `official_documentation_inspected`
- 제한: Per-op config enumeration, input binding, results serialization/cache. Does not provide RNGD backend.

### S30
- NetsPresso optimization overview
- https://docs.netspresso.ai/docs/stage-2-optimization-pipeline
- 확인 수준: `official_documentation_inspected`
- 제한: Page warns documentation update; insufficient evidence for a reusable implementation of private optimizer.

### S31
- Nota: Quantization to Graph Optimization
- https://blog.nota.ai/insights/netspresso-quantization-graph
- 확인 수준: `official_documentation_inspected`
- 제한: Vendor description of hardware-aware graph/quantization workflow; not a disclosed downloadable kernel source.

### S32
- Hugging Face CLI
- https://huggingface.co/docs/huggingface_hub/package_reference/cli
- 확인 수준: `official_documentation_inspected`
- 제한: Check installed help; use explicit targets and campaign-owned cache directory rather than assume --all.

### S33
- PyTorch benchmark utilities
- https://docs.pytorch.org/docs/main/utils/benchmark.html
- 확인 수준: `official_documentation_inspected`
- 제한: Warm-up, blocked repetition and synchronization concept; NPU completion API must be explicitly supplied.

### S34
- triton-lang/triton
- https://github.com/triton-lang/triton/blob/main/LICENSE
- 확인 수준: `source_excerpt_inspected`
- revision: `main`
- blob SHA: `1d0238e86b1b43e123c9eb136eb0b2c0e1658d63`
- 제한: License blob inspected; commit pin for tutorial source is required before copying. Official doc tutorial source, not tested on RNGD.

### S35
- AWS NKI Library supported kernel reference
- https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/library/api/index.html
- 확인 수준: `official_documentation_inspected`
- 제한: Additional references only; source-inspected entries are S13-S16.

### S36
- ScalingIntelligence/KernelBench
- https://github.com/ScalingIntelligence/KernelBench
- 확인 수준: `prior_conversation_source_review`
- 제한: Reference programs/scenarios, not a catalog of proven RNGD-optimized kernels. Pin a revision before importing; this pack does not bundle source.

### S37
- google-research-datasets/tpu_graphs
- https://github.com/google-research-datasets/tpu_graphs
- 확인 수준: `prior_conversation_source_review`
- 제한: Graph+configuration+runtime data design reference. TPU runtime labels must never become RNGD labels. No pretrained model adoption claimed.

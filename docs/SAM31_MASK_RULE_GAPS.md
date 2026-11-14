# SAM 3.1 단일 이미지 마스크 변환 차단점

3번 서버에서 공식 체크포인트 `daa63191845a41281374e725f4c9e51c7a824460`, 1008×1008 이미지, 텍스트 프롬프트 `bus`로 얻은 결과다. PyTorch 함수화로 제자리 연산 20개를 제거한 뒤의 마지막 기록을 기준으로 삼았다. FX 그래프 사전검사가 기록한 510개는 연산·사유 조합 89개에 속한다. 기존 진단에 기록된 대표 노드, 사유, 재발 횟수를 기준으로 아래 작업 항목에 한 번씩 배정했다. 서로 이어지는 연산이 있으므로 수정 후 실제 감소량은 전체 그래프를 다시 캡처해야 알 수 있다.

| 작업 항목 | 노드 | 진단 그룹 |
|---|---:|---:|
| 빈 기하 프롬프트와 마스크 조립 | 58 | 37 |
| 텍스트 패딩과 어텐션 | 25 | 5 |
| 텐서 배치와 비연속 입력 | 173 | 28 |
| LayerNorm과 FP32 Linear | 55 | 3 |
| 나눗셈과 위치·박스 수학 | 192 | 11 |
| 마스크 헤드의 업샘플·합산·투영 | 4 | 4 |
| 앞선 실패를 따라 발생한 alias | 3 | 1 |
| 합계 | 510 | 89 |

## A. 빈 기하 프롬프트와 마스크 조립

텍스트만 입력하는데도 기하 인코더는 길이 0인 점·박스 텐서를 만들어 투영, grid sampling, 마스크 개수 계산, scatter를 거친다. `linear_193`, `unsqueeze_72`, `slice_11`의 진단은 기존 텐서 계약이 길이 0인 축을 거부한다는 것을 보여 준다. `new_zeros`, `arange_1`, bool 반전이나 정수 합산처럼 같은 분기에 모인 노드도 포함했다. 그룹 안에서 빈 축으로 설명되는 실패와 독립적인 정수 규칙 부족은 재캡처로 구분한다.

- 수정 위치는 `examples/sam31_image_mask.py`의 텍스트 전용 기하 어댑터와 Meta `geometry_encoders.py`의 `concat_padded_sequences` 호출부다. 점·박스·입력 마스크가 없다는 계약하에서 빈 투영과 빈 시퀀스 조립을 제거하고, 실제 남는 CLS 토큰, 마스크, 후속 projection·norm·이미지 cross-attention은 유지한다.
- 빈 입력과 CLS 삽입 전후를 CPU에서 비교한다. 점이나 박스가 들어가는 경로는 해당 최적화 조건에서 제외한다. 재캡처 후에도 남는 정수 리덕션·생성 노드에 실제 필요한 계약만 추가한다.

## B. 텍스트 패딩과 어텐션

첫 차단은 `eq`의 `token_ids.eq(0)`이다. 토큰값이 바뀔 때 패딩 위치도 바뀐다. `masked_fill.Scalar` 16건은 이 종류의 bool 패딩을 점수 공간으로 변환하는 경로다. `baddbmm` 6건은 마스크를 더한 점수 계산이며, 별도로 `matmul_1`의 배치 접두부가 FP32 수축 규칙과 맞지 않는다. `_to_copy_136`은 마스크 또는 정수 변환 경계로 실제 소비자를 확인해야 한다.

- `attention_mask.py`, `static_sdpa.py`에서 정적 모양 int32 입력의 0 비교를 인정하고, 패딩 마스크의 방향과 브로드캐스트를 증명한 뒤 점수에 0 또는 음의 무한대를 적용한다. `baddbmm`는 beta·alpha, 편향의 축, 반올림을 보존하는 경우에만 분해한다. `matmul_1`은 실제 확장 축을 확인해 배치 쌍을 맞춘다.
- 패딩 없음, 일부 패딩, 모두 패딩을 구분해 원래 소프트맥스/출력과 비교한다. 동일 토큰 길이에서 패딩 위치를 바꾸면 출력도 바뀌는지 검사한다.

## C. 텐서 배치와 비연속 입력

`slice` 59건, `view` 34건, `transpose` 17건, `expand` 18건 및 기타 배치 연산 11건을 묶었다. 나머지 34건은 `add`의 비연속 입력이다. 예를 들어 `add_198`이 `transpose_168`에서 실패하고, 뒤의 add가 다시 앞선 add의 비연속 출력을 거부한다. 배치 연산의 일반 오류 메시지만으로는 모든 노드가 같은 복사로 해결되는지 알 수 없다.

- `graph_layout.py::collect_layout`과 `graph_capture.py::materialize_value_inputs`에서 실제 shape·stride·offset 및 여러 소비자를 기록한다. 연속 주소를 보존하는 view는 커널 없이 연결할 수 있는지 검토하고, 전치·브로드캐스트가 실제로 주소 순서를 바꾸는 지점은 값 소비 직전에 한 번만 pack한다.
- 단일 축의 크기가 1인 경우와 stride 0의 확장을 구별한다. ABI 경계에서 순서·dtype을 유지하고, 복사 후 소비자의 실제 계약을 확인한다. 큰 입력의 pack은 독립 축에서 분할할 수 있는 경우에만 타일링한다.

## D. LayerNorm과 FP32 Linear

LayerNorm 37건 중 20건은 연속 FP32 입력 계약, 17건은 ordered LayerNorm의 형태 제한에 걸렸다. 현재 규칙은 행 32개 이상, 정규화 폭 128~1024 및 128 정렬을 요구한다. Linear 18건은 기존 FP32 규칙이 해당 shape·stride를 받아들이지 못해 이후 BF16 경로의 오류가 표시됐다.

- LayerNorm은 C의 배치 수정을 먼저 적용한다. 남는 짧은 행은 각 행이 독립적일 때만 행 패딩 후 crop을 적용한다. 정규화 폭을 바꾸면 평균·분산이 달라질 수 있으므로 폭 제약은 별도 커널로 처리한다. FP32·BF16 경계에서 반올림 차이도 비교한다.
- `fp32_contraction.py::lower_fp32_linears`에서 실패 Linear의 rank·축·dtype·bias를 기록한다. 연속 입력을 행으로 펼칠 수 있으면 기존 타일 계산과 재결합을 사용한다. 내적 K 전체와 dtype을 유지하고 bias 위치를 보존한다. 각 shape 제한이 해소됐는지 확인한 뒤 지원 폭을 넓힌다.

## E. 나눗셈과 위치·박스 수학

`div.Tensor` 53건과 `div.Tensor_mode` 6건은 타입·rounding mode가 다른 경로다. `sin`과 `cos`는 각각 26건이다. BoxRPB의 `sign`, `abs`, `log2`는 각각 12건이며, X/Y 방향과 여러 디코더 층에서 반복된다. `clamp` 24건, `pow.Scalar`·`rsub.Scalar`·`log` 각각 7건도 같은 작업 항목에 넣었으며 실제 수식별로 검증한다.

- 박스 입력에 의존하는 BoxRPB는 `sign(d) * log2(abs(d)+1) / 3`에서 `d`가 이미 8배 스케일된 델타라는 점을 유지한다. 동적 좌표의 sin/cos는 기존 정적 위상 규칙의 입력 증명을 통과하는지 확인하고, 동적이면 범위 및 오차를 검증한 규칙을 따로 사용한다.
- 컴파일 시 확정되는 좌표·정수 인덱스는 고정 상수로 접는다. 나머지는 FP32 나눗셈, 정수 floor/trunc, log 계열을 타입별로 처리한다. 0·부호·clamp 경계와 박스 좌표 끝값으로 검증한다.

## F. 마스크 헤드의 업샘플·합산·투영

`upsample_nearest2d` 1건은 dense layout 계약이, `add_310`은 그 출력의 연속 배치가, `add_311`은 128 MiB 작업 한도가 문제다. 최종 `einsum` 1건은 별도로 식과 차원 계약을 확인해야 한다.

- `nearest_resize.py::nearest_resize_request` 전에 실제 배치를 정규화한다. 정수 배율이 확인되면 기존 채널 타일을 사용하고, 뒤의 큰 add는 두 입력을 같은 범위로 나누고 원래 출력 순서로 결합한다.
- 마스크 투영의 einsum 식이 단순 내적이면 기존 matmul로 연결하고, 축 순서와 배치 브로드캐스트를 보존한다. 최종 검증은 마스크 logits, 원본 해상도에서의 마스크 경계, 박스와 점수까지 비교한다.

## H. 앞선 실패를 따라 발생한 alias

`alias_4`로 시작하는 세 건은 진단에서 명시적으로 `binding_dependency`로 집계됐으며, 상위 텐서 계약이 만들어지지 않았다. 상위 노드 복구 후 다시 검사한다. 배치 관련 173건에는 이러한 의존성으로 명시되지 않은 노드도 포함되므로, 중복 제거는 수정 후 그래프에서 판정한다.

수정 순서는 A의 빈 입력 정리 → B의 패딩/어텐션 계약 → C의 공통 pack → D의 남은 형태 → E의 수학 → F의 마스크 헤드다. 각 변경 후 같은 입력에서 그룹별 감소와 새로 드러나는 실패를 비교한다. 이 분류는 실제 컴파일 성공이나 NPU 수치 통과를 판정하지 않는다.

3번 서버 원본 경로는 `/root/.cache/sam31-validation.SLLLCB/masks-official-functional.fxbx.plan/`이다. `failure-groups.json`에 대표 노드와 호출 위치가 있고 `operator-inventory.json`에 각 노드의 입력·출력 계약이 있다. 아래 표는 원본 89개 진단 그룹과 작업 항목의 매핑이다.

코드 수정에서는 텍스트 전용 어댑터에서 빈 점·박스 경로를 제거하고, 바뀌는 토큰 패딩은 숫자 마스크로 변환한다. 비연속 입력은 값 소비 경계에서 명시적으로 배치하고, 짧은 FP32 LayerNorm에는 정규화 폭을 유지한 행 패딩을 적용한다. 위치 인코딩은 고정 주파수 표와 범위를 증명한 동적 위상으로 나눈다. 마스크 헤드에는 정수 배율 업샘플, 같은 모양의 대형 점별 연산 분할, 픽셀 축 투영 분할을 연결한다. 일반 동적 거듭제곱·반올림 나눗셈은 여전히 별도 규칙이 필요하다. 아래 89개 그룹은 수정 전 기록이다.

## 2026-11-14 검증 결과

3번 서버의 Python 3.11.18, Torch 2.10.0+cpu, `furiosa-tcc 2026.4.1`, `furiosa-torch 2026.4.0`에서 SAM 3.1 공식 체크포인트와 같은 1008×1008 이미지, 프롬프트 `bus`로 재캡처했다. 미해결 노드는 **510개 → 75개**, 연산·사유 그룹은 **89개 → 30개**였다. 전체 FXBX는 사전검사에서 `EXECUTION_RULE_GAP`으로 중단됐다. 전체 모델의 컴파일, 성능, 마스크 수치는 아직 확인할 수 없다.

| 검증 대상 | 결과 |
| --- | --- |
| FuryNo5 변경 연관 회귀 테스트 | 209개 통과, 1개 건너뜀 |
| 기존 소형 FXBX 대조군 | 6회 통과, 회당 NPU Task 단계 1개 |
| 동적 토큰 마스크 `[1,32]` → `[1,33]` | 재생 4회 통과, 회당 2개 단계. 첫 시도는 Task 2개와 일치한 출력이 있었으나 프로파일러가 실행 구간을 누락했다. |
| FP32 점수 계산 `[6,1,200,256] × [1,256,1]` | 4회 통과, 회당 5개 단계 |
| 짧은 FP32 LayerNorm `[1,1,256]` | 4회 통과, 회당 225개 단계 |

격리 검증에는 생성한 입력과 변경 입력을 사용했다. CPU PyTorch 기준으로 `atol=3e-5`, `rtol=3e-5`에서 비교했고, 통과한 호출에서 CPU 폴백과 런타임 컴파일은 모두 0건이었다. fxbX에서 기존 8,088,433바이트 생산자 메타데이터와 실행 단계 33,001개도 오프라인으로 읽었다.

| 남은 연산 | 노드 | 대표 사례 |
| --- | ---: | --- |
| `add` | 27 | `add`의 절대 위치 임베딩 입력은 `[1,72,72,1024]`, stride `[5308416,72,1,5184]`다. `add_302`는 NCHW 연속 텐서와 channels-last 업샘플 결과를 합산한다. |
| `layer_norm` | 19 | `layer_norm_125`의 FP32 입력은 `[1,5184,256]`, stride `[1327104,1,5184]`다. 기존 ordered 규칙은 연속 FP32 입력을 요구한다. |
| `linear` | 12 | `linear_286`은 어텐션 입력 `[5184,1,256]`, stride `[1,1327104,5184]`를 FP32 가중치 `[256,256]`에 투영한다. 연속 FP32 규칙을 타지 못하고 BF16 전용 경로의 거절이 보고됐다. |
| `permute`, `slice`, `transpose`, `view` | 13 | 첫 실패 `permute_2`는 `vitdet.py:987`의 위치 임베딩 합산 직전이다. `transpose_167`은 `encoder.py:426`의 `[1,256,5184]` → `[1,5184,256]` 변환이다. |
| `sum` | 2 | `model_misc.py:772`의 텍스트 풀링. `sum_1`은 FP32 `[33,1,1]`, stride `[1,33,1]`을 축약한다. |
| `alias` | 2 | 한 건은 상위 바인딩 누락이다. `alias_6`은 `[1,200,288,288]`의 크기 1인 배치 축 stride가 `16588800`과 `82944`로 달라진 경계다. |

재현에는 `examples/sam31_image_mask.py`를 `--build` 없이 실행한다. 입력은 고정 Meta 소스, 공식 체크포인트, `bus.jpg`, `bus`이며 결과 경로는 기존 산출물과 겹치지 않게 지정한다. 서버 3의 `/root/.cache/sam31-verify-20261114.p6RtxO/`에 사전검사의 `mask.fxbx.plan/failure-groups.json`, 회귀 테스트 `pytest-retry.log`, 격리 재현 `focused.py`, 각 독립 재생의 `replay.json`과 원본 trace를 보관했다.

| 작업 항목 | 대표 노드 | 연산 | 건수 | 원본 사유 |
|---|---|---|---:|---|
| A | `new_zeros` | `aten.new_zeros.default` | 2 | no public EDF region rule |
| A | `zeros_1` | `aten.zeros.default` | 6 | no public EDF region rule |
| A | `ones_1` | `aten.ones.default` | 1 | no public EDF region rule |
| A | `linear_193` | `aten.linear.default` | 3 | positive static dimensions required |
| A | `mul_256` | `aten.mul.Tensor` | 1 | unsqueeze_72: positive static dimensions required |
| A | `sub_64` | `aten.sub.Tensor` | 1 | mul_256: positive static dimensions required |
| A | `grid_sampler` | `aten.grid_sampler.default` | 1 | no public EDF region rule |
| A | `add_178` | `aten.add.Tensor` | 1 | linear_193: positive static dimensions required |
| A | `unbind_32` | `aten.unbind.int` | 1 | no public EDF region rule |
| A | `getitem_96` | `<built-in function getitem>` | 2 | no public EDF region rule |
| A | `mul_257` | `aten.mul.Tensor` | 1 | view_660: positive static dimensions required |
| A | `mul_258` | `aten.mul.Tensor` | 1 | view_661: positive static dimensions required |
| A | `floor_divide` | `aten.floor_divide.default` | 1 | no public EDF region rule |
| A | `stack_64` | `aten.stack.default` | 1 | sin: positive static dimensions required |
| A | `stack_65` | `aten.stack.default` | 1 | sin_1: positive static dimensions required |
| A | `cat` | `aten.cat.default` | 1 | view_664: positive static dimensions required |
| A | `add_179` | `aten.add.Tensor` | 1 | add_178: positive static dimensions required |
| A | `embedding_1` | `aten.embedding.default` | 1 | ones_1: positive static dimensions required |
| A | `add_180` | `aten.add.Tensor` | 1 | embedding_1: positive static dimensions required |
| A | `new_empty` | `aten.new_empty.default` | 1 | no public EDF region rule |
| A | `bitwise_not` | `aten.bitwise_not.default` | 5 | no public EDF region rule |
| A | `sum_1` | `aten.sum.dim_IntList` | 1 | bitwise_not: positive static dimensions required |
| A | `sum_2` | `aten.sum.dim_IntList` | 1 | bitwise_not_1: positive static dimensions required |
| A | `add_181` | `aten.add.Tensor` | 3 | pointwise requires BF16/FP32; int32 needs an explicit cast or nonscalar mixed add/sub/mul |
| A | `arange_1` | `aten.arange.default` | 2 | arange requires a positive bounded static end |
| A | `repeat` | `aten.repeat.default` | 2 | no public EDF region rule |
| A | `ge` | `aten.ge.Tensor` | 2 | no public EDF region rule |
| A | `copy` | `aten.copy.default` | 1 | zeros_4: positive static dimensions required |
| A | `add_182` | `aten.add.Tensor` | 1 | repeat_1: positive static dimensions required |
| A | `scatter` | `aten.scatter.src` | 2 | no public EDF region rule |
| A | `sum_3` | `aten.sum.dim_IntList` | 1 | bitwise_not_2: positive static dimensions required |
| A | `sum_4` | `aten.sum.dim_IntList` | 3 | reduction needs positive static dense BF16/FP32 tensors |
| A | `slice_11` | `aten.slice.Tensor` | 1 | empty layout outputs are not qualified |
| A | `copy_1` | `aten.copy.default` | 1 | slice_11: positive static dimensions required |
| A | `slice_scatter` | `aten.slice_scatter.default` | 1 | copy_1: positive static dimensions required |
| A | `cat_1` | `aten.cat.default` | 1 | zeros_7: positive static dimensions required |
| A | `cat_2` | `aten.cat.default` | 1 | zeros_8: positive static dimensions required |
| B | `eq` | `aten.eq.Scalar` | 1 | no public EDF region rule |
| B | `masked_fill` | `aten.masked_fill.Scalar` | 16 | no public EDF region rule |
| B | `baddbmm` | `aten.baddbmm.default` | 6 | no public EDF region rule |
| B | `_to_copy_136` | `aten._to_copy.default` | 1 | pointwise requires BF16/FP32; int32 needs an explicit cast or nonscalar mixed add/sub/mul |
| B | `matmul_1` | `aten.matmul.default` | 1 | FP32 vector contraction requires equal batch prefixes and matching K |
| C | `slice_6` | `aten.slice.Tensor` | 59 | no public EDF region rule |
| C | `permute_148` | `aten.permute.default` | 4 | no public EDF region rule |
| C | `view_659` | `aten.view.default` | 34 | no public EDF region rule |
| C | `transpose_145` | `aten.transpose.int` | 17 | no public EDF region rule |
| C | `unsqueeze_72` | `aten.unsqueeze.default` | 6 | no public EDF region rule |
| C | `squeeze_24` | `aten.squeeze.dim` | 1 | no public EDF region rule |
| C | `expand` | `aten.expand.default` | 18 | no public EDF region rule |
| C | `add_186` | `aten.add.Tensor` | 3 | permute_148: explicit packing required for noncontiguous tensors |
| C | `add_197` | `aten.add.Tensor` | 6 | transpose_169: explicit packing required for noncontiguous tensors |
| C | `add_198` | `aten.add.Tensor` | 1 | transpose_168: explicit packing required for noncontiguous tensors |
| C | `add_199` | `aten.add.Tensor` | 1 | add_198: explicit packing required for noncontiguous tensors |
| C | `add_200` | `aten.add.Tensor` | 1 | add_199: explicit packing required for noncontiguous tensors |
| C | `add_202` | `aten.add.Tensor` | 1 | add_200: explicit packing required for noncontiguous tensors |
| C | `add_203` | `aten.add.Tensor` | 1 | add_202: explicit packing required for noncontiguous tensors |
| C | `add_204` | `aten.add.Tensor` | 1 | add_203: explicit packing required for noncontiguous tensors |
| C | `add_206` | `aten.add.Tensor` | 1 | add_204: explicit packing required for noncontiguous tensors |
| C | `add_207` | `aten.add.Tensor` | 1 | add_206: explicit packing required for noncontiguous tensors |
| C | `add_208` | `aten.add.Tensor` | 1 | add_207: explicit packing required for noncontiguous tensors |
| C | `add_210` | `aten.add.Tensor` | 1 | add_208: explicit packing required for noncontiguous tensors |
| C | `add_211` | `aten.add.Tensor` | 1 | add_210: explicit packing required for noncontiguous tensors |
| C | `add_212` | `aten.add.Tensor` | 1 | add_211: explicit packing required for noncontiguous tensors |
| C | `add_214` | `aten.add.Tensor` | 1 | add_212: explicit packing required for noncontiguous tensors |
| C | `add_215` | `aten.add.Tensor` | 1 | add_214: explicit packing required for noncontiguous tensors |
| C | `add_216` | `aten.add.Tensor` | 1 | add_215: explicit packing required for noncontiguous tensors |
| C | `add_218` | `aten.add.Tensor` | 1 | add_216: explicit packing required for noncontiguous tensors |
| C | `add_219` | `aten.add.Tensor` | 1 | add_218: explicit packing required for noncontiguous tensors |
| C | `add_220` | `aten.add.Tensor` | 1 | add_219: explicit packing required for noncontiguous tensors |
| C | `add_231` | `aten.add.Tensor` | 7 | transpose_254: explicit packing required for noncontiguous tensors |
| D | `layer_norm_114` | `aten.layer_norm.default` | 20 | ordered LayerNorm requires contiguous frozen FP32 metadata |
| D | `layer_norm_115` | `aten.layer_norm.default` | 17 | ordered plan requires >=32 rows, width128..1024 aligned to128 and <=64 MiB |
| D | `linear_200` | `aten.linear.default` | 18 | BF16 required; implicit casts are forbidden |
| E | `div` | `aten.div.Tensor` | 53 | no public EDF region rule |
| E | `pow_1` | `aten.pow.Scalar` | 7 | no public EDF region rule |
| E | `sin` | `aten.sin.default` | 26 | no public EDF region rule |
| E | `cos` | `aten.cos.default` | 26 | no public EDF region rule |
| E | `div_3` | `aten.div.Tensor_mode` | 6 | no public EDF region rule |
| E | `sign` | `aten.sign.default` | 12 | no public EDF region rule |
| E | `abs_1` | `aten.abs.default` | 12 | no public EDF region rule |
| E | `log2` | `aten.log2.default` | 12 | no public EDF region rule |
| E | `clamp` | `aten.clamp.default` | 24 | no public EDF region rule |
| E | `rsub` | `aten.rsub.Scalar` | 7 | no public EDF region rule |
| E | `log` | `aten.log.default` | 7 | no public EDF region rule |
| F | `upsample_nearest2d` | `aten.upsample_nearest2d.vec` | 1 | nearest resize requires positive dense static input and output tensors |
| F | `add_310` | `aten.add.Tensor` | 1 | upsample_nearest2d: explicit packing required for noncontiguous tensors |
| F | `add_311` | `aten.add.Tensor` | 1 | pointwise working-set budget exceeds 128 MiB |
| F | `einsum` | `aten.einsum.default` | 1 | no public EDF region rule |
| H | `alias_4` | `aten.alias.default` | 3 | upstream tensor binding unavailable |

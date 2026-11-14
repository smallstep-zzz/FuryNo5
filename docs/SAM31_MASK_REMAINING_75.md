# SAM 3.1 마스크 그래프의 남은 75개 노드

## 수정 후 검증

3번 서버에서 같은 공식 체크포인트와 1008×1008 `bus.jpg`, 프롬프트 `bus`로 다시 실행했다. 전체 마스크 그래프 사전검사를 통과했고, 미해결 노드는 **75개에서 0개**로 줄었다. 실행 영역은 196,794개, 고유 커널은 2,209종이다.

회귀 테스트는 105개 통과, 1개 건너뜀이었다. 건너뛴 테스트는 현재 PyTorch가 CPU BF16→FP32 변환을 `aten._to_copy.default` 이외의 연산으로 캡처하는 경우에 해당한다. 배치 변환·축약·0 마스크를 묶은 소형 FXBX는 NPU에서 4회 모두 CPU 기준과 `atol=3e-5`, `rtol=3e-5` 이내로 일치했다. 공식 trace에서 매회 NPU 단계 6개와 CPU 폴백 0건을 확인했다.

전체 모델은 `get_abs_pos`의 FP32 `[1,577,1024]` 위치 임베딩을 변환하는 EDF에서 컴파일이 중단됐다. CLS 제거 → 24×24 reshape → NCHW 전치 → 96×96 반복 → 높이 72 자르기·복사 → 폭 72 자르기·복사를 한 커널로 생성한 경우다. `furiosa-tcc 2026.4.1`은 `prelower → postlower`에서 993초를 쓴 뒤 `ldfg → cdfg`에서 `Inconsistent tensor group offsets for T142 and T130`을 반환했다. 다음 `[1,72,72,1024]` 덧셈의 EDF는 캐시에서 컴파일 성공이 확인됐다. 고정 1008×1008 어댑터에서 공식 `get_abs_pos`로 체크포인트의 72×72 위치표를 한 번 미리 계산해 FP32 외부 가중치로 바인딩하면 해당 변환의 런타임 컴파일을 피할 수 있다. 전체 FXBX는 생성되지 않았다.

3번 서버의 `/root/.cache/sam31-verify75.b8fupj/`에 `mask.fxbx.plan/preflight.json`, `tests.log`, `layout-probe.fxbx.verified/replay.json`, `build.log`를 보관했다. 정확한 실패 커널 캐시 키는 `7c36ee69a5eab6840da14f108e222a03b10de8639c25dc9d143a15dea69fa81f`다.

`examples/sam31_image_mask.py`는 공식 체크포인트를 검증한 뒤 `get_abs_pos`로 72×72 위치표를 계산한다. 기존 CLS와 가중치 이름을 보존하고 1008×1008 입력 계약을 확인한다. 3번에서 동일한 CPU 조건으로 공식 위치표와 수정 전후의 마스크·박스·점수가 비트 단위로 일치했다. 전체 사전검사는 미해결 노드 0개, 실행 영역 196,793개, 고유 커널 2,209개로 통과했다. 사전검사 결과는 `/root/.cache/sam31-posfix.aJY63p/mask.fxbx.plan/`에 있다. 수정 후 전체 SDK 컴파일과 NPU 재생은 별도 검증이 필요하다.

## 수정 전 실패 분석

기준은 3번 서버의 공식 SAM 3.1 체크포인트 `daa63191845a41281374e725f4c9e51c7a824460`, 1008×1008 `bus.jpg`, 프롬프트 `bus` 사전검사다. `failure-groups.json`은 30개 그룹, `operator-inventory.json`은 실패 표시가 있는 노드 75개를 기록한다. 아래 분류는 노드의 최초 오류 문자열과 실제 입출력 shape·stride를 대조해 작성했다. 모두 사전검사 실패다. 해당 노드의 SDK 컴파일 또는 NPU 실행 실패를 관측한 것은 아니다.

| 순서 | 수정 단위 | 노드 | 원본 그룹 |
| --- | --- | ---: | --- |
| A | ViT 절대 위치 임베딩의 전치 → 덧셈 | 2 | permute 그룹 1개를 E와 공유, add 그룹 1개 |
| B | 인코더 잔차와 디코더 K/V 입력의 공통 배치 | 57 | transpose 1, LayerNorm 1, 잔차 add 18, 디코더 add 1개를 E와 공유, Linear 1 |
| C | presence 토큰용 0 마스크의 shape 참조 | 6 | slice 1 |
| D | 텍스트 풀링의 크기 1인 축 stride | 2 | sum 1 |
| E | 픽셀 디코더의 NHWC → NCHW 연결 | 7 | permute·디코더 add 공유 그룹, alias·view·upsample 뒤 add 각 1 |
| F | 최종 마스크 출력의 크기 1인 축 stride | 1 | alias 1 |
| 합계 | 공유 그룹은 한 번만 집계 | 75 | 30 |

## A. 절대 위치 임베딩 2개

- 노드는 `permute_2`, `add`. Meta `vitdet.py:987`의 `x + get_abs_pos(...)`에서 최초 실패한다.
- 전치는 FP32 `[1,1024,72,72]` / stride `[5308416,5184,72,1]`을 `[1,72,72,1024]` / `[5308416,72,1,5184]`으로 바꾼다. add의 다른 입력은 이미 같은 shape의 연속 배치다. 두 입력의 주소 순서가 다르고, 일반 점별 EDF는 연속 입력을 요구한다.
- 수정 후보는 `graph_capture.py::materialize_value_inputs`와 `graph_layout.py::collect_layout`. 캡처에서 전치 원본과 소비자가 적격인데 pack이 생기지 않는 이유를 `tclmachine_layout_skip_reason`과 실제 users로 확인한다. 그런 다음 전치와 연속 복사를 하나의 기존 layout EDF로 계획하고 결과를 add에 연결한다. 공유 소비자가 있다면 값만 읽는 경로를 별도로 분기하고 다른 사용자의 stride 계약을 유지한다.
- 축소 재현은 위 NCHW 입력을 `permute(0,2,3,1)` 한 뒤 같은 shape의 연속 FP32 텐서에 더한다. 전치 축을 섞어도 차이가 드러나도록 위치마다 다른 값을 사용한다. 결과의 shape·dtype·값을 원래 Torch와 비교한다.

## B. 인코더·디코더 공통 배치 57개

- 시작 노드 `transpose_167`은 `encoder.py:426`의 입력 준비에서 `[1,256,5184]` / `[1327104,5184,1]`을 `[1,5184,256]` / `[1327104,1,5184]`으로 바꾼다. `add_191`의 결과가 그 stride를 따라가고, 후속 잔차 덧셈과 LayerNorm 입력에서 같은 계약이 반복된다. 두 번째 경계 `transpose_253`은 `[5184,1,256]` / `[1,1327104,5184]`을 디코더 쪽에 전달한다.
- 잔차 add 18개는 `191–193,195–197,199–201,203–205,207–209,211–213`이다. LayerNorm 19개는 `layer_norm_125–142`와 `layer_norm_185`다. 디코더 add 6개는 `add_224,238,252,266,280,294`이며 `decoder.py:184`의 `with_pos_embed(memory, memory_pos)`에서 나타난다. 같은 진단 그룹의 `add_301`은 E에 배정했다.
- Linear 12개는 `linear_286/287,311/312,336/337,361/362,386/387,411/412`이다. `model_misc.py:699`의 어텐션 투영에서 FP32 `[5184,1,256]` 입력을 FP32 `[256,256]` 가중치와 결합한다. 현재 FP32 타일 경로가 비연속 입력을 건너뛰어 이후 BF16 경로의 오류가 출력된다. BF16 변환을 추가하면 원래 수치 계약이 달라진다.
- 첫 수정 후보는 `examples/sam31_image_mask.py::prepare_single_scale`과 `graph_capture.py::materialize_value_inputs`. 어댑터에 이미 `.contiguous()`가 있으므로 이를 다시 추가하기 전에 최종 FX에서 남은 clone과 분기점, pack이 거절된 정확한 경계를 확인한다. `transpose_167`과 디코더 전환 지점에서 재사용 가능한 연속 값을 만들고 `add` 이후 메타데이터를 전파한다. 기대 stride는 각각 `[1327104,256,1]`, `[256,256,1]`이다. `execution_plan.py::export_model`에서 실제 pack이 `lower_fp32_linears` 전에 적용되는지 확인한다. pack 후에도 Linear가 실패하면 `fp32_contraction.py::lower_fp32_linears`에서 실제 타일 예산과 출력 계약을 따로 진단한다.
- 축소 재현은 `transpose → (add → LayerNorm) × 2 → transpose → add → FP32 Linear`다. 토큰 축 5184와 채널 폭 256을 유지한다. 값 소비 분기와 원래 view를 유지해야 하는 분기를 함께 만들어 공유 packing의 적용 범위를 확인한다. 전체 재캡처 후에는 57개를 해결된 것으로 미리 계산하지 말고 원래 노드의 후속 소비자와 새 그룹을 대조한다.

## C. presence 토큰용 0 마스크 6개

- 노드는 `slice_16,29,42,55,68,81`. Meta `decoder.py:173`의 `torch.zeros_like(cross_attn_mask[:, :1, :])`다. FP32 `[8,200,5184]` / stride `[1036800,5184,1]`에서 `[8,1,5184]` / `[1036800,5184,1]`을 만든다. 첫 query 슬라이스는 head 사이에 간격이 남는다.
- 이 구문에서 슬라이스 값은 0 마스크에 사용되지 않는다. `prepared_constants.py::metadata_full_request` 또는 `execution_plan.py`의 상수 준비에서 shape·dtype·device와 layout을 증명한 뒤, 같은 shape의 0을 만들고 **다른 사용자가 없는** 슬라이스를 제거하는 경로를 우선 검토한다. 모델 어댑터에서 정적 shape로 0을 직접 생성하는 방식도 축소 재현에 쓸 수 있다. 실제 cross-attention bias 및 동적으로 바뀌는 박스 위치값은 그대로 전달한다.
- 재현은 같은 입력으로 `zeros_like(x[:, :1, :])`를 만든 다음 원래 마스크와 query 축으로 결합한다. 입력값이 달라져도 첫 행은 0이고 나머지 행의 값과 순서는 변하지 않아야 한다.

## D. 텍스트 풀링 2개

- `sum_1`, `sum_2`는 `model_misc.py:772`의 `mean_pool_text`. FP32 입력은 `[33,1,1]` / `[1,33,1]`, `[33,1,256]` / `[256,8448,1]`이다. 출력은 `[1,1]`, `[1,256]`. 크기 1인 축에는 두 번째 위치가 없으므로 해당 축 stride 차이는 접근 주소를 바꾸지 않는다.
- `reduction_rules.py::build_reduction`의 정확한 stride 튜플 검사에서 거절된다. 크기 1인 축을 제외한 모든 stride가 연속 기대값과 일치하는 경우만 허용하거나, 소비 직전에 입력 계약을 정규화한다. `compile_reduction`과 실제 EDF ABI, 실행 계획 입력 바인딩에 같은 규칙을 적용할 수 있는지 함께 확인한다. 크기가 2 이상인 축에서 stride가 어긋나는 경우와 브로드캐스트 stride 0은 기존처럼 구별한다.
- 33개 토큰에서 padding 없음, 일부 padding, 모두 padding을 구분해 분모·분자와 최종 풀링을 각각 비교한다. CLS 포함 여부는 기존 그래프 계약을 따른다.

## E. 픽셀 디코더 배치 7개

- 순서는 `add_301 → permute_186 → alias_5 → view_1053 → permute_default_3313 → NHWC의 H/W 반복 → upsample_nearest2d(기록상 최종 permute) → add_302`이다. `alias_5`의 진단은 상위 바인딩 누락이다. `view_1053`은 `[1,256,5184]` / `[1327104,1,256]`을 `[1,256,72,72]` / `[1327104,1,18432,256]`으로 해석한다.
- `nearest_resize.py::lower_channels_last_nearest_resize`는 이미 NHWC 반복을 생성했다. 마지막 permute 결과는 `[1,256,144,144]` / `[5308416,1,36864,256]`이지만 `maskformer_segmentation.py:223`에서 더하는 `curr_fpn`은 `[5308416,20736,144,1]`이다. 이 실패는 보간 방식보다 두 배치가 합류하는 경계에 있다.
- 먼저 B의 수정이 `add_301`과 상위 바인딩까지 해결하는지 본다. 남으면 `graph_layout.py::collect_layout`에서 permute·alias·view를 같은 값 순서로 합칠 수 있는지 확인하고, resize 이후에는 기존 layout EDF로 NCHW 연속 값을 만들어 add에 넘긴다. 양쪽을 NHWC로 유지하는 방식은 뒤의 Conv2d/GroupNorm까지 계약이 맞는 경우에만 검토한다.
- 축소 재현은 FP32 `[1,256,72,72]` channels-last 입력을 144×144로 nearest 2배 확대해 NCHW 연속 입력과 합산한다. 채널·행·열별 다른 값으로 복제와 순서를 점검한다. 288×288 후속 경로도 기존 분할 join 예산을 유지하는지 확인한다.

## F. 출력 alias 1개

- `alias_6`의 마스크 출력 FP32 `[1,200,288,288]`에서 입력 stride `[16588800,82944,288,1]`과 출력 stride `[82944,82944,288,1]`은 배치 축에서만 다르다. `graph_output_contractions.py::lower_mask_projections`가 투영을 바꾼 뒤 기존 alias 메타데이터와 맞지 않는 사례다. `execution_plan.py::_bind_value_alias`는 shape·dtype·stride·offset의 완전 일치를 요구한다.
- 투영 rewrite 이후 메타데이터를 갱신하고, 출력 계약은 adapter의 연속 출력 정책으로 명시한다. 또는 크기 1인 축의 stride 차이만 주소가 동일하다고 증명해 바인딩을 공유하면서 계획의 출력 stride를 실제 EDF 계약과 일치시킨다. 크기 2 이상인 축, storage offset 차이, mutation/상태 출력의 가드는 유지한다.
- 축소 재현은 같은 두 stride를 갖는 단일 배치 마스크 투영과 alias 출력이다. 마지막에 마스크의 실제 저장 순서와 fxbX의 출력 메타데이터를 함께 확인한다.

## 재현 기록과 완료 기준

3번 서버 `/root/.cache/sam31-verify-20261114.p6RtxO/mask.fxbx.plan/`의 `failure-groups.json`, `operator-inventory.json`, `preflight.json`을 사용했다. Python 3.11.18, Torch 2.10.0+cpu, `furiosa-tcc 2026.4.1`, `furiosa-torch 2026.4.0`이다. 전체 재현 입력과 공식 체크포인트 설정은 [이전 검증 기록](SAM31_MASK_RULE_GAPS.md)에 있다.

수정 시에는 위 축소 그래프의 원본 Torch 값과 실행 계획 계약을 먼저 대조한다. 이후 동일 공식 입력으로 사전검사 → FXBX 컴파일 → 독립 fxbX 재생 순으로 확인한다. 마지막에는 마스크·박스·점수의 CPU 기준 비교, 공식 NPU trace, CPU 폴백 및 재컴파일 0건을 각각 기록한다. 이번에는 기존 기록을 읽고 문서만 추가했다.

## 컴파일 이후 자동 튜닝

FuryNo5의 `tplmachine.continuous_tuning.tune()`은 기존 빌드가 끝나기를 기다린다. 시간대가 있는 `until`을 넘기면 해당 시각 이후 새 라운드를 시작하지 않는다. 다른 프로세스에서 `request_stop(directory)`를 호출하면 현재 라운드를 마치고 종료하며 예약 시각을 취소한다. 두 라운드 연속으로 2%를 넘는 개선이 없으면 종료한다. `progress.json`에 상태, 후보 이력, 검증된 최선 패키지 경로를 기록한다.

SAM 3.1의 `examples/sam31_continuous_tuning.py watch`에는 FXBX 경로, CPU 기준 출력, 커널 캐시 루트를 넘긴다. 진행 중인 빌드는 `--pid-file <빌드 PID 파일>`을 추가한다. 시간 제한은 `--until '2026-11-15T09:00:00+09:00'`처럼 지정한다. NPU 사용권을 기다리는 시간에는 개선 실패 횟수가 올라가지 않는다.

1. 같은 입력을 재생해 CPU 기준과 마스크·박스·점수를 비교한다. 공식 NPU trace에서 커널별 누적 Task 시간을 집계한다. 전체 속도 비교에는 프로파일러를 끈 세 번의 완료 호출 중앙값을 쓴다.
2. 시간이 많이 드는 후보 중 FP32 행렬곱의 실행 방식, 동일 shape FP32 점별 연산의 평탄화, 배치 변환의 중복 순열·복사를 검토한다. 후보 하나만 컴파일한다. 기존 EDF와 후보 EDF를 같은 재현 입력에서 교차 측정하고 CPU 출력·ABI·공식 NPU trace를 확인한다.
3. 분리 실행에서 2%를 넘게 개선된 경우에만 나머지 EDF를 재사용해 전체 FXBX 후보를 패키징한다. 모델 전체를 재캡처하거나 다시 컴파일하지 않는다. 전체 패키지도 수치·trace와 지연시간 기준을 통과해야 이후 라운드의 기준으로 쓰인다.

새 빌드는 `*.fxbx.plan/kernel-recipes.json`에 EDF 해시와 변환 규칙을 기록한다. 이미 빌드 중인 패키지는 캐시에서 EDF 해시, SDK, 컴파일러가 일치하는 레시피를 찾는다. 기존 레이아웃 캐시에는 변환 목록이 없어서 해당 레이아웃은 다음 빌드부터 후보로 사용할 수 있다.

### 학습과 외부 호출

`watch --training-data <디렉터리>`로 검증된 커널 쌍을 모은다. 기본 위치는 지정한 커널 캐시의 `kernel-training`이다. 같은 입력과 장치에서 원본과 후보를 각각 6번 교차 측정하고, 느리거나 비슷한 후보도 수치·ABI·trace를 통과하면 기록한다. SQLite와 trace 원본을 같은 디렉터리에 보관한다. 학습은 변동이 큰 측정 세트를 제외하고 교차 측정별 로그 속도비의 중앙값을 사용한다. 컴파일 실패, CPU 폴백, trace 누락, 수치 실패에는 속도 레이블을 만들지 않는다.

FuryNo5 저장소 루트에서 `python -m pip install -e '.[fxb]'`로 준비한다. 기존 패키지와 공식 실행 trace가 있으면 전체 모델을 다시 실행하지 않고 학습 데이터만 추가할 수 있다.

```bash
python -m examples.sam31_continuous_tuning collect /path/to/run \
  --baseline /path/to/model.fxbx --trace /path/to/forward.trace.json \
  --artifact-root /path/to/artifacts --training-data /path/to/kernel-training --limit 32
```

```bash
python -m examples.sam31_continuous_tuning train /path/to/kernel-training \
  --baseline /path/to/model.fxbx --output /path/to/ranker
```

학습에는 FuryBoost Python 패키지가 필요하다. 새 튜닝에 `watch --ranker /path/to/ranker`를 넘기면 학습에 쓰지 않은 shape 계약에서 상수 기준보다 오차가 낮고 SDK·장치·클럭 설정이 일치하는 모델을 후보 순위에 반영한다. 학습에 나온 연산과 shape 범위에서 점수를 산출한다. 전환 대상은 미리 측정한 후보와 동일한 ABI여야 하고 실제 속도·수치 검증을 통과해야 한다. 외부 Python 호출자는 `tplmachine.kernel_tuning_data`의 수집·학습·로드 함수와 `tplmachine.continuous_tuning`의 실행·중지 함수를 이용할 수 있다.

### 25번 서버 검증

`furiosa-torch`와 `furiosa-tcc` 2026.4.0에서 FP32 행렬곱과 점별 연산의 실측을 모았다. 호출별 NPU 추적이 불완전한 기록 19건을 제외했다. 최종 데이터는 43건, 고유 커널 계약 42개다. 학습에 32개, 검증에 10개를 배정했다. 학습된 범위 안에 있는 검증 계약 8개에서 FuryBoost의 로그 속도비 평균절대오차는 0.0174, 학습 중앙값 기준은 0.0130이었다. 후보 순위에는 기존 NPU trace를 사용한다.

FP32 `[8,8,272]` 덧셈은 원본과 평탄화 후보 모두 CPU 출력과 비트 일치했고 CPU 폴백은 0건이었다. 분리 커널은 63.99µs에서 59.50µs로 줄었다. EDF를 바꾼 단일 연산 FXBX의 완료 요청 중앙값은 537.61µs에서 533.09µs로 줄어 2% 채택 기준에 미달했다. 새 내보내기가 패키지와 같은 EDF 해시를 가진 `kernel-recipes.json`을 작성하는 것도 확인했다.

25번 `/root/.cache/furyno5-pair25-mkwq6o/`에 `training-verified/`, `prior-final25/prior.json`, `add-8-8-272/linked-replay25.json`을 보관했다.

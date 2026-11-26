# Qwen3-VL 일반 그래프 포팅: 확인 범위

대상은 실제 `furiosa-ai/Qwen3-VL-2B-Instruct` 체크포인트이며, 고정 프로필은 이미지 128×128 한 장과 프롬프트 40토큰입니다. FHA의 `examples/qwen3_vl/`에 전체 캡처 및 분할 재현기가 있습니다. **전체 VLM의 NPU 실행이나 완성된 fxbX를 확보한 결과가 아닙니다.**

## 이번 코드의 역할

- `direct_runtime.prepare_model`은 frozen ExportedProgram을 다시 캡처하지 않고 받아 기존 BF16 파라미터 캐스팅 정책을 유지합니다. 실제 작은 BF16 Linear retained graph는 SDK 2026.4.0에서 CPU 기준 max_abs 0.0, NPU 작업 2개, CPU 경로 0건으로 실행했습니다. 이것은 API 경계의 확인입니다.
- `coarse_partition.partition_exported(..., bind_static_state=True)`는 분할 루트의 frozen get_attr만 원래 Parameter/Buffer로 바인딩합니다. 입력 활성값을 상수화하지 않으며 상태를 복사하지 않습니다. 기본값 False로 기존 호출을 유지합니다. 원본·분할·상태 바인딩 후 전체 CPU 출력 비트 일치를 검사합니다.
- `research.bf16_gelu_lookup`에는 opt-in `approximate='tanh', input_encoding='packed_i32'`를 추가했습니다. BF16의 subnormal 손실을 막기 위해 resident 입력을 int32 메타데이터 뷰로 읽고 두 16비트 인덱스로 LUT를 조회합니다. 전체 실행계획 자동 지원 규칙에는 연결하지 않았습니다.

## 실제 결과

19번 SDK Python 3.11, Torch 2.10.0+cpu, SDK 2026.4.0에서 GELU 전체 BF16 비트 패턴 65,536개 및 실제 64×4096 입력을 실행했습니다. finite 출력 비트와 NaN 위치가 원본 Torch와 일치했습니다. 각 경우 NPU 작업 2개, CPU 경로 0건, unknown graph 0건입니다. 실제 크기의 커널 호출 5회는 291255/234994/227564/238284/236184ns이며 중앙값은 0.236184ms입니다. 모델 전체 추론 시간으로 해석하면 안 됩니다.

기존 BF16→FP32 기반 LUT 인덱스 경로는 subnormal 252개가 달랐습니다. 이 경로를 정확하다고 승격하지 않습니다. Conv3d→Linear와 Conv3d→Conv2d 치환도 실제 패치 크기의 BF16 CPU 결과가 달라 적용하지 않았으며, Conv3d를 유지하는 보호 테스트만 추가했습니다.

원본 CPU logits와 고정 래퍼는 빨강·파랑 입력 각각 151,936개 원소가 비트 일치했습니다. 4,870개 노드 전체 컴파일은 9번에서 2,600.636초 후 작업집합 73.568GB로 감시기에 의해 중단됐습니다. int32 준비 후 공통 규칙 사전검사에는 Conv3d 1개, 의존 view 1개, tanh GELU 24개가 남았습니다.

19번의 4분할은 1227/1226/1227/1226개 연산이며, 상태를 보존한 외부 입력은 1/3/9/3개입니다. 전체 CPU 비트 일치는 통과했지만 첫 분할의 공개 SDK 컴파일은 여전히 O23429의 Primitive Add(T7114,T7179→T6810)에서 거부됐습니다. 캐시는 `60ee0dd3a260dff4`, 로그는 `/root/.cache/vlm-ordinary-20261126/job-macro-bound-0/worker.log`입니다. 특정 ATen 노드와의 매핑·수치 dtype 원인은 아직 확정하지 않았습니다.

## 다음 해결 경계

1. 실패 Primitive와 ATen/shape/dtype 연결을 확인하고, 의미를 보존하는 생성 규칙 또는 SDK 지원 경로를 정해야 합니다.
2. Conv3d의 실제 누산·반올림 의미를 보존하는 커널이 필요합니다. 근사 치환을 통과로 간주하지 않습니다.
3. packed GELU의 입력 메타데이터 뷰와 LUT 상태를 전체 실행계획의 타입·상수 계약에 연결해야 합니다. 단순 허용 목록 추가로 해결되지 않습니다.
4. 이후 모든 분할 연결의 NPU 출력 비교와 CPU 폴백·재컴파일 0건을 검증하고, 자동회귀·KV 상태·서빙을 별도로 확인해야 합니다.

가중치 포함 `.pt2`, `inputs.pt`와 컴파일러 내부 자료는 이 문서나 GitHub에 포함하지 않습니다. 두 장 NPU 실행도 미검증입니다.

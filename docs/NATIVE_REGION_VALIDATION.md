# 공통 영역 생성·NPU 검증 — 0.5.1 소스

모델 이름·FX 노드 이름과 무관하게 typed SSA에서 TCL을 생성합니다. 별도
최적화 명령 없이 기존 `export_model` 호출에서 검증된 작은 닫힌 영역을 묶습니다.

- BF16 mm/bmm/linear/add/ReLU: 최대8개 원시 연산, ABI16개, 생성 텐서 합64MiB.
  각 원래 연산의 BF16 반올림과 서로 다른 축 의미를 보존합니다. 모델명 대신
  정규화된 의미·shape/dtype·SDK/컴파일러·생성기 해시로 캐시합니다.
- 범위를 벗어나거나 융합 컴파일/ABI 검사가 거부되면 기존 NPU 분할 경로를
  유지하고 같은 조건의 실패를 캐시합니다. CPU 모델 폴백은 없습니다.
- unsqueeze/expand/slice/select/permute/reshape/clone의 닫힌 체인은 BF16/FP32/
  int32 값을 유지하는 단일 TCL로 생성합니다. 외부 fanout·비연속 입력·증명되지
  않은 view·비표준 최종 stride는 거부합니다. 입력/중간 값 각각64MiB 상한입니다.
  **dense 값 계약이며 alias/zero-copy 보존을 주장하지 않습니다.**
- TCL→genuine EDF·공식 로더·ABI·산출물 보존은 `tcl_compiler.compile_source`를
  공유합니다. 기본 fusion8/Single과 기존 단일 커널·embedding 경로를 유지합니다.

## 실제 서버5 결과

| 검증 | 결과 |
|---|---|
| 잔차 MLP/상태 셀/반복 shape/ReLU | 단일 EDF, 수치·10회 반복·상태 reset 통과, 공식 NPU Task, CPU 경로0 |
| 편향 유/무 배치 MLP 및 BMM | 단일 EDF, 변경 입력10회 및 단계별 NPU trace 통과 |
| BMM→ReLU 자동 융합 | 변경 입력12회 포함13회, 최대 오차0, 공식 NPU Task26개, CPU 경로0 |
| layout 생성기5종 | BF16/FP32/int32, NaN/무한대/부호 있는0·큰 정수 포함 비트 일치, 반복10회 |
| 실제 Torch 그래프의 자동 layout3종 | 기존 공개 API로 추출→native FXB→NPU, dtype별10회 통과 |
| 실제 체크포인트 lookup | BF16 `[248320,4096]`, 2,034,237,440바이트, 변경 입력10회 오차0, 공식 NPU Task |

lookup 적재 준비는 약0.676초, 반복 호스트 요청 중앙값은 약0.450ms였습니다.
가중치는 warm 파일 캐시의 safetensors mmap을 사용했습니다. mmap 생성0.009초는
전체 디스크 읽기 시간이 아닙니다. 이는2.03GB lookup 한 개이며 전체9B 적재·대화,
물리 HBM 할당량 또는 원본 전체 문맥 검증을 의미하지 않습니다.

동일 가중치·입력으로 baseline/fused/baseline/fused 순서, 각10회 준비 후100회
요청을 비교했습니다. 컴파일/적재/CPU 기준 계산/trace 수집은 시간에서 제외했습니다.

| 작은 그래프 | 기존 호스트 요청 | 융합 요청 | 속도 비율 |
|---|---:|---:|---:|
| 잔차 MLP,3→1 단계 | 0.478ms | 0.378ms | 1.263배 |
| 두 Linear,2→1 단계 | 0.437ms | 0.386ms | 1.133배 |

호스트 H2D·dispatch·완료 대기·D2H를 포함한 작은 그래프 결과입니다. 모든 shape와
전체 모델에서 같은 향상을 보장하지 않습니다. 별도의 workload 성능 수용 검사가 필요합니다.

## 실제 Qwen 사전분석

원본 설정 해시·문맥262144를 유지하고 실제9B 텍스트 가중치를 캡처했습니다.
432개 입력 바인딩 통과, 컴파일/NPU 할당0. 이전 snapshot의 미해결29244노드가
현재17177노드/51종 연산/69종 연산·이유 묶음으로 줄었습니다. 이는 lowering
사전분석이며 실제 NPU coverage 비율이 아닙니다. 첫 미해결은 `expand`, `slice`,
`_to_copy`입니다. 비연속 layout와 dtype 변환 경계의 추가 규칙이 필요하며,
전체 Qwen·YOLO·확산 모델 native FXB 실행은 여전히 미완료입니다.

작은 JSON: `docs/validation/native-regions-20261109/`.
원격 원본/trace: `/root/fxbx_tclmachine_test/`.
재현: `tests/hardware/validate_checkpoint_lookup.py`, `validate_layout_values.py`,
`validate_auto_layout.py`, `compare_native_fusion.py`. 반복 감시는 하지 않고
내구성 supervisor와 pidfd 완료 이벤트를 사용했습니다.

# Flattened batch-linear CPU compile experiment

Production 후보로 승격할 증거가 없어 구현을 `tplmachine/research/batched_linear.py`에 연구용으로 보존한다. 기본 실행 경로는 변경하지 않았다.

연속 BF16 입력 `[B,16,384]`를 `[B*16,384]`로 펼치고, 가중치 `[1536,384]` 및 bias `[1536]`에 2D DPE를 적용한 뒤 `[B,16,1536]`로 복원하는 public TCL 후보이다. FP32 누적과 bias 더하기 후 BF16으로 기록한다.

| B | 컴파일 시간 | EDF 크기 | RAYON_NUM_THREADS |
|---|---:|---:|---:|
| 1 | 668.0088 s | 79,832 B | 2 |
| 2 | 873.2243 s | 80,360 B | 2 |

근거는 서버5의 `/root/fxbx_tclmachine_test/flattened-linear-experiment/batch-1/compile.json` 및 `batch-2/compile.json`이다. 이전 180초 제한 실행은 `budget_censored`이며 컴파일 실패의 증거로 해석하지 않는다. 이후 제한 없는 별도 CPU 작업에서 위 결과를 얻었다.

NPU 실행과 수치 정확도는 검증하지 않았다. 기본 경로와 컴파일 스레드 수가 달라 통제된 비교가 아니므로, 이 결과로 기본 경로보다 빠르다고 결론 내릴 수 없다.

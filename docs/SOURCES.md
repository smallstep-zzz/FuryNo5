# 설계 근거와 재사용 범위

확인 기준: 2026-11-05. 아래 설계 아이디어를 참고했으며 프로젝트의 소스를 복사하거나 SDK/모델 가중치를 포함하지 않았습니다. 구현/근거/가정은 구분해야 합니다.

- Furiosa optimizer / 공식 도구와 스케줄: https://github.com/furiosa-ai/furiosa-opt
- opt CLI 문서 (`compile`, `--dump-schedule`, `--dump-visa`): https://github.com/furiosa-ai/furiosa-opt/blob/main/docs/src/tools/kernel-optimizer.md
  - 확인된 문서 blob SHA: `effe2c53ac213697d1a32511ee93f0903773b699`.
- 구조/수치/하드웨어/정적 스케줄 구분: https://github.com/furiosa-ai/furiosa-opt/blob/main/docs/src/quick-start/kernel-validation.md
- context·자원·메모리 의존성: https://github.com/furiosa-ai/furiosa-opt/blob/main/docs/src/scheduling/schedule.md
- 공식 tuning protocol: https://github.com/furiosa-ai/furiosa-opt/blob/main/docs/src/scheduling/tuning.md
- 일정 뷰어: https://github.com/furiosa-ai/furiosa-schedule-viewer
  - 확인된 tree SHA: `71892ab17c19038dfeaf27a8dd9acf3ce7d1f392`. 실제 vendor schema fixture 확보를 대신하지 않습니다.
- LLVM-MCA 자원·의존성 기반 분석: https://www.llvm.org/docs/CommandGuide/llvm-mca.html
- DiffTune 실측 기반 비용 보정: https://arxiv.org/abs/2010.04017
- Timeloop 매핑·계층 분석: https://timeloop.csail.mit.edu/
- TVM MetaSchedule 모듈화된 튜닝: https://tvm.apache.org/docs/deep_dive/tensor_ir/tutorials/meta_schedule.html
- Accel-Sim 검증·microbenchmark 접근: https://github.com/accel-sim/accel-sim-framework

이전 조사에서 언급됐던 SPM 용량, bank 접근 한계, 특정 misalignment의 배수, 내장 scheduler 내부 알고리즘을 보편적인 RNGD 상수로 복사하지 않았습니다. 해당 SDK/하드웨어 revision에서 근거를 확보한 내용만 실제 profile로 넣어야 합니다. 공식 compiler의 안전 직렬화를 성능 예측기가 임의로 해제해서도 안 됩니다.

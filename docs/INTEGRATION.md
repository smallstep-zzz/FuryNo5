# FHA / FXBEX / furiosa-opt 통합 계약

## 0.2 FHA 선택적 연결

FHA 0.2.0의 `python -m tools.tplmachine_plan`은 이 라이브러리의 tune API를
호출해 제한된 top-k 후보와 시간을 JSON으로 저장한다. 실행 승인 기능은 없다.
`padded_linear_trials`는 16행 패딩 경로를 별도로 다루며 chunk_size를 적용하지
않는다. 메모리 복사 바이트는 논리적 추정이고 실제 전송 대역폭 예측이 아니다.
실제 NPU 부재 시 후보 탐색까지 진행하고 컴파일/실행은 pending으로 기록한다.

아래 0.2 연결은 호환 경로로 보존합니다. 0.3의 현재 소유권·독립 SDK backend·BuildBundle 경로는 [RESEARCH_IMPLEMENTATION.md](RESEARCH_IMPLEMENTATION.md)를 따릅니다. TPLMachine이 탐색과 실측 소비를 소유하며 FHA 실행 함수는 주입된 adapter입니다.

## FHA: 실제로 확인한 hook

`compiler_engine/chunked_linear.py`의 `ChunkedLinear`, `PaddedTokenLinear`, `install_chunked_linears`를 2026-11-05 읽었습니다. 당시 blob SHA는 `149eb3837c64e900a4084f400aa37a154450cd17`입니다. 기본 chunk 512는 출력 채널 분할 크기로, LLM context 512와 다릅니다. 모듈 교체는 CPU 상태에서 수행해야 합니다.

1. `tplmachine.integrations.chunked_linear_trials(...)`로 후보 설정을 받습니다.
2. FHA가 후보마다 별도의 원본 모델/검증된 factory를 사용합니다. 이미 치환한 모델에 다른 chunk_size를 재적용했다고 가정하지 않습니다.
3. `install_chunked_linears(..., chunk_size=trial['chunk_size'])`를 적재 전에 적용합니다.
4. 기존 compiler path와 CPU oracle, NPU trace·수치 검증을 유지합니다. 패딩, chunk 호출, 결과 연결/슬라이싱, 전송을 모두 포함해 측정합니다.
5. `program_hash`, compiler artifact hash, profile/environment, scope, 완료 시각 기반 측정값을 TPLMachine measurement JSON으로 만듭니다.
6. 독립 hardware holdout에서 개선이 확인된 설정만 FHA에서 승격합니다. `tune`의 abstract offset 변경은 compiler 입력으로 번역하고 재컴파일해야 하며 runtime pointer patching에 사용하지 않습니다.

`compiler_engine/execution_auditor.py`의 `NPUExecutionAuditor`와 Task trace를 쓰는 방향이 적합합니다. 외부 harness에서 candidate ID·graph ID·artifact hash의 명시적 연결을 추가해야 합니다. 단지 두 시간 구간이 겹친다는 사실만으로 개별 vISA 명령에 시간을 귀속하지 않습니다. SMI/exporter는 환경의 보조 증거이지 명령별 duration 정답이 아닙니다.

## FXBEX: sidecar만 추가

`export_sidecar(prediction, artifact_sha256)` 또는 CLI `fxbex-sidecar`는 원본 파일을 읽어 SHA-256을 계산하고 별도의 JSON을 생성합니다. `.fxbex`를 풀거나 수정하지 않습니다. `runtime_action=none`, `deployable=false`, `hardware_evidence=null`을 강제합니다.

이는 아직 FXBEX가 공식 인식하는 manifest field가 아닙니다. FXBEX에 별도 consumer를 추가한다면 sidecar의 artifact hash와 package hash가 정확히 일치할 때만 표시하고, 예측값으로 자동 실행 계획을 승격하지 않아야 합니다. SDK 지문·고정 실행 계획·재컴파일 금지·무결성 검사를 유지하세요.

## 공식 compiler 경계

`capture`는 공식 CLI의 공개된 `compile`, `--dump-schedule`, `--dump-visa`만 사용합니다. source tree가 신뢰됐다는 명시적 flag 없이는 실행하지 않고 shell interpolation도 없습니다. 전체 프로세스 그룹 timeout을 사용합니다. 한 kernel이 여러 필터 결과에 매칭되는지, 선택한 SDK/toolchain에서 옵션이 함께 지원되는지는 공식 로그와 산출물로 확인해야 합니다.

현재 Rust toolchain 자체를 TPLMachine이 설치하지 않습니다. 공식 opt가 고정한 nightly와 TPLMachine native scheduler의 일반 Rust toolchain은 별개입니다.

실제 Furiosa schedule의 typed schema가 확인된 fixture가 아직 없습니다. 명시적인 mapping을 받는 timeline reader는 timestamp 관찰만 하며, memory effect와 dependency를 자동 복원하지 않습니다. binary/vISA parser나 code generator를 구현했다고 주장하지 않습니다.

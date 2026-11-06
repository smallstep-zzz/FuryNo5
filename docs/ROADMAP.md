# 검증 순서 중심 개발 계획

각 단계는 아래 승인 조건을 충족한 뒤 확장합니다. 예상 일정이나 실측 개선율은 약속하지 않습니다.

| 단계 | 다음 작업 | 승인 조건 |
|---|---|---|
| 현재0.3 | 의미 기반 GEMM/reduction·단계 모델·유효 비용 학습·적응형 선택·독립 FXBEX | 작은 실제 NPU 구성/독립 재적재 검증; 수치와 한계는 RESEARCH_VALIDATION.json |
| 1 | Rust compile 및 Python/Rust 차등 테스트 | 두 전략에서 동일 event·resource 제약, malformed 입력 거부 |
| 2 | 실제 opt schedule/vISA fixture 수집 | compiler 버전·schema·형식 근거 확보, 미지원 필드 fail-closed |
| 3 | 실제 RNGD profile와 measurement harness | 정확한 측정 scope, 동기화/완료 확인, 안전한 원자 실험과 혼합 실험 |
| 4 | FHA ChunkedLinear 시범 적용 | 원본 수치 비교·NPU Task 근거·전체 경로 실측으로 개선 확인 |
| 5 | layout/strided view/세부 memory effects | affine alias 검사, 실제 bank/정렬 규칙을 version별 프로파일링 |
| 6 | PE 배치·타일링·double buffering 후보 | transfer/수명 변경을 compiler로 표현, 컴파일·수치 검증으로 승격 |
| 7 | ML·다중 충실도 탐색 고도화 | kernel-family·환경 holdout에서 baseline 이상, OOD·회귀 gate 유지 |
| 8 | FXBEX 검증된 variant 선택 계약 | consumer 명세·호환성·증거·rollback 확인, 런타임 자동 컴파일 금지 |

## 반드시 비교할 기준선

현재 FHA 기본값, 무작위 또는 규칙 기반 탐색, 공식 compiler schedule만 사용한 탐색, TPLMachine 보정 포함 탐색을 동일 실측 예산으로 비교합니다. MAPE뿐 아니라 top-k 선택 손실, 실제 NPU 호출 절감, 컴파일 포함 총 튜닝 비용, correctness 실패율, 모델 전체 latency를 보고합니다.

최적 후보는 설정한 탐색 공간 내에서의 최선입니다. 전체 ISA/매핑 공간의 전역 최적성을 주장하지 않습니다. 칩 온도·클럭·부하·펌웨어가 바뀌면 과거 최적 후보의 우위를 재검증해야 합니다.

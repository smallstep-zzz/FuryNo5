# 공통 attention 규칙과 MiniLM native FXB 검증

**MiniLM 인코더 BF16 `[1,16]`은 실제 FXB를 새 프로세스에서 적재해 8회 NPU 실행·수치 검증을 통과했다. 다른 길이·문장 pooling과 LFM2·Whisper·Qwen3.5 전체 실행은 별도 차단점이 남아 있다.**

기계식 결과는 [summary.json](validation/common-attention-20261110/summary.json),
실험 단계의 대안은 [flattened Linear 기록](validation/common-attention-20261110/FLATTENED_LINEAR_EXPERIMENT.md)에 보관한다.
서버5의 Torch2.10.0+cpu, furiosa-torch/tcc2026.4.0, compiler `ae27d44cd8`, fusion8/Single 조건이다.
모델 ID는 시험 fixture와 출처에만 사용하며 production 분기에는 추가하지 않았다.

## 수정한 공통 원인

| 원인 | 공통 구현 | 검증과 범위 |
|---|---|---|
| 고차원 attention matmul의 배치 geometry 미지원 | rank4/5 동일 배치 BF16 contraction 생성기 | QK·AV·rank5, 변경 입력 각각 5회, CPU와 동일. 암묵적 batch broadcasting 제외 |
| softmax 축·출력 dtype·정밀도 계약 누락 | FP32 max-subtract/exp/sum/divide 및 명시적 출력 변환 | BF16/FP32·축·출력 정밀도·비유한값 4사례, 각각 5회. FP32 최대 오차1.20e-7 미만 |
| int→bool 및 마스크 indexing이 외부 bool ABI로 탈출 | 닫힌 padding-mask 영역을 인식해 bool을 TCL 내부에서 처리 | int32[B,K]→numeric[B,1,Q,K], BF16/FP32 각각 5회 정확히 일치. causal/임의 indexing은 제외 |
| 고정 position/type IDs의 slice·expand와 scalar 생성 | 크기가 제한된 정적 값 준비 및 inputless arange/full EDF | guarded embedding과 scalar 2사례 각각 5회. 준비 작업은 compute 증거에서 별도 집계 |
| 고정 buffer 값을 바꿔도 특수화된 프로그램을 사용할 위험 | execution-plan.v2의 buffer target/shape/dtype/raw-byte SHA256 검사 | 변경 buffer가 NPU 적재 전 거부됨. v1 동작 유지, 미지원 consumer는 사전 거부 |

작은 NPU 사례는 중복 retry를 제외해 **11개 모두 통과**했다. 각 사례에 공식 NPU Task와 SDK CPU route 검사를 수행했다. CPU 기준 계산은 진단 전용이며 실행 fallback으로 사용하지 않았다. 처음 mask 시험은 `aten.to.dtype` 별칭을 collector가 놓쳐 실패했다. 별도 예외를 추가하지 않고 기존 cast parser를 재사용해 수정했고, 실패 기록과 재시험 결과를 모두 보존했다.

## 전체 인코더 검증 결과

`sentence-transformers/all-MiniLM-L6-v2` revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`의 encoder hidden states가 대상이다.

| 항목 | 결과 |
|---|---|
| 입력·연산 dtype | `[1,16]`, BF16, 고정 shape |
| 실행 계획 | 330단계: compute328 + static preparation2 |
| 서로 다른 EDF | 33개: compute31 + preparation2; 330개 독립 커널로 세지 않음 |
| 독립 프로세스 | 변경 IDs·padding 입력·반복·reset 포함 8회, 호출마다 공식 Task가 모든 단계에 대응 |
| CPU 모델 경로 | 관측된 SDK CPU route0; fallback 비활성 |
| 재적재 시 컴파일 | compiler 호출0, producer import0 |
| CPU BF16 비교 | 최대 절대오차0.03125, hidden-state 전체 cosine0.99996543 |
| 사전 수치 기준 | allclose atol0.03/rtol0.02 및 cosine≥0.9999; 기준 완화 없음 |
| CPU 캡처 / 사전검사 | 1.285s / 0.048s |
| 병렬 컴파일 | 381.449s, 4 workers × Rayon5 |
| 패키징 / 전체 build | 0.050s / 382.834s |
| fresh-process 검증 포함 | 387.672s |
| 재적재 / warm 중앙값 | 0.160s / 12.950ms, 프로파일러 밖 completed-call5회 |

warm 결과는 일부 실험용 CPU 컴파일과 겹쳤을 수 있어 격리 성능 벤치마크나 CPU 대비 배속으로 사용하지 않는다.
BF16 결과가 bitwise 일치한다는 뜻도 아니다. FP32 원본 대비 task accuracy, pooling/정규화, 길이128/512, 동시 요청은 미검증이다. native FXB의 가중치는 외부 파일로 제공된다. 물리 HBM 할당량은 측정하지 않았으며 SMI의0 표시는 증거로 사용하지 않았다.

## 불필요한 재컴파일 방지

첫 build의 대부분은 컴파일이었다. 그래프 캡처 코드만 바뀌어도 전체 커널 캐시가 무효화되던 범위를 줄였다.

- typed kernel key는 해당 의미 계열의 실제 source dependency, recipe, SDK/compiler, 정확한 입력 계약을 포함한다.
- 그 아래 source cache는 **정확히 같은 public TCL + 전체 owner contract + SDK/compiler/명령 옵션**만 재사용한다. 파일 checksum과 공개 EDF loader ABI를 다시 검증한다.
- 기존 immutable EDF 메타데이터를 제한된 범위에서 seed할 수 있다. 동시 동일 작업은 파일 lock으로 compile-once 처리한다. 실패/중단을 성공으로 저장하지 않는다.
- 실제 MiniLM Linear EDF에 compiler invocation을 금지하고 확인: legacy seed2.883s, 직접 hit0.120s, 실제 compiler 호출0. 이는 해당 EDF 재사용 시간이며 전체 재빌드 배속은 아니다.
- 관련 새 캐시/의미 계열 CPU 회귀 테스트54개 통과. 앞선 공통 실행·consumer 회귀97개도 통과했다. 수량을 합쳐 독립 테스트151개로 주장하지 않는다.

## 다시 실행

설치된 SDK와 새 buffer-guard consumer 소스가 일치하는 격리 환경에서 실행한다. fixture는 이미 캐시된 모델을 반환하며 새 가중치 다운로드를 하지 않는다.

```bash
python tests/hardware/probe_attention_primitives.py --out /new/attention-evidence
python tests/hardware/probe_static_attention.py --out /new/static-evidence
python tests/hardware/qualify_minilm.py \
  --factory-file /root/hf_librarian_for_furiosa/hf_librarian/static_failures.py \
  --out /new/minilm-qualification
```

장시간 작업은 `python -m tplmachine.research.jobs start JOB -- COMMAND`로 서버에 맡기고 `jobs wait JOB`의 종료 이벤트를 사용한다. CPU가 일하는 컴파일을 몇 분 지났다는 이유로 취소하지 않는다. 원본 trace·EDF·weights는 서버5 `/root/fxbx_tclmachine_test/`에 두고 Git에는 작은 JSON·출처·재현 코드만 남긴다.

## 3번 서버를 병렬 검증에 추가하려던 결과

사용자가 승인한 기존 Qwen API 서비스만 종료했고 복원 argv는 서버의
`/root/TCLMachine_test/server3-validation/service-restoration.json`에 남겼다.
격리 venv는 기존 시스템 패키지만 사용했으며 SDK를 설치·변경하지 않았다.

확정 사실은 [server3.json](validation/common-attention-20261110/server3.json)에 있다.
설치된 Torch SDK2026.2의 장치 이름은 `rngd:0`이고 물리 `npu2`에 대응했다.
bool/int32/int64/BF16의 작은 H2D/D2H 왕복4개는 정확히 일치했지만 이는 모델 연산 증거가 아니다.
tcc2026.4로 새 BF16[8] add EDF를0.322초에 만들었으나 공개
`furiosa.native_torch.ir.Edf.deserialize(bytes)`가
`failed to deserialize IR: Semantic(None, "missing field \`data\`")`로 거부했다.
오류 위치는 `npu-ir/src/furiosa_ir/mod.rs:859:12`이며 EdfModule/NPU 계산 전에 실패했다.

원인은 현재 런타임/컴파일러의 IR 스키마 비호환으로 추정한다. 이 결과만으로
하드웨어 add 미지원이나 CPU fallback으로 분류하지 않는다. 최신 profiler·fusion·
fallback API도 이 구형 SDK에는 없었다. 다음 단계는 승인된 일치 SDK 환경을
별도로 준비한 뒤 같은 작은 로더 검사를 반복하는 것이며, 버전 우회 adapter나
5번의 EDF 복사로 강제 통과시키지 않는다. 3번의 점유는 해제했고 기존 API는
자동 재시작하지 않았다. 25번은 이번 작업에서 접근하지 않았다.

# 큰 FP32 텐서의 컴파일 축 병합

큰 attention 텐서 `[1,16,257,257]`에서 외부 축의 조합만으로 TCC 계획 시간이
과도하게 늘어났다. 입력·출력 ABI와 FP32 산술을 그대로 두고 내부 TCL 축만 병합한다.

## 적용 범위

- `pointwise_rules.build_pointwise`: 1,048,576원소 이상 FP32 add/mul이며,
  적어도 한 피연산자가 전체 출력 축을 가진 경우에만 적용한다. 인접 축의
  broadcast 역할이 모든 피연산자에서 같을 때만 합친다. 입력 순서와 연산 순서는 유지한다.
- `softmax_rules.build_softmax`: 같은 크기 기준의 rank 3 이상 FP32 입출력,
  최종 축 일반 softmax만 적용한다. 외부 축을 Rows로 합치고 reduction 폭·순서·수식은 유지한다.
- 작은 연산, BF16, 명시적 downcast, safe softmax, 다른 reduction 축,
  cross broadcasting, scalar tensor 피연산자의 기존 생성 경로는 유지한다.
- 내부 reshape 후 출력은 원래 shape으로 복원한다. source dependency는 기존
  pointwise/softmax compiler family 등록이 두 파일을 이미 포함하므로 자동으로 무효화된다.

## 검증 근거

SDK는 furiosa-tcc/furiosa-torch 2026.4.0, fusion=8, single mesh다.
숫자는 서로 다른 서버를 포함하므로 통제된 배속 비교로 해석하지 않는다.

| 실제 계약 | 이전 기록 | 새 생성기/같은 ABI |
|---|---|---|
| FP32 scalar mul | TCC 587.697초 후 성공 | 9번 컴파일/준비 약0.491초; 3 seed 출력 비트 일치 |
| FP32 broadcast add | 약600.952초 예산 초과 | 9번 약2.592초; 3 seed 출력 비트 일치 |
| FP32 최종 축 softmax | 약600.999초 예산 초과 | 19번 새 생성기 NPU 검사 통과; 동일 축 병합 계약 19번 전체54.523초, 9번36.725초 |

pointwise는 5번에서 4 worker × Rayon 4로 scalar mul, add, 역순 add,
broadcast mul을 함께 컴파일했다. 네 compiler attempt의 시작이 0.22초 이내에
겹쳤고 compile/prepare는6.292초였다. 독립 패키지 reload에서 3 seed × 4 출력은
비트 일치했고 각 입력에 공식 NPU4/4단계, unknown0, CPU 경로0, 재컴파일0을 확인했다.
처음 일부 프로파일러 이벤트가 누락된 trace도 보존했고 완전한 독립 trace로 판정했다.

softmax의 정상·큰 값·전체 -inf 행 입력은 기존 atol=rtol=2e-4를 유지한다.
최대 절대 오차는7.153e-7이고 NaN 위치가 같았다. 공식 NPU Task, unknown0,
CPU 경로0을 확인했다. 3번의 CPU 전용 컴파일 성공은 NPU 검증으로 세지 않는다.

5번 독립 SDK에서 이 변경과 LayerNorm epsilon 부모 변경을 함께 검사했다.
전체 CPU 회귀853 passed/5 skipped, FXB 회귀102 passed다. 조건부 skip은
성공한 NPU 검사로 계산하지 않는다. PR #27의 부모 변경을 먼저 반영해야 한다.
GitHub Actions는 계정 결제/spending limit 문제로 job을 시작하지 못했으므로 CI 통과는 아니다.

## 모델 전체 판정과 구분

실제 TripoSG 이미지 인코더 r4는 339 EDF, 109,157단계의 패키지로 빌드됐다.
호환 EDF 캐시를 재사용한 빌드는 약124.5초이며 cold compile 시간은 아니다.
독립 실행에서 계산109,123/109,123개는 공식 NPU Task로 확인됐고 unknown0,
SDK CPU fallback0, producer 컴파일 모듈 로드0이었다.

그러나 원본 CPU 출력 대비 두 실제 이미지에서 각각16/263,168개와133/263,168개가
기존 허용오차를 벗어났다(최대 절대 오차0.000414431/0.000604272).
따라서 모델 전체는 수치 검증 실패이고 공개를 보류한다. 첫 불합격 모듈 경계는
layer13 MLP fc1이지만 그 경계의 마지막 EDF는 reshape이므로 원인이라고 단정하지 않는다.
실제 유입 activation과 해당 모듈의 FP32 연산 오차를 따로 비교한다.
DiT/VAE/메시/UV/텍스처까지 검증된 3D 모델로 표시하지 않는다.

## 검사 명령

```bash
python -m pytest -q tests/test_pointwise_rules.py tests/test_softmax_rules.py
python -m pytest -q tests
python -m pytest -q tests/fxb_export
```

실제 NPU 재현 자료는 작업 서버의 날짜별 디렉터리에 보존했다.
5번 `/root/.cache/fury-multicore-pointwise-20261125/independent-replay/verification.json`,
19번 `/root/.cache/fury-softmax-production-rows-20261125/verification.json`에
입력 조건·공식 trace coverage와 수치 판정을 함께 기록했다.

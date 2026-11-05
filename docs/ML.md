# 머신러닝: 언제 믿고 언제 거부할 것인가

## 현재 구현

별도 라이브러리 없이 작은 Ridge 회귀를 사용합니다. feature는 `log1p(predicted)`, `log1p(total_work)`, `log1p(total_transfer_bytes)`, `log1p(operation_count)`이며, target은 `log(measured / predicted)`입니다. 정적 모델의 결과를 기반으로 실제와의 차이만 학습합니다.

데이터는 JSON array입니다. 각 행은 다음 키를 반드시 갖습니다:

```
id, group, program_hash, profile_hash, environment, unit,
predicted, total_work, total_transfer_bytes, operation_count,
measured, source
```

`source`는 hardware 또는 synthetic입니다. hardware는 caller의 출처 선언이지 TPLMachine의 인증이 아닙니다. compiler estimate, simulator prediction은 label로 허용하지 않습니다. synthetic은 명시적 opt-in이 필요하고 모델에도 synthetic 표시가 남습니다. 실제 숫자가 없는 최초 배포에서는 synthetic 예제만 사용했습니다.

한 group은 동일 프로그램/feature의 반복 측정입니다. group마다 median으로 묶고, 결정적인 해시 순서로 train/calibration/test를 나눕니다. 같은 program hash를 다른 group으로 나누면 거부합니다. 학습에 쓰지 않은 test set의 MAPE가 원래 모델보다 나쁘면 ranking 사용을 권장하지 않습니다. shape 변형이 다른 group이면 같은 kernel family가 여러 split에 들어갈 수 있습니다. **이 평가를 새로운 kernel family로의 일반화 증거로 읽으면 안 됩니다.** 후속 workload-family holdout도 필요합니다.

## 불확실성

calibration group의 절대 log residual로 split-conformal 방식의 quantile을 계산합니다. finite-sample rank가 범위를 넘으면 데이터 부족을 보고합니다. 기본 nominal coverage는 0.9이며 최소 30개의 독립 group이 필요합니다. 명목 coverage는 관측된 환경에서 exchangeability가 유지되는 in-domain 그룹을 전제로 하며 임의의 분포 변화에서 보장되지 않습니다.

각 feature가 training min/max 범위를 (작은 여유를 포함해) 벗어나면 OOD 경고와 함께 interval을 철회합니다. 범위 안이라는 사실이 일반화를 보장하지 않으며, min/max 검사는 결합 분포의 모든 이상치를 탐지하지 못합니다. 환경/profile/unit 불일치는 오류입니다.

검색에서 일부 후보만 calibrated하고 나머지는 analytical일 때 서로 다른 척도로 순위를 매기는 문제를 막기 위해, 한 후보라도 calibration을 사용할 수 없으면 모든 후보를 공통 analytical 기준으로 순위화합니다.

## 데이터가 쌓이면 도입할 순서

1. 실제 측정 scope/clock/공유 점유 상태를 고정하고, 안전한 단독·혼합 kernel 실험으로 식별 가능한 계수를 수집합니다.
2. grouped workload holdout, 시간순 holdout, SDK 변경 holdout을 별도로 평가합니다.
3. ridge와 tree ensemble/작은 MLP를 같은 실측 예산으로 비교합니다. GNN은 실제 DAG·mapping 특징과 충분한 독립 측정이 확보된 후 검토합니다.
4. 모델 ensemble, 거리 기반 OOD, feature attribution과 residual 진단을 추가합니다.
5. 실측 예산을 성능 유망 후보/불확실 후보/기준 반복에 나눕니다. 다중 충실도 베이지안 탐색은 각 정보원의 편향을 먼저 확인합니다.

딥러닝 기반 이상 탐지는 기계적 검사의 **추가 경고**가 될 수 있지만, 기계적 실패를 성공으로 바꾸거나 공식 compiler·수치·NPU 검증을 생략하는 권한을 주지 않습니다.

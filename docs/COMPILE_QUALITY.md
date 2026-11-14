# 컴파일 품질과 비용 관리

2026-11-15 조사서를 검토해 기존 실행 계획·소스 캐시·독립 재실행 경로를 확장했다.

## 적용한 동작

- `export_model()`은 컴파일 전에 `.plan/compile-requests.json`을 저장한다. 모델을 다시 캡처하지 않고 고유 recipe 한 개를 재현할 수 있다.
- FP32 materialized contraction을 먼저 검사하며, 같은 전략에서는 곱 중간 원소 수가 큰 요청부터 시작한다. 이것은 실패를 조기에 발견하기 위한 순서이며 성능 승인 기준은 별도로 유지한다.
- 컴파일 큐에 실행 슬롯 수만큼 제출한다. 완료된 작업 중 실패가 있으면 추가 제출을 멈춘다. 이미 실행 중인 작업은 각 제한시간 안에서 정리한다. 결과는 원래 kernel key 순서로 다시 연결한다.
- 공개 TCL 컴파일 시 `compile-attempts/<계약 해시>/attempt-*/`에 `source.tc`, `compile.log`, `result.json`, 성공 후 `abi.json`을 남긴다. 명령·SDK/compiler identity·입출력 계약·스레드 수·소요 시간·반환코드·마지막 로그 단계가 포함된다. EDF는 검증 후 기존 immutable 캐시에 보존하고 임시 중복 바이너리는 제거한다.
- `FURYNO5_COMPILE_TIMEOUT_S` 기본값은 1800초다. 작업에 맞춰 늘릴 수 있으며, 제한시간 초과 시 컴파일러 프로세스 그룹을 정리한다. 이 제한은 개별 TCL subprocess에 적용되며 전체 빌드나 캐시 잠금 대기시간의 한도는 별도로 관리한다.
- 시간 초과, 신호 종료, 환경 오류, 일반 컴파일 거절을 기록한다. 기존의 모든 `TCL_COMPILE_FAILED` 캐싱을 축소했다. 확인된 tensor-group-offset 거절과 ABI 오류에 한해 동일 계약 거절을 재사용한다. 기존의 분류 없는 거절 기록은 재시도한다. `FURYNO5_RETRY_REJECTED=1`로 명시적 재검사가 가능하다.
- `build_verified_model()`은 최종 계획용 ATen 그래프를 원본 모델과 비교한 뒤 컴파일한다. 원본 입력과 변경 입력을 검사하며, 검사받은 그래프와 계획 그래프가 같은 객체이고 callback 이후 그래프 표현이 바뀌지 않았는지 확인한다. 그래프 지문은 preflight에 기록한다. 별도 프로세스의 NPU replay는 계속 수행한다.
- 독립 replay에서 정수·bool 출력에 `atol=0`, `rtol=0`을 적용한다. 부동소수점 허용오차로 인덱스 오류가 통과하는 것을 방지한다.

## 독립 재현

먼저 metadata-only `export_model(..., preflight_only=True)` 또는 실패한 빌드가 남긴 `compile-requests.json`에서 key를 선택한다. 다음 명령은 하나의 recipe를 컴파일하고 ABI를 확인한다.

```bash
FURYNO5_COMPILE_TIMEOUT_S=120 python -m tplmachine.compile_recipe \
  model.fxbx.plan/compile-requests.json \
  --key KERNEL_KEY --output recipe-result.json
```

이 결과의 `compiled_not_numerically_validated`는 수치·NPU 승인을 추가로 요구한다. 성공 EDF는 기존 소스 캐시와 key lock을 사용하므로 동일한 후속 빌드에서 재사용된다. 컴파일 실패 자료에 포함되는 TCL과 상수는 모델의 일부일 수 있으므로 프로젝트의 비공개 아티팩트 공간에 보관한다.

## 확인 결과

25번 서버, PyTorch 2.10.0+cpu, Furiosa Torch/TCC 2026.4.0, fxbX 0.9.0에서 확인했다.

- 관련 회귀 테스트 77개 통과. 캐시 checksum/ABI 재검사, 같은 입력의 동시 컴파일 한 번 실행, 실패 후 추가 작업 중단, SIGTERM을 무시하는 자식 정리, 늦은 그래프 변환 오류 거절, 정수 exact 검사 포함.
- 작은 BF16 ReLU 모델은 생성부터 fresh-process replay까지 약 5.64초. 최종 그래프의 CPU fixture 두 개와 NPU 호출 네 개를 검증했고 CPU 폴백은 0건이었다. 기존 버전 대비 속도 개선율을 측정한 수치는 아니다.
- RF-DETR의 `[1,6,145,145] × [1,6,145,64]`, `[677,384] × [384,32]` 두 FP32 recipe를 모델 없이 재생성했다. 두 작업 모두 120초 예산에서 종료되고 자료가 보존됐다. 과거 offset 오류까지 재현한 결과나 해당 연산의 수치 승인으로 해석할 수 없다.

## 후속 적용의 기준

조사서의 전면적인 PreparedProgram/RuleSpec 개편, 실제 activation capsule, 모델 맥락별 후보 평가, 비용 예측기의 재학습과 delta overlay는 후속 과제로 남긴다. 현재 변경은 최종 그래프 비교를 같은 export 호출 안에 연결한다. 모든 pass의 alias/state 계약을 새 IR 체계로 통합한 단계까지는 진행하지 않았다.

FP32 fallback의 자동 승격에는 실제 shape에서 컴파일·ABI·수치·경계 검증을 먼저 확보해야 한다. 이번 변경으로 RF-DETR 두 모델의 기준 빌드 실패 자체가 해결된 것은 아니다. 실패 자료와 독립 재현 경로를 사용해 해당 recipe를 검증한 후 기존 반복 최적화를 재개한다.

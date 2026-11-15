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
FURYNO5_COMPILE_TIMEOUT_S=7200 python -m tplmachine.compile_recipe \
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

FP32 fallback의 자동 승격에는 실제 shape에서 컴파일·ABI·수치·경계 검증을 먼저 확보해야 한다. 다음 공통 정책은 두 RF-DETR shape를 회귀 사례로 사용하지만 모델 이름을 선택 조건으로 사용하지 않는다.

## 컴파일하기 쉬운 계획과 국소 복구

`export_model()`의 일반 경로에서 다음 정책을 적용한다. 별도의 RF-DETR 옵션은 없다.

1. **큰 비정렬 FP32 수축을 제한된 크기로 계획한다.** dense rank 2..5, 동일 batch prefix, 정적 양의 shape 조건을 검사한다. materialized 전략의 곱 중간 원소가 2²⁰개를 넘는 경우 독립 batch와 출력 행을 나누고, 출력 채널이 8 이상인 2의 거듭제곱일 때 K 끝에 0을 추가해 8로 정렬한다. 비정렬 출력축은 128채널을 넘고 곱 중간 원소가 2²²개를 넘는 경우 128채널 패널과 2의 거듭제곱으로 정렬한 꼬리로 나눈다. 각 패널은 전체 K를 유지하며, 꼬리는 출력에서 잘라낸 뒤 연결한다. 나머지 비정렬 채널은 기존 materialized 경로를 유지한다. 원래 곱 항과 FP32 정밀도는 유지하고 결과를 원래 shape로 복원한다. 32행 타일, 최대 256개 수축, 입력/출력당 64 MiB, 기존 TCL working-set admission으로 코드 팽창을 제한한다. 작은 연산과 이미 fused인 경로는 유지한다. 지원되지 않은 dtype·broadcast·stride를 억지로 변환하지 않는다.
2. **마지막 그래프에 적용한다.** SDPA/decoder attention이 만든 수축까지 포함한다. preflight에 원래 shape, tile, 원래/패딩 K를 기록하고 패키지 source identity에 정책 버전을 기록한다. 정렬은 누산 순서를 바꿀 수 있으므로 최종 그래프 CPU 비교와 실제 NPU 수치 검사는 계속 필요하다.
3. **선택적 결합은 실패해도 기본 실행 계획을 보존한다.** speculative fusion의 compiler/ABI 거절뿐 아니라 설정된 대기시간 초과도 기존 개별 NPU 연산으로 후퇴한다. 이미 개별 연산인 작업의 timeout, 메모리 부족, SDK 오류를 성공으로 바꾸거나 CPU로 폴백하지 않는다.
4. **성공한 작업을 잃지 않는다.** `.plan/compile-status.json`에 고유 커널의 queued/running/compiled/failed/not_started와 재사용 여부를 저장한다. 실패하면 새로운 커널은 제출하지 않고 이미 실행 중인 형제 작업은 완료 결과를 기록한다. 성공 EDF는 캐시에 남는다. speculative fusion은 별도 `fusion-compile-requests.json`과 `fusion-compile-status.json`을 남겨 실제 실패한 요청도 단독 재현할 수 있다.
5. **불완전한 캐시 색인은 복구한다.** 깨진 JSON·불완전한 레코드·삭제된 EDF는 색인 증거를 `.incomplete-*`로 보존하고 원래 recipe로 재진입한다. 정확한 TCL source cache가 남아 있으면 EDF를 재사용한다. 내용이 바뀐 EDF의 checksum/ABI 오류는 계속 거절한다.

오래 걸리는 유효한 컴파일을 짧은 제한시간 때문에 계속 다른 코드로 바꾸지 않는다. RF 후속 빌드에는 개별 TCL 호출당 `FURYNO5_COMPILE_TIMEOUT_S=7200`을 설정한다. timeout은 미지원 판정이 아니며, 범위를 늘린 단독 재현이 가능하다. 전체 빌드 시간 제한과 NPU 예약 대기는 별개다.

### 작은 실제 NPU 검증

SDK 2026.4.0에서 `tests/hardware/probe_fp32_output_tiles.py`로 최종 실행 계획을 검사했다. 표의 첫 두 사례는 25번, 마지막 사례는 5번 서버에서 실행했다. 각 shape에 seed 91 입력을 0.125/1/8배로 바꿔 세 번 실행하고 FP32 및 FP64 CPU 기준과 비교했다. 허용오차는 단위 입력 기준 `atol=1e-4, rtol=1e-4`; 두 입력을 s배 하면 결과가 s²배가 되므로 스트레스 입력은 s²로 정규화해 비교했다. 전체 모델의 기존 수치 기준은 변경하지 않았다.

| 입력 shape | 단위 입력 CPU 대비 최대 절대 오차 | NPU trace Task | CPU 폴백 |
|---|---:|---:|---:|
| `[1,6,145,145] × [1,6,145,64]` | 0.00003052 | 744 | 0 |
| `[677,384] × [384,32]` | 0.00003815 | 306 | 0 |
| `[1,1,288,64] × [1,1,64,580]` | 0.00001335 | 492 | 0 |

8배 입력에서 비정규화 최대 차이는 각각 0.001953/0.002441이었다. 이때 FP64 대비 NPU 최대 오차는 0.000827/0.001379로, CPU FP32의 0.002012/0.002262보다 작았다. 작은 고정 절대 오차만으로 대규모 값의 FP32 누산 차이를 실패로 분류하지 않되 FP64 검증을 함께 유지한다.

작은 수축 커널의 첫 컴파일은 `[32,145]×[145,64]` materialized가 402.21초, K를 152로 정렬한 fused가 5.17초였다. 이는 해당 커널의 컴파일 관찰값이며 전체 모델 컴파일/추론 속도 개선율이 아니다. 통합 계획 재생성 6.64/6.98초는 캐시를 재사용한 값이다. RF-DETR 두 모델 전체의 출력 정확도와 반복 최적화 결과는 후속 빌드가 완료된 뒤 별도로 판단한다.

```bash
FURYNO5_COMPILE_TIMEOUT_S=7200 python tests/hardware/probe_fp32_output_tiles.py \
  attention /path/to/fresh-result --artifact-root /path/to/artifacts
```

이 구조는 컴파일 안정성 정책이며 모든 ATen 연산이나 임의 shape의 성공을 보장하지 않는다. 새 연산 계열은 기존처럼 의미·ABI·수치 검증을 거쳐 공통 규칙으로 추가한다.

큰 실행 계획은 생산자와 소비자가 같은 크기 제한을 지원해야 한다. Seg Nano의 기존 실행 계획은 약 20.6 MiB였으며, 확장 실행 계획을 지원하는 fxbX 커밋 `750145e`로 기존 EDF 846개를 그대로 다시 패키징했다. 두 이미지에서 박스와 마스크를 CPU 기준과 비교했고, 각각 98,224개 실행 단계의 NPU trace와 CPU 폴백 0건을 확인했다.

# Ordered FP32 LayerNorm의 epsilon 전달과 lane-mean 반올림

기준은 main `8173ce7c1db40b3b7385564e61b3d92cb72b0c09`, SDK2026.4.0, x86 PyTorch2.10.0, fxbX0.9.9다. opt-in ordered LayerNorm 경로의 수정이며 전체 모델 지원이나 모든 IEEE 입력에 대한 FMA 보장은 아니다. 기존 finite-normal 입력 계약, FP32 연산 경계, ABI와 bit-exact 판정을 유지한다.

## 발견한 문제

1. 기존 admission은 epsilon1e-5만 허용했다. 1e-6 허용을 단순히 넓히면 `execution_plan.py:_compile_group`가 원본 epsilon 없이 builder를 다시 불러 기본1e-5로 컴파일한다. 동일 shape/dtype인 서로 다른 epsilon의 그룹 키도 충돌한다.
2. lane-mean의 compensated FMA는 near-constant 입력의 double-rounding 경계에서 1~2 ULP 차이를 낼 수 있었다. 실제 257×1024 입력에서 첫 차이는318단계 중268번 FMA였다. 149번 행의 CPU0.9999997019767761/NPU0.9999997615814209가 뒤 평균·affine으로 전파됐다. CPU 순서 재현과 원본 native LayerNorm은 비트 일치해, NPU의 이 첫 FMA로 원인을 좁혔다.

## 수정

프로그램에 epsilon을 보존하고 그룹 서명·프로세스 작업 상세·컴파일 재생성에 전달한다. 지원값은 검증한1e-5/1e-6으로 제한한다. 기존1e-5 legacy 직접 호출은 유지한다. lane-mean도 기존 chunk-mean에 사용하는 compensated_odd 경로로 잔여 sticky bit를 보존한다. 관련 공통 소스가 ordered_norm의 source identity에 포함되고 무관한 pointwise 캐시는 영향을 받지 않는다. 기존 패키지를 수정하거나 캐시 checksum을 무시하지 않는다.

## 확인한 범위

- TripoSG 고정 체크포인트 `VAST-AI/TripoSG@2c1c516d22d58db486a058d98d31bb6177344e06`의 두 공식 이미지, 초기·중간·마지막을 포함한7개 LayerNorm에서 실제 입력14건을 보존했다. 샘플당 첫32행과 전체257행, 폭1024, FP32, epsilon1e-6이다.
- zero / constant / near-constant / high-variance 경계4건을 더했다. 32행의18건은 통과했지만257행의 near-constant는 최초 후보에서 실패했다. 실패 증거를 보존하고 허용오차를 바꾸지 않았다.
- lane-mean round-to-odd 후보로257행 전체18건의 출력·평균·역표준편차가 CPU와 비트 일치했다. 매건636개 공식Task, 미확인 compute 단계0, CPU 경로0, SDK fallback=False를 확인했다. 일부 프로파일러 span 기준시각 경고와 실제 Task 커버리지는 별도로 기록했다.
- 같은 shape32×128의 epsilon1e-5/1e-6 두 노드를 하나의 모델로 export→compile→GraphFXB 재적재했다. near-constant / normal / zero 3건에서 두 출력 모두 원본CPU와 비트 일치하고 미확인 단계·CPU 경로0이었다. near-constant의 두 CPU 출력이 서로 다름도 검사해 epsilon 혼동을 잡는다.
- 작은 CPU 회귀15개가 실제 서버 SDK에서 통과했다. Mac의 Torch 테스트는 중복 OpenMP 런타임으로 종료134했으며 우회 환경변수를 쓰지 않았다.

하드웨어 통합 재현:

```bash
PYTHONPATH=. python tests/hardware/probe_ordered_norm_epsilon_transport.py /tmp/ordered-epsilon-check
```

SDK·fxbX가 설치된 Python에서 비어 있는 단일 RNGD를 사용한다. 출력 폴더는 새 경로여야 한다. CPU 폴백을 끄고 canonical NPU 잠금 아래에서 실행한다. 일반 회귀는 `test_ordered_layer_norm_plan.py`, `test_compile_dispatch.py`, `test_compile_source_dependencies.py`다.

TripoSG 전체 이미지 인코더는 고정224px 위치 보간과 no-padding full4D mask를 CPU 동치 확인 후 사전검사했다.49개 ordered norm,92875개 region/219개 unique kernel이 승인됐지만, 이는 컴파일·전체 NPU 실행·3D 메시/UV/텍스처·엔진 검증 완료를 뜻하지 않는다. 전체 인코더 빌드는 별도 단계다. 이 문서의 통과 범위를 다른 width, 비정규·nonfinite·subnormal 도메인의 보장으로 확장하지 않는다.

추가 확인(같은 날): 폭512/768·32행에서도 각각 두 epsilon 그래프의 near-constant/normal/zero 총6건이 비트 일치·CPU경로0·미확인단계0으로 통과했다. 완전한 SDK2026.4.0/Torch2.10.0+cpu의 오프라인 일반 회귀는849개 통과·5개 skip이었다. FXB 모의 테스트의 Tensor.to가 실제 API의non_blocking 키워드를 누락한 문제는 테스트 객체의 두 메서드만 보완한다. 실제 SDK·런타임의 동작이나 수치 판정을 바꾸지 않는다. GitHub Actions는 계정 결제/spending limit 문제로 job이 시작되지 않아 로컬 서버 결과와 구분한다.

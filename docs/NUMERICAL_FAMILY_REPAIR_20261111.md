# exp · softplus · prefix scan · LayerNorm 수치 계약

범위: 작은 연산 특징과 실제 native FXB만 검증한다. 전체 모델 검증은 실행하지 않는다.
장비는 SDK2026.4.0, Torch2.10.0, fusion8/Single, CPU 모델 폴백 비활성화다.
실행 여부는 공식 NPU Task와 실행계획의 대응으로 확인한다.

## 판정 원칙

- 원래 허용오차와 사용자 승인 허용오차의 결과를 함께 기록한다.
- `abs_error <= atol + rtol * abs(reference)`를 원소별로 판정한다.
  전체 평균이나 상대오차만으로 0 근처의 오차를 과장하거나 숨기지 않는다.
- 유한→NaN/Inf, 부호·출력 클래스 위반, 표현 가능한 비영 값을 0으로 만드는
  FTZ는 별도 실패다. 컴파일 성공이나 출력 장치만으로 통과시키지 않는다.
- Torch 버전·CPU 벡터 프로파일·shape에 따라 기준 구현의 반올림이 달라질 수 있다.
  실제 SDK 호스트 기준과 독립적인 고정밀 기준을 구분한다.
- API 존재, DSL 생성, EDF 생성, NPU 실행, 수치 검증, 전체 모델 지원은 별개다.
  `python -m tplmachine.research.sdk_api exp cumsum softplus`는 공개 API의
  이름·시그니처만 조사하며 어떤 실행 성공도 주장하지 않는다.

## 확인된 결과와 다음 차단점

### exp

BF16 입력 전체 65,536개 비트 패턴과 rank3/min16 입력에서 통과했다.
IEEE 비트를 재구성하여 서브노멀을 보존하고 최종 변환의 RNE를 명시한다.
일반 VE exp 뒤에 단순 배율만 곱하는 방식은 작은 꼬리의 이중 반올림 때문에
통과하지 못했다. FP32 후보는 보상된 hi/lo 다항식과 잔차를 포함한 범위 축소로
개선했다. 개선된 FP32 경로는 경계값100,005개와 rank3 입력을 통과했다.
공통 typed API는 dense rank1..5, BF16은16..65,536원소, FP32는
1,024..65,536원소를 허용한다. FP32 직접16원소 후보는 공식 컴파일러의
`memory explosion`으로 거부됐다. 이는 NPU 수치 실패나 호스트 OOM의
증거가 아니다. 작은 입력은 새 확장 경로를 검증하기 전까지 사전 거부한다.

BF16 캡처 그래프는 실제 FXB로 생성하고 새 GraphFXB 로더 2개에서 입력을
3번씩 바꾸어 통과했다. 각 로더에서 기대한 계산 그래프 1개가 NPU trace로
확인되고 CPU 경로는 0개였다. 작은 FXB 생성·패키징은 약1.12초였다.
이는 전체 모델 성능이나 공식 LLM 아키텍처 등록의 증거가 아니다.
FP32도 같은 작은 캡처 FXB 게이트를 통과했다. 새 로더2개×입력변경3회에서
계산 그래프가 모두 확인됐고, 총12 NPU Task/CPU경로0이었다.
FP32 작은 FXB 생성·패키징은 약26.33초였다. 이 시간은 추론 지연이 아니다.

### cumsum

일반 랜덤 입력의 최대 절대오차는 약3e-6~8e-6이며
`atol=2e-6, rtol=3e-5`에서 각 랜덤 사례 3,072개 모두 통과했다.
하지만 상쇄 입력은 CPU 결과1이 NPU0이 되며, 중간 FP32 오버플로 후
회복해야 하는 입력은 CPU1이 NPU NaN이 된다. 이는 작은 오차가 아니다.
직접 F64 fetch를 넣은 공개 scan 후보도 이 사례들을 해결하지 못했다.

원인 가설은 FP32 scan과 CPU의 순차 FP64 누산 계약 차이다.
정수 limb로 순차 FP64 반올림을 재현하는 CPU 후보는 검증됐지만,
실제 NPU 수치 검증 전이므로 자동 경로에는 등록하지 않는다.
컴파일 자원 비용과 select 표현 제약은 수치 실패와 별도로 기록한다.

### softplus

서버의 Torch2.10 AVX512 기준과 다른 호스트의 Torch exp/log1p 결과를
동일한 정답으로 취급하지 않는다. 특히 아주 작은 꼬리에서 CPU SIMD
프로파일에 따른 최소 FP32 단위 차이가 관찰됐다.
사용자 승인 실용 기준은 `atol=4*2^-149`, `rtol=3e-5`다.
원래 엄격 기준의 실패 수, 실용 기준의 실패 수, 비영 FTZ와 클래스 실패를
모두 기록한다. 실용 기준도 원래대로 정확한 0·NaN·Inf의 계약을 요구한다.
기본 beta1/threshold20 이외 속성을 조용히 무시하지 않는다.
NPU 검증 전 후보는 연구용으로 남긴다.

### Whisper LayerNorm 특징

같은 Welford 계산 순서의 보상된 TwoProduct/TwoSum CPU 후보는 저장된
작은 입력22개를 통과했다. 그러나 일반 FMA 대체 primitive의 극단값은
실제 NPU에서 실패했다. 따라서 CPU 결과만으로 LayerNorm을 등록하지 않는다.
큰 생성 TCL의 컴파일 계획 비용을 줄이는 작은 단계 분할과 원래 계산 순서의
보존을 별도로 검증한다. 전체 Whisper는 실행하지 않는다.

## 재현 및 중단 구분

`tests/hardware/probe_exp_capture.py --out UNIQUE_DIR`는 작은 캡처 그래프의
FXB 생성·반복·공식 trace 검증을 수행한다. 다른 가족은 같은 폴더의
`probe_exp_family.py`, `probe_prefix_scan_accuracy.py`,
`probe_prefix_scan_integer.py`, `probe_accurate_layer_norm_device.py`를 사용한다.
후보별 작은 JSON은 `docs/validation/numerical-families-20261111/`에 보관한다.
큰 trace/EDF/원본 입력은 원격 실험 폴더에 남기며 Git에 넣지 않는다.

오래 걸리는 컴파일은 `research.jobs start`로 분리하고 `wait`의 pidfd 이벤트로
종료를 받는다. CPU가 동작하는 컴파일을 짧은 타임아웃으로 중단하지 않는다.
작업 생존 판단은 부팅 ID와 프로세스 생성 시각을 검사한다. 접속 중단 뒤
프로세스가 사라졌다면 `infrastructure_interrupted`, 컴파일 판정은 `unknown`이다.
남아 있는 EDF/성공 receipt를 먼저 재사용하고 중단된 단계만 재개한다.

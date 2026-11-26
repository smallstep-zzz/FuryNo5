# Julia-1의 큰 의미 구간 준비와 호환성

3번 서버의 SupersonicLabs/Julia-1 choice40 패키지는 선언한 설치 환경에서
실행된다. 기본 소비자의 Transformers 버전 불일치는 tokenizer 적재 실패이며,
모델 수식/칩 지원 실패로 판단하지 않았다. FHA의 공개 전 소비자 게이트와
사용법 버전 고정은 Furiosa-Hug-Anything PR #28, FuryFast UI는 No5 PR #38이다.

원본 revision `9c4e0c5870f7841fb74a23033eab723b3fea7bd7`, 체크포인트 SHA256
`df853bf7fe424420011f3d0c47a05d7341aa9eefa7fb9f203ea4aada4ad95b72`.
범위는 choice 한 문항·선택지 3개·결합 입력 최대 40토큰이다.

전체 BF16 의미 export는 원본 1,345연산이다. 원본 FP32 oracle을 먼저 고정하고
billing/shipping/access의 결정 일치와 relative L2 ≤ .02를 유지했다. 단일 그래프를
먼저 제출한 뒤, 실제 실패/자원 경계에 따라 528/424/319/74연산의 큰 구간 네 개로
분할했다. 아래 수정은 모델별 연산 구현이나 작은 TCL 집합을 추가하지 않는다.

- seeded 태그가 있더라도 literal training=False dropout과 dropout_p=0 SDPA는
  RNG를 소비하지 않는 추론 연산이다. 해당 두 계약만 허용하며 active dropout과
  state mutation은 계속 거부한다.
- 명시한 완전한 의미 구간에 이른 independent mask/cast가 포함되면 lexical 순서가
  호출 의존성과 다를 수 있다. split_module이 실제 의존성 순서로 호출하게 한다.
  모든 원본 ID의 배타적 포함과 root의 dispatch-only 검사는 유지한다.
- 큰 그래프 실험 도구는 이미 BF16인 모든 부동소수 PARAMETER를 확인한 경우에만
  기존 SDK BF16 parameter-casting 정책을 선택할 수 있다. FP32 가중치를 변환하지
  않으며 all-activation casting은 False다. 선택한 정책을 bundle에 기록한다.
  공식 SDK만의 preprocessing 대조 경로와 기존 Boolean cast helper도 연결한다.

CPU 회귀 10개 통과. FHA의 기존 named-check journal로 최초 실패 재현·CPU 의미·
이웃 거부 계약 3개 게이트(7개 focused tests)도 통과했다. 실제 원장과 로그는
[validation/julia-semantic-partition-20261126](validation/julia-semantic-partition-20261126/)에 있다.
이는 분할/준비 수정의 CPU 증거이며 전체 Julia의 새 NPU 산출물, 수치 승인이나
성능 개선을 뜻하지 않는다. 실제 NPU/패키지 결과는 별도 영수증이 필요하다.

실험 자료는 `/root/dongjin/julia-furyfast-20261126`에 보존한다. strict FP32용
compiler 정책에서의 Add/BitAnd 거부와, 표준 BF16 정책에서의 메모리 보호 종료는
구분한다. 보호 종료는 실제 OOM이나 연산 미지원 판정이 아니다. 검증되지 않은
literal/mask TCL 실험은 공통 경로에서 제외하고 별도 연구 자료로만 보존했다.

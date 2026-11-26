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

## 승인된 추가77GB 시도 결과

사용자가 같은3번 서버에서77GB 보호 한도로1회 추가 검증을 승인했다. 같은
528/424/319/74 구간, compiler threads4, BF16 policy와 고정 수치 기준을 유지했다.
첫 구간에서699.595초 뒤 peak77,002,297,344bytes에 도달해 보호 종료됐다.
cgroup OOM/oom_kill 이벤트는0이며 worker도 종료됐다. 새 구간/Runnable/패키지는
완성되지 않았고 후보 NPU 실행 및 ABBA 성능 비교는 수행하지 않았다. 추가 시도를
소비했으며 자동 재시도하지 않는다. 실제 승인·argv·소스 해시·결과는
[additional-budget-result.json](validation/julia-semantic-partition-20261126/additional-budget-result.json)에 있다.

기존 패키지는 frozen FP32 세 입력을 모두 통과했다. 결정이 일치하고 relativeL2는
.0114734/.0106862/.0060817(고정 기준.02)이다. 기존 실행 파일을 유지한다.

추가 컴파일 없이 다음 의미 경계의 CPU 검사만 수행했다. 임베딩·공통 attention
준비 / encoder0..7 / encoder8..15 / encoder16..21·최종 norm·전체 scoring head의
105/423/424/393연산으로 여전히 네 큰 구간이다. 원본1345연산을 배타적으로 모두
포함하고 세 입력 모두 원본 BF16 CPU 결과와 bitwise 일치했다. SDK compiler
진입점을 차단했다. Torch backend 발견 과정의 SDK 모듈 import 자체는 실행 증거로
판정하지 않는다. 경계안과 CPU 영수증은 같은 validation 폴더에 보존하며,
컴파일·NPU·성능은 미검증이다. 이 준비를 새 최적화 산출물이나 개선으로 표시하지 않는다.

컴파일과 CPU 검사 종료 후 FuryFast의 실제 측정 버튼으로 기존 파일을 다시
측정했다. 첫12.012381ms는 제외하고 후속30회의 중앙값8.680220ms,
p9512.001130ms다. 별도3초 연속 요청 구간의 NPU 평균61.61%, 프로세스
CPU344.21%(1코어100%)를 관측했다. 별도 diagnostic trace에서1956/1956 compute
단계를 연결하고 CPU경로0을 확인했다. 소형 영수증은
[baseline-final-ui-summary.json](validation/julia-semantic-partition-20261126/baseline-final-ui-summary.json).
이는 기존 산출물의 기준 재측정이며 최적화 개선 비교가 아니다.

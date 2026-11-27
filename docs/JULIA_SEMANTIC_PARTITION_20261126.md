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

## 컴파일 RAM 실패의 의미 경계 재분할

후속 사용자 요청으로 실패한 컴파일의 재분할을 진행했다. 최신 FHA를 읽었으나
기존 지침은 전체 그래프 시도/실패 경계 분할과 runtime HBM 안내에 흩어져 있었다.
host compiler RAM 보호 종료를 즉시 재분할로 연결하는 안내가 부족했고, 네 구간
상한도 실험 도구의 제한이었다. FHA PR #29와 이 저장소의 AGENTS/수정 가이드는
host RAM/OOM/resource timeout을 구별하고 의미 경계 분할을 우선하도록 연결한다.

실험 도구는 네 구간을 초과할 때 명시적 의미 구간/cut을 요구한다. 실제 split
child의 원본 노드 ID를 저장하고 전체 배타적 포함을 확인하며, 완료한 요청을
`stage.partial.json`에 남긴다. `--reuse`는 원본·SDK·compiler policy·파일 해시,
원본 구간·입력 ABI·rewrite가 일치할 때만 정확한 SDK replay hit 하나로 재사용한다.
파일/소스/정책 불일치는 거부한다. dtype/허용오차/CPU fallback 정책은 바꾸지 않았다.

105/423/424/393안에서 준비 구간은11.446초에 컴파일됐다. 독립 NPU 검사에서
재컴파일0·replay1·공식 NPU Task2·CPU경로0을 확인했다. 세 입력의 bool 출력은
정확히 일치했다. BF16 출력 차이는 진단값이며 최종 FP32 모델 기준을 대신하지
않는다. 뒤의8개 인코더 구간은645.292초에77GB 보호 종료됐다.

실패한8개 인코더를4개씩 나눈105/211/212/424/393안도 원본1345연산 전체와
세 CPU 입력의 bitwise 일치를 확인했다. 준비 구간은 fresh compile0·replay1로
재사용했지만 첫4개 인코더도580.331초에 peak77,167,464,448bytes로 보호 종료됐다.
OOM/oom_kill은0이다. 이 두 결과는 컴파일 자원 실패이며 NPU 연산 미지원 판정이
아니다.

두 인코더를 묶은12개 의미 구간도 CPU 세 입력을 통과했다. 실제 컴파일은
468.683초 뒤 `UnsupportedOpError`로 끝났으며, 실제 원인은 compiler의
`memory explosion ([83, 199, 533], [83, 199, 150] -> [83, 533, 83, 150])`다.
peak73,262,784,512bytes로 host guard 아래에서 발생했다. 이 숫자는 컴파일러의
내부 index label이며 입력 tensor shape라고 단정하지 않는다. FHA의 진단기는
이 사례를 일반 연산 미지원/host OOM과 분리해 compiler-memory-planning으로
연결한다. 점별 독립 원소의 alignment 조언을 attention/norm 축에 확대하지 않는다.

의미 경계를 바꾼8→4→2개 인코더3회는 기존 FHA journal에 실제 영수증 점검으로
기록했다. CPU regression은 통과, compile_abi는 실패, 전체 NPU는 pending이다.
3회 예산의 `attempt_budget_exhausted` 판정에 따라 추가 실행 결정을 요청했다.
다음 인코더1개 단위안은 준비105 +22개 인코더(첫52, 나머지53씩) +전체 헤드75의
24개 구간이다. 원본1345연산과 CPU 세 입력의 bitwise 일치를 확인했으며 아직
컴파일하지 않았다. 임의 연산별 TCL 분할이나 dtype/허용오차 완화는 포함하지 않는다.

공통 분할 CPU 검사11개, metadata/reuse 검사4개가 SDK 환경에서 통과했다.
FHA routing/optimization 검사28개와 skill 검증, 소스536개/Python문법334개 검사도
통과했다. [소형 결과 영수증](validation/julia-semantic-partition-20261126/semantic-repartition-result.json)에
시도별 상태를 보존했다. 전체 새 모델·독립 소비자·성능 개선은 아직 승인하지 않았다.

## 사용자 승인 추가1회: 11월27일 KST

사용자는 인코더1개 단위로 추가1회 검증을 승인했다. 3번의 SDK·원본 해시와
현재 FHA 지문을 확인하고, 같은77GB guard/컴파일 스레드4/수치 기준을 유지했다.
24개 구간은 준비105, 첫 인코더52, 나머지21개 인코더53씩, 전체 헤드75연산이다.
준비 구간은 정확한 replay1·fresh compiler0으로 재사용했다.

첫 인코더에서389.204초 뒤 `UnsupportedOpError`로 종료됐다. 원인은
`memory explosion ([294, 291, 291], [83, 291, 293] -> [294, 291, 83, 293])`다.
최대66,776,416,256bytes이며 guard 종료가 아니고 OOM/oom_kill은0이다.
내부 label을 실제 tensor 차원으로 해석하지 않는다. 전체 인코더 하나를 담은
52연산 그래프 안에서도 compiler planning 거부가 재현됐지만, 특정 원본 연산이나
layout 조합이 원인인지는 아직 확정하지 못했다. 뒤의22개 구간은 제출하지 않았다.

기존3회 journal을 유지하고, 사용자 승인 추가1회의 argv·소스 해시·실제 영수증과
named-check 결과를 연결된 extension으로 기록했다. 추가 승인1회는 사용 완료이며
새로운3회 예산으로 초기화하지 않았다. CPU regression은 통과, compile_abi는 실패,
전체 NPU는 pending이다. 전체 패키지·NPU·새 성능 비교는 없으며 기존 파일을 유지한다.
[추가1회 결과](validation/julia-semantic-partition-20261126/authorized-extra-result.json)를 참조한다.

후속 원인 분리안은 Attention/잔차와 MLP/norm/잔차를 완전한 구간으로 나눈다.
준비105 +첫 인코더42/10 +나머지 인코더43/10씩 +전체 헤드75로 총46개 구간이다.
원본1345연산의 배타적 전체 포함과 CPU 세 입력의 bitwise 일치를 확인했다.
이 안은 컴파일하지 않았으며 성능 개선이나 NPU 실행을 주장하지 않는다.

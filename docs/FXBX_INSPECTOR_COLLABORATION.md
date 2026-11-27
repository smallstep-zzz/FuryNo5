# 서버 선택과 FHA 협업

## 노트북 절전 중 원격 실험

컴파일·검증 파이프라인은 원격 호스트에서 분리 실행하고 서버 자체의 메모리 보호 한도와 절대 종료 시각을 적용합니다. 로컬 SSH 터널과 컨트롤러가 중단되어도 원격 작업과 결과 파일은 유지됩니다. 컨트롤러 복구 후 화면의 백그라운드 상태가 다시 연결됩니다.

`GET /api/experiments?server=3&model=MODEL_ID`는 호스트가 등록한 실험의 단계, 범위, 분할안 상태, 종료 시각만 반환합니다. `model` 생략 시 해당 서버 실험을 조회합니다. 받은 `rev`로 `&since=REV`를 보내면 변경이 없을 때 짧은 `{rev,unchanged:true}`만 반환합니다. 원시 반복 시간, 그래프, TCL, trace는 첨부하지 않습니다. 서버 간 읽기 전용 게이트웨이에서도 같습니다.

등록은 원격 데이터 폴더 `experiments/*-registration.json`의 `furyfast.experiment.v1` 문서로만 합니다. 호스트 관리자가 `id`, `label`, `scope`, 절대 `status_path`, 해당 패키지 경로 목록 `packages`를 지정합니다. 브라우저가 임의 파일이나 명령을 지정할 수 없습니다. 상태 JSON은 64KiB 이하의 일반 파일이어야 합니다. 단계 진행은 후보 채택이나 전체 모델 품질 검증을 뜻하지 않으며, 기존 모델은 별도 검토 전까지 유지합니다.

## 접속

사용자 컴퓨터에서 FuryNo5 소스를 실행합니다. 별도 웹 의존성은 없습니다.

```bash
python -m tplmachine inspect-hub --data .inspector-local --port 8877
```

화면은 `http://127.0.0.1:8877`, 서버 관리 화면은 `/servers`입니다. 기존 SSH 설정에서 3·5·9·19·25번 프로필을 가져옵니다. 선택한 서버의 모델, 그래프, TCL, 실측만 보여 주며 선택 변경 시 이전 서버의 늦은 응답을 버립니다. 단순 조회·연결은 모델을 실행하지 않습니다. 성능 버튼은 선택 서버의 기존 NPU lease/점유 검사 후 실행합니다.

서버 추가의 필수값은 이름·SSH 포트·인증파일입니다. 호스트 기본값은 `eval2.nxt.furiosa.ai`, 사용자 기본값은 `root`입니다. 다른 호스트는 접힌 추가 설정에서 입력합니다. 동일 host/user/port 중복은 거부합니다. 인증파일은 컨트롤러의 `.inspector-local/keys`에 0600, 저장소는 0700으로 보관하며 NPU 서버에 복사하지 않습니다. 기존 외부 키파일을 덮어쓰지 않고 이전 파일도 보존합니다. 이 폴더는 Git에서 제외합니다.

`연결·인증 재확인`은 해당 Inspector의 SSH 연결을 재생성합니다. 호스트 지문 불일치는 인증 실패와 구분하고 기존 known_hosts를 자동 삭제하지 않습니다. 일반 SSH 키는 자체 만료일이 없습니다. 함께 있는 OpenSSH `-cert.pub`의 만료 또는 연결의 인증 실패를 감지하면 갱신 필요를 표시합니다.

## 갱신 버튼 연결

실제 발급 명령이나 URL의 응답·인증 방식은 운영자가 제공해야 합니다. 현재 다섯 프로필에는 자동 발급 설정이 없으므로 재발급 완료로 표시하지 않습니다. 파일 교체는 사용할 수 있습니다.

무인 발급 명령이 있는 경우 컨트롤러를 중지하고 보호된 `.inspector-local/servers.json`의 해당 프로필에 `renew_command`를 argv 배열로 설정합니다. 예시 형식은 다음과 같습니다. 아래 경로는 설치된 도구가 아니라 운영자가 제공할 래퍼의 자리입니다.

```json
{"renew_command": ["/absolute/path/to/credential-renewer", "--profile", "3"]}
```

래퍼는 프로필의 `identity` 또는 인접 `-cert.pub`를 정상 발급된 값으로 안전하게 갱신하고 성공 시 0으로 종료해야 합니다. URL 발급이라면 운영자의 인증·응답 형식에 맞는 래퍼 안에서 요청합니다. 비밀값을 브라우저 문맥·LLM 입력에 포함하지 않습니다. 웹 API로 임의 명령을 등록하지 않습니다. 명령을 설정하면 관리 화면에 갱신 버튼이 나타나고, 실행 성공 후 SSH 재연결·인증을 확인합니다. 실패하면 성공 표시 없이 오류를 반환합니다. 로그인·브라우저 승인이 필수인 발급은 그 절차를 생략할 수 없습니다.

## 사용자가 지적한 부분 전달

1. 서버 → 모델 → 실행 구간 → 원본/TCL/성능 탭을 선택합니다.
2. 필요하면 화면의 텍스트나 TCL 줄을 드래그하고 짧은 질문을 적습니다.
3. `지적한 부분 고정`을 누르면 `3.p_...` 형태의 불변 참조가 만들어집니다. 화면을 다른 서버·구간으로 바꿔도 이 참조는 처음 대상과 질문을 유지합니다.
4. `참조 복사`의 호출 코드를 Codex/Claude/FHA에 전달합니다. 이미 협업 중이면 `inspect_point()`만으로 마지막 고정 참조를 가져올 수도 있습니다.
5. 클라이언트가 응답의 서버·모델·아티팩트·구간·revision을 파싱하여 확인 응답을 보내면 화면에 `FHA 대상 일치 확인`이 나타납니다. 현재 화면은 별도 `FHA 조회 확인` 표시를 갖습니다. 화면 선택이 바뀌면 이전 조회 확인은 더 이상 현재 화면에 적용되지 않습니다.

조회 확인은 **해당 클라이언트가 정확한 데이터를 조회했다는 증거**입니다. LLM이 의미를 이해했거나 추론을 정확히 했다는 보장은 아닙니다. 다른 대상이나 revision을 되돌려 보내면 HTTP 409로 거부합니다.

## Python 호출과 토큰 예산

FuryNo5가 import 가능한 환경에서:

```python
from tplmachine.inspector.client import InspectorClient, inspect_point

client = InspectorClient(consumer="FHA")
print(client.current())  # 최초: 최대 1.4KB의 문맥
print(client.current())  # 그대로라면 rev + changed:false만 반환
print(inspect_point("3.p_REFERENCE"))  # 질문 + 선택 요약, 전체 그래프 제외
print(inspect_point("3.p_REFERENCE", kinds=("tcl",), limit=20))
```

FHA 소스에서는 `from forge_fxbex.inspector import inspector_client, inspect_point`도 같은 클라이언트를 사용합니다. `current()`는 이전 snapshot을 Python 객체에 유지하고 다음에는 JSON merge patch만 반환합니다. 일반적인 unchanged 응답은 약 46바이트입니다. 새 프로세스가 매번 전체 입력을 출력하는 구조보다 장수명 도구에서 같은 client를 재사용하는 방식이 경제적입니다. 참조 재조회는 `since=이전_REV`를 사용할 수 있습니다. 바이트 수는 토큰 수와 다릅니다.

기본 출력에는 서버·짧은 아티팩트 ID·구간·질문·측정 요약·보존 여부만 넣습니다. 상세는 질문에 필요한 `ops`, `neighbors`, `tensors`, `tcl`, `metrics`, `identity` 중 하나씩 요청합니다. 기본 40개/줄, 최대 80개 및 32KiB입니다. TCL을 드래그하여 고정하면 첫 TCL 상세는 그 줄 범위를 사용합니다. 전체 그래프·TCL·trace는 매번 보내지 않습니다. 사용자가 고른 텍스트도 최대 300자, 질문은 최대 500자입니다. 추가 상세가 필요하면 다음 offset을 지정합니다. 아티팩트가 변경된 참조의 상세는 409로 거부합니다.

## REST와 서버 간 접근

컨트롤러는 사용자 컴퓨터 loopback 8877에 있습니다. 연결된 NPU 서버에는 SSH 역방향 포워딩으로 **읽기 및 확인 응답 전용** `http://127.0.0.1:8879`를 제공합니다. 따라서 3번 서버의 FHA도 사용자가 9번 서버에서 지적한 참조를 같은 주소로 읽을 수 있습니다. 관리·키 교체·선택 변경·측정 시작은 이 게이트웨이에서 거부합니다. 컨트롤러가 종료되면 서버 간 공유도 중단되며 원격 Inspector 자체는 남습니다.

`InspectorClient()`는 환경변수 `INSPECTOR_URL`이나 명시한 URL을 우선하고, 설정이 없으면 8879 게이트웨이를 탐지하여 사용합니다. 원격 서버 자체의 8877은 그 서버의 화면 상태만 나타냅니다.

| 호출 | 반환/효과 |
|---|---|
| GET `/api/context?since=REV` | 현재 사용자 화면의 요약/변경분 |
| GET `/api/context/detail?kind=tcl&rev=REV&limit=20` | 현재 화면의 필요한 근거, 오래된 rev는 409 |
| GET `/api/focus` | 마지막 고정 참조 ID |
| GET `/api/points/REF` | 고정한 질문·선택·요약 |
| GET `/api/points/REF?kind=neighbors&limit=10` | 고정한 대상의 필요한 근거 |
| POST `/api/points/REF/ack` | `{consumer,rev,target}` 정확한 대상 확인 |
| POST `/api/view/ack` | `{consumer,rev,target,session?}` 현재 화면 확인 |
| GET `/api/points/REF/receipt` | 고정 참조 조회 확인 |
| GET `/api/view/receipt?session=SESSION` | 현재 세션 조회 확인 |
| GET `/api/agent-contract` | 협업 계약, 시작할 때 한 번 읽기 |

REST의 `target`은 snapshot에서 `{server,model:model.id,artifact:model.artifact,component,entry,step:selection.id,kernel:selection.kernel}`로 구성합니다. 존재하지 않는 필드는 `null`입니다. Python 클라이언트는 이를 자동 처리합니다. 여러 브라우저를 구별할 때 명시적인 session을 사용하고, 특정 지적사항은 불변 참조로 전달합니다.

## FHA 최적화 실험의 검증 영수증

FHA의 호스트 측 `forge_fxbex.inspector.attach_optimization(package, verification=..., review=..., summary=...)`는
기존 검증·비교 결과를 `PACKAGE.optimization.json`으로 연결합니다. 전체 패키지 SHA,
기준·후보 아티팩트, 수치 검사, 공식 trace와 그래프 커버리지, 비교 결정을 확인한 뒤
원자적으로 기록하며 기존 영수증을 덮어쓰지 않습니다. 별도 웹 쓰기 API는 추가하지 않습니다.

화면의 성능 탭과 텍스트 문맥에 연결 상태가 나타납니다. 기본 문맥의 `optimization`에는
짧은 ID·결정·그래프 수·입력 수만 담고, `kind=optimization`을 명시하면 최대32KiB의
상세 영수증을 읽습니다. SDK 요청별 trace 연결 범위와 별도의 전체 패키지 검증을 구분합니다.
호스트가 작성한 검증 영수증이며 전자서명이나 자동 배포 승인은 아닙니다.

YOLO11 실제 실험에서는 교차 A/B 중앙값64.55→56.79ms, 처리량+14.65%를 확인했습니다.
변경은 무손실 RGB PNG 출력에 한정하며 NPU 프로그램·가중치는 같습니다. 3개 입력의
원시 출력·탐지·픽셀 일치와 독립 재로드의89/89 공식 그래프를 확인했습니다. 파일은7.83%
커졌으며 전체 데이터셋 정확도·네트워크 지연은 미측정입니다. FHA
`docs/validation/yolo11-inspector-fha-20261126/README.md`에 범위·원본 근거를 보존했습니다.

`GET /api/health`의 `worker_python`은 실제 측정 자식 프로세스의 interpreter입니다.
FHA 실험은 컨트롤러의 가상환경을 추측하지 않고 이 값을 사용합니다.

## 검증 기록

### 최적화 도구와의 연결 상태

FHA의 `tools.optimization_packet`·`tools.optimization_review`·`tools.forge_tune`과
FuryNo5의 `profile_hotspots.rank_hotspots`·`kernel_tuning.screen`은 기존 도구입니다.
현재 Inspector가 이들을 호출해 최적화 계획이나 후보 실행을 시작하는 기능은 없습니다.
정적 `audit-tcl`도 별도 `feat/tcl-performance-audit` 브랜치에 있으며 현재 Inspector
소스와 3번 서버 배치에는 포함되지 않았습니다. FHA `docs/TPLMACHINE.md`의
“TCL generation → measurement → optimization planning” 절에 실제 진입점·제약과
연결부 개선안을 정리했습니다. 수치 검증 없는 성능 결과를 합격 증거로 바꾸지 않고,
단위·입력 계약·아티팩트·SDK·측정 경계를 명시적으로 연결해야 합니다.

2026-11-26: 3/5/9/19/25번 서버에서 각각 15/9/36/2/12개 패키지 목록을 조회했습니다. 브라우저에서 3→9→3 전환, 3번 MiniLM Step 23 고정 및 실제 FHA 함수 호출 후 `FHA 조회 확인`·`FHA 대상 일치 확인`을 확인했습니다. 3번 서버에서 실행한 클라이언트로 9번 서버의 사용자 화면과 고정 참조를 읽는 경로도 확인했습니다. 문맥 최초 응답은 앞의 예제에서 881바이트였고 변경 없음 응답은 46바이트였습니다. Inspector 테스트 17개가 통과했습니다. 서버 연결 검증은 모델 실행 검증과 별개이며 이번 연결 확인에서 NPU 성능을 재측정하지 않았습니다. 상세 범위는 [검증 기록](validation/fxbx-inspector-20261126/collaboration.json)에 남깁니다.

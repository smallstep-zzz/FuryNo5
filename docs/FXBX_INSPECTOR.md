# FuryFast

### 공식 프로파일러로 병목 점검

`NPU 성능 측정`은 로드·첫 호출·반복 지연과 별도 공식 trace를 수집합니다.
성능 탭의 **OFFICIAL DEVICE HOTSPOTS**에서 가장 긴 Task 시간 창을 먼저
확인합니다. 겹쳐 실행한 클러스터 Task는 한 번만 집계합니다. H2D/D2H는
해당 공식 이벤트가 있을 때만 표시하며, 누락은 0이 아니라 미확인입니다.
Task 시간 창은 원본 연산·컴파일 분할·EDF 내부 타일의 개수가 아닙니다.
VE/DPE별 시간과 원본 연산 연결은 trace가 제공하지 않으면 미확인으로 남깁니다.

FHA·Codex는 먼저 `/api/context?since=REV`로 화면 변경만 읽습니다.
`measurement.profile_available=true`이면 필요한 경우에만
`/api/context/detail?kind=profile&rev=REV&limit=3`을 호출합니다.
이 응답에는 상위 세 시간 창, 측정 job, trace SHA-256과 관측 범위만 포함됩니다.
사용자가 고정한 지점은 `/api/points/REF?kind=profile&limit=3`으로 읽습니다.
원시 trace와 전체 TCL을 매 대화에 첨부하지 않습니다.

기존 공식 trace도 SDK/NPU 없이 같은 분석기로 요약할 수 있습니다.

```sh
python -m tplmachine.inspector.profiling trace.json --output hotspots.json
```

개선은 관측 근거 → 고정 수치 검사 → 새 프로세스의 실제 NPU 검증 → 첫 호출을
제외한 A/B/B/A 비교 순서로 진행합니다. 진단을 위한 작은 구간 실행 결과를 전체
모델 성능으로 표시하지 않습니다. 최종 비교는 같은 입력·정밀도·배치·SDK·완료
경계로 수행하며, 변동 범위가 겹치거나 수치 검사가 실패하면 기존 모델을 유지합니다.

FuryFast는 FXBX의 실행 계획, EDF가 대체한 원본 ATen 구간, 텐서 의존성, 공개 TCL과 실제 NPU 성능을 함께 보는 웹 도구입니다. FuryNo5 소스에 포함되며 프런트엔드 빌드나 추가 웹 프레임워크가 필요 없습니다.

전체 파악·최적화 검토·AI 토큰 사용을 고려한 별도 [UI 시안과 대화 설계](FXBX_INSPECTOR_UX.md)는 웹의 `/design`에서 확인합니다. 시안은 실제 데이터에 연결하며 기존 실행 화면과 분리했습니다.

여러 서버를 선택·추가하고, 사용자가 지적한 부분을 고정하여 FHA의 정확한 조회 여부를 확인하는 방법은 [서버와 협업 API](FXBX_INSPECTOR_COLLABORATION.md)를 참고합니다. 사용자 컴퓨터에서는 `FuryNo5 inspect-hub`를 실행합니다. 등록된 3·5·9·19·25번 서버를 SSH로 연결하며 인증파일은 로컬에 보관합니다.

```bash
FuryNo5 inspect-web --root /path/to/models --tcl-root /path/to/tclmachine/artifacts --port 8877
# 설치하지 않은 소스에서는 python -m tplmachine inspect-web ...
```

기본 주소는 `http://127.0.0.1:8877`입니다. `--root`와 `--tcl-root`는 여러 번 지정할 수 있습니다. 패키지 목록은 지정된 루트 안에서만 읽고, 모델 코드·가중치·EDF는 단순 조회 시 실행하지 않습니다. 검사 화면의 무결성 지문은 메타데이터 지문입니다. 실제 실행 전 전체 패키지 검증은 fxbX가 담당합니다.

## 화면

- 모델 → 컴포넌트 → 진입점 → EDF 구간을 선택합니다. 그래프의 화살표는 보존된 텐서 의존성입니다. 30개씩 탐색·검색하거나 표로 볼 수 있습니다.
- 원본 구간 탭은 모듈 경로, 원본 ATen 연산, EDF 멤버·SHA-256, 텐서 shape/dtype/stride를 보여 줍니다.
- TCL 탭은 동일 EDF SHA-256에 연결된 공개 소스만 보여 줍니다. EDF 역분석은 하지 않습니다.
- 성능 탭은 실제 측정 결과와 구간별 공식 Task 시간, 원본 JSON·trace 링크를 제공합니다. 과거 결과를 새 아티팩트의 결과로 재사용하지 않습니다.

전체 YOLO11을 4개 큰 실행 단위로 묶은 최종 비교는
[YOLO11 전체 범위 검증](YOLO11_WHOLE_COARSE_20261126.md)에 기록합니다.
이전 한 블록 실험과 실패한 단일 TCL 후보는 [과거 부분 검증](YOLO11_COARSE_20261126.md)입니다. 성능 탭의 FHA
영수증은 컴파일 제출·전체 Runnable 호출·내부 Task를 구분하며, 기존 CPU 수치
기준 통과와 비트·PNG 픽셀 동일성도 구분합니다. 고정 수치 기준 모드는 기준
소스 해시·기준 계약 지문·입력/참조/출력 해시를 같은 A/B 계약에 묶습니다.
호스트 소유 검증 기록이며 데이터셋 정확도 승인이나 독립된 원격 증명은 아닙니다.
TCL이 일부 공개 입력 조각만 보존된 경우 `SOURCE SCOPE`와 상세 API에 해당
범위를 명시합니다. 전체 컴파일 결과의 소스라고 추정하지 않습니다.

FuryNo5 `export_model`과 `export_program`은 새 패키지 옆에 `model.fxbx.inspector.json`을 보존합니다. 실행 아카이브는 바꾸지 않습니다. Sidecar는 실행 계획의 커널 SHA·진입점·source identity에 바인딩되며, 불일치하면 원본 매핑에 사용하지 않습니다. 함께 이동해야 합니다. 원본 노드는 **producer rewrite 후의 prepared ATen 그래프**입니다. 한 원본 영역을 여러 EDF로 분해한 경우 각 EDF가 그 영역의 fragment임을 기록합니다. 이는 고수준 모델 소스의 모든 연산에 대한 자동 역매핑을 뜻하지 않습니다.

기존 native 패키지는 입출력 텐서·scope까지만 남아 있을 수 있습니다. 기존 SDK 리플레이 패키지는 각 컴파일 요청의 정확한 ATen 노드를 표시하지만, 고유 요청 목록만 있는 경우 요청 간 실행 순서·간선은 만들어 내지 않습니다. 과거 TCL은 원래의 contract cache를 `--tcl-root`로 연결합니다. 여러 단계의 번들 FXBX도 조사합니다. 중첩 파일당 1GiB, 전체 2GiB의 조사 한도를 넘으면 명시적으로 표시합니다.

## 보존된 큰 단위 SDK 그래프

`coarse/stage.json`·dispatch·원본 region inventory가 패키지와 커널/준비 그래프
해시에 모두 맞으면 실제 `forward` DAG를 표시합니다. 비연속 원본 분기도 같은
블록으로 유지하며 실제 live tensor 참조에서만 간선을 만듭니다. 입력/중복/해시가
맞지 않으면 추정하지 않고 raw `compile requests`로 되돌립니다. 진단 요청은 실제
모델 실행 네 구간 수에 포함하지 않습니다. 공개 helper TCL도 Runnable·prepared·
rewrite 해시를 확인하며 전체 EDF 생성 소스라고 표시하지 않습니다.

predict 측정에도 호스트가 검증한 큰 구간 marker를 전달하여 공식 Task를 연결합니다.
네 구간 모두 Task가 있고 CPU fallback 이벤트가 없을 때만 `confirmed`입니다.
호스트 profile의 선택적 `runtime.python`·`runtime.pythonpath`는 이미 설치된 절대
경로만 사용하며 브라우저가 바꿀 수 없습니다. SDK를 자동 설치하지 않습니다.
`/api/health`의 `source_stamp`로 Python·웹 소스까지 확인하고, hub는 구버전 agent를
기존 설정으로 갱신합니다. 활성 측정 중에는 갱신을 미룹니다.

## 실제 측정

측정 버튼은 새로운 SDK 자식 프로세스를 띄웁니다. 기존 fxbX의 canonical NPU lock과 `furiosa-smi ps`로 독점 사용을 확인합니다. 점유 중이면 HTTP 409로 거부하며 다른 작업을 종료하지 않습니다. lease는 자식 프로세스의 종료·NPU 자원 정리까지 유지합니다. 기본 timeout은 1,800초이며 `--timeout`으로 조절합니다.

측정은 다음 순서입니다.

1. SDK·패키지 검증 및 로딩 시간을 별도 기록합니다.
2. 프로파일러 없이 첫 호출을 동기화 완료까지 잽니다. 새 프로세스에서 로드한 첫 호출이며 OS·체크포인트 캐시는 비우지 않습니다.
3. 같은 프로세스에서 3~100회 반복하고 개별 시간·중앙값·평균·p95를 저장합니다. **첫 실행은 이 통계와 반복 시간 차트에서 제외**하며 별도로 표시합니다. 기본 반복 10회는 첫 실행 1회 뒤에 측정한 유효 표본 10개를 뜻합니다. 기본 state reset은 각 반복 전에 실행하며 시간에서는 제외합니다.
4. 점유율은 별도 3초 이상 연속 실행 구간에서 공식 SMI JSON과 Linux `/proc`로 관측합니다. 이 구간에는 reset 비용이 포함됩니다. 짧은 단일 호출의 점유율로 해석하지 않습니다.
5. 별도 요청에서 `furiosa.torch.profiler.Profiler`와 `FXBX_TRACE_STEPS=1`을 켭니다. native 계획의 개별 `execution_plan::entry::index::kernel`과 공식 Task 이름을 매칭합니다. 구간의 겹친 device interval을 합집합으로 계산하고, 프로파일된 host span과 구분합니다. 겹친 시간을 더하거나 warm latency에서 빼지 않습니다.

NPU 점유율은 장치별/코어별 원시값, 프로세스 CPU는 worker 및 자식 트리의 사용률(1코어=100%), 시스템 CPU는 전체 코어 기준 비율입니다. 샘플에 phase를 기록하며 UI의 NPU/CPU 카드에는 별도 utilization 구간만 사용합니다. 원본 샘플에는 로딩·추적·정리 단계도 남습니다. SMI 샘플이 없으면 `—`로 표시합니다.

CPU fallback을 비활성화합니다. SMI 점유율은 NPU 계산 증명이 아닙니다. native 계산 구간마다 공식 Task가 관측됐는지 별도 판정합니다. 어댑터 내부 trace와 컴포넌트별 상관관계를 확보하지 못한 경우 해당 커버리지는 `not_established`입니다. 성능 측정은 수치·모델 품질 승인 검사가 아닙니다.

측정 방식은 [Furiosa 공식 SMI](https://developer.furiosa.ai/latest/en/device_management/system_management_interface/furiosa_smi_cli.html)와 설치된 Furiosa Torch의 공개 Profiler API를 사용합니다. 정적 TCL 예상 cycles는 실제 시간으로 바꾸어 표시하지 않습니다.

### 입력과 어댑터

최상위 native 실행 계획은 tensor contract에 맞는 상수 입력으로 측정합니다. 입력은 결과에 `synthetic constant tensors`로 기록되며 실제 데이터셋 성능으로 주장하지 않습니다. 텐서당 512MiB 한도가 있습니다. native checkpoint는 기존 fxbX 로더로 해시 검증 후 읽습니다.

이미지·텍스트 파이프라인은 호스트 소유 JSON 파일로 predict 입력을 지정합니다. 서버 실행 시 `--profiles /path/profiles.json`을 추가합니다. 프로파일은 패키지 경로를 정확히 키로 사용합니다. 웹 요청은 명령, Python 코드, 패키지 경로, 입력을 새로 주입할 수 없습니다.

```json
{
  "/absolute/model.fxbx": {
    "kind": "predict",
    "inputs": {"image": "unused"},
    "asset_inputs": {"image": "bus.jpg"}
  },
  "/absolute/image-model.fxbx": {
    "kind": "predict",
    "inputs": {"prompt": "A red fox", "seed": 0, "output": "{run_dir}/result-{request}.png"}
  }
}
```

`asset_inputs`는 검증·추출된 해당 패키지 내부 파일만 참조합니다. `{run_dir}`·`{request}`는 실행별 새 출력 경로에 사용합니다. `kind=native` 프로파일에는 입력별 `fills`, 선택적 `weights`, `reset_between_requests`를 지정할 수 있습니다. 예측형 프로파일의 시간은 선택한 컴포넌트 한 개의 시간이 아니라 **전체 패키지 predict**입니다. 어댑터 자체 계측이 남을 수 있으며 결과에 이를 명시합니다. 호스트가 프로파일을 제공하지 않은 어댑터는 측정 버튼을 비활성화합니다.

## FHA · Claude · Codex 협업

스크린샷 없이 HTTP 또는 호스트 파일로 같은 선택 문맥을 읽습니다.

`GET /api/experiments?server=ID&since=REV`는 백그라운드 작업의 단계와 짧은
입력 범위를 반환합니다. `input_profile`의 `native_capacity`, `target`,
`compiled_length`, `cpu_validated`, `npu_validated`는 원본 한도·서비스 목표·컴파일
길이·실제로 대조한 입력 길이를 구분합니다. 실험 목표는 현재 선택한 패키지의
지원 범위가 아닙니다. 원문 프롬프트·토큰 배열·전체 trace는 기본 응답에 넣지 않습니다.
호스트 등록의 `status_paths`에는 CPU 준비와 컴파일 등 최대3개 영수증을 둘 수
있으며, 가장 최근 파일을 읽습니다. 최신 영수증이 손상되면 과거 성공으로 대신하지 않습니다.

```bash
curl -s http://127.0.0.1:8877/api/context.txt
python -m tplmachine.inspector.agent context
python -m tplmachine.inspector.agent context --since PREVIOUS_REV
python -m tplmachine.inspector.agent detail --kind tcl --rev CURRENT_REV --offset 0 --limit 40
python -m tplmachine.inspector.agent models
python -m tplmachine.inspector.agent model --model MODEL_ID
python -m tplmachine.inspector.agent select --model MODEL_ID --component model --entry forward --step 23
python -m tplmachine.inspector.agent benchmark --model MODEL_ID --component model --entry forward --repeats 10
python -m tplmachine.inspector.agent job --job JOB_ID
```

`GET /api/context` 또는 `/api/context.txt`는 마지막 선택의 **짧은 의미 요약**, `?session=ID`는 해당 브라우저/agent 세션의 요약입니다. 기본 요약은 `inspector.ctx.v2`, 최대 1.4KB UTF-8 JSON이며 모델·아티팩트 지문, 컴포넌트/진입점/탭, 선택 구간, 호출·EDF 수, 핵심 실측과 원본/TCL 보존 상태를 담습니다. 원본 노드·TCL 전문·전체 그래프·raw trace는 기본으로 보내지 않습니다. 바이트 수는 모델별 실제 토큰 수와 다릅니다.

`?since=REV`를 붙이면 해당 revision 이후 JSON merge patch만 반환합니다. 변경이 없으면 `changed:false`, 서버의 128개 revision 이력에 기준이 없으면 `reset:true`와 짧은 snapshot입니다. 상세는 `/api/context/detail?kind=ops|neighbors|tensors|tcl|metrics|identity&rev=REV`로 요청합니다. 기본 40개 항목/줄, 최대 80개 및 32KiB입니다. `rev`가 현재 선택과 다르면 HTTP 409로 새 문맥을 요구합니다. `/api/agent-contract`는 첫 협업 때 읽는 짧은 계약입니다. agent `model`도 기본으로 컴포넌트 요약만 출력하며 전체 그래프는 명시적인 `--full`에서만 출력합니다.

호스트의 짧은 요약 파일은 `--data/context.json`, `context-SESSION.json`입니다. 원본 근거는 별도 내부 `context-full*.json`에 보존하며 AI 기본 입력으로 읽지 않습니다. 세션별 파일과 공유 마지막 선택을 함께 남깁니다. 여러 브라우저가 협업할 때 상대 session ID와 `rev`를 확인합니다. agent의 선택은 파일을 갱신하며 다른 브라우저의 로컬 화면을 강제로 바꾸지 않습니다.

API:

| 경로 | 역할 |
|---|---|
| GET `/api/models` | 모델 ID·경로 목록 |
| GET `/api/model?id=ID` | 그래프·EDF·TCL·최근 실측 |
| POST `/api/select` | `{model, component, entry, step, session, view}` 선택 |
| POST `/api/benchmark` | `{model, component, entry, repeats}` 측정 요청 |
| GET `/api/job?id=ID` | 상태 |
| GET `/api/job?id=ID&file=result.json` | 실측 결과 |
| GET `/api/job?id=ID&file=trace.json` | 공식 raw trace |

## 설치와 접속

현재 통합 화면은 사용자 컴퓨터의 `http://127.0.0.1:8877`입니다. 연결 관리자는 `.inspector-local`에 저장하고 NPU 서버의 `/root/dongjin/furyno5-inspector-agent`를 통해 각 모델 목록을 조회합니다. 여러 서버를 사용할 때 별도 `ssh -L 8877:...` 명령은 필요 없습니다. 연결된 NPU 서버의 FHA는 `http://127.0.0.1:8879/api/context.txt`에서 사용자가 마지막으로 보고 있는 서버/세션을 읽습니다. 서버 자체의 8877이나 context 파일은 해당 서버의 상태만 담으므로 다른 서버를 선택한 사용자의 최신 화면으로 간주하지 않습니다.

### 최초 3번 서버 측정 설치 기록

2026-11-26 작업 폴더: `/root/dongjin/furyno5-inspector-20261126`.
실제 모델: `/root/.cache/fxbex/models`, TCL: `/root/.cache/tclmachine-artifacts`.
실측·선택 상태: `/root/.cache/furyno5-inspector`.
기존 SDK interpreter를 재사용하며 SDK·드라이버는 변경하지 않았습니다. 서버의 `launch.json`, `server.pid`, `server.log`로 실행 설정·프로세스·오류를 확인합니다.

단일 서버로만 접속할 경우 (통합 관리자가 이미 8877을 사용한다면 다른 로컬 포트 사용):

```bash
ssh -N -o ExitOnForwardFailure=yes -L 8877:127.0.0.1:8877 furiosa-npu3
# 브라우저 http://127.0.0.1:8877
# 서버의 FHA/Claude/Codex는 직접 http://127.0.0.1:8877/api/context.txt
```

서버는 loopback에만 bind합니다. 공개 포트·인증 없는 인터넷 서비스를 추가하지 않습니다.

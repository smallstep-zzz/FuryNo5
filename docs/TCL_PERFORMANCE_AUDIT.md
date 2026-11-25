# 모든 TCL의 정적 예상 비용을 한 번에 점검하기

**이 도구는 실제 병목을 판정하는 주된 수단이 아닙니다.** 컴파일 전 후보를 선별하는 보조 정보로 사용합니다.
실제 지연 시간·최적화 효과는 기존 EDF의 공식 실행 추적과 완료를 기다린 반복 실측으로 판단합니다.

```bash
furyNo5 audit-tcl --sources ./tcl -o ./audit
```

`audit/REPORT.md`가 사람이 읽는 보고서이고 `audit/report.json`이 전체 결과입니다.
TCL만 있으면 됩니다. EDF 생성, 모델 로딩, NPU 실행은 하지 않습니다.
우선순위 표의 링크를 누르면 해당 커널만 담은 작은 `parts/SHA.json`을 볼 수 있습니다.

현재 공식 TCL 평가 명령은 다음과 같습니다.

```bash
furiosa-tcc --evaluate-tcl --target-npu renegade-8pe kernel.tc
```

반환값은 **컴파일러가 예상한 사이클 수**입니다. `cargo furiosa-opt`의 Rust 커널
컴파일·스케줄 분석과 진입점이 다릅니다. 평가기가 내부 IR·스케줄 계산을 수행할 수는 있지만
이 경로에서 EDF 출력은 요구하지 않습니다. 실제 NPU 시간은 별도 실행으로 확인합니다.
확인되지 않은 클록으로 사이클을 ms로 환산하지 않습니다.

## 여러 모델과 실행 계획

```bash
furyNo5 audit-tcl --sources ./model-a/tcl --sources ./model-b/tcl -o ./audit-all
furyNo5 audit-tcl --plan ./model-a.fxbx.plan --plan ./model-b.fxbx.plan -o ./audit-plans
```

모델 이름 분기는 없습니다. `.tc`·`.tcl` 폴더를 재귀 수집하거나
FuryNo5 `.plan/execution-plan.json`과 인접한 커널 계약 JSON을 읽습니다.
계약의 `graph_metadata`에 보존된 TCL 원문과 SHA를 확인하고, shape·dtype·stride·연산군·scope와
계획의 커널 호출 횟수를 연결합니다. **EDF 파일이 없어도 계약 JSON과 TCL 원문이 있으면 분석합니다.**
여러 entry가 있으면 각 entry를1회씩 펼친 정적 호출 수입니다. 실제 decode 반복·요청 빈도·조건 분기의 실행 횟수를 추측하지 않습니다.
가중치·EDF는 열지 않습니다. 패키지 안에만 있고 TCL이 보존되지 않은 커널은
소스 누락으로 기록합니다. 이전 캐시에서 소스를 못 찾았다고 임의 재컴파일하지 않습니다.

같은 TCL은 여러 모델에서 사용돼도 한 번 평가합니다. 원래 모델·커널·계약·호출 횟수는 각각 유지합니다.
평가 캐시 키에는 TCL SHA, 대상 NPU, 실제 평가기 경로·바이너리 SHA·버전·도움말·평가 정책이 포함됩니다.
같은 캐시를 다음 실행에서도 사용하며 변경된 소스나 도구는 별도 평가합니다.

## 보고서를 읽는 방법

- `rows`: 모든 TCL의 예상 비용·원문 경로·계약·shape·dtype·사용 위치와 평가 실패 정보.
- `plans`: 모델 계획별 비용을 확보한 호출 수, 연결된 호출 수, 알려진 사이클 합과 수집 누락.
- `families`: 연산군별 양수 비용 확보·0 응답·분석 불가 수. 평가기에서 빠지는 연산군을 함께 확인합니다.
- `estimated_serial_cycles_sum`: 호출 횟수×예상 사이클. 최적화 순서를 정하는 정적 합입니다.
  전송·호스트 디스패치·동시 실행·캐시 효과를 포함한 실제 모델 지연 시간이 아닙니다.
- `batches/`: 공식 평가 명령·로그·실패 그룹·재현 정보. 실패·타임아웃·알 수 없는 출력은 비용0으로 간주하지 않습니다.
- `runtime_acceptance=false`: 이 보고서만으로 수치 정확도·NPU 실행·성능 합격을 선언하지 않습니다.

평가기가 정상 종료하면서 `0`을 반환하는 TCL은 `unmodeled`로 구분하고
`reported_cycles=0`, `estimated_cycles=null`로 보존합니다. 실제 비용0이나 실행 불가로 판단하지 않습니다.
이 값은 양수 사이클을 학습하는 예측기의 교사 데이터로 사용하지 않습니다.
`unmodeled`는 보고서의 보수적인 분류이며 평가기 구현에서 비용 모델이 누락됐다고 확정한 명칭이 아닙니다.
9·19번에서 실제 concat 원시 출력이 `0\n`임을 별도로 확인했고, 16MiB concat의 공식 플롯은
4개 명령 모두 `Noop`·`0 cycles`였습니다. 레이아웃/별칭 처리나 입출력 준비 비용의 평가 범위는
실제 실행과 대조해야 합니다. 0을 우리 코드의 소수점 절삭이나 실제 무료 실행으로 해석하지 않습니다.
같은 TCL을 EDF로 만들어1,000회 반복하면 concat4KiB는82.008ms,16MiB는109.215ms가 관측됐습니다.
회당 약82µs·109µs는 SDK 호출·동기화를 포함한 완료 시간이며 순수 NPU 산술 시간이 아닙니다.
[반복 측정 범위와 원본 SHA](validation/tcl-audit-20261125/README.md#정적0-응답과-실제-반복-시간)를 참고합니다.
보고서가 커지면 전체 행은 `rows_index`가 가리키는4MiB 분할 JSON에 저장하며 기준 비교도 이를 읽습니다.

### 이전보다 느려진 후보

```bash
furyNo5 audit-tcl --plan ./model.fxbx.plan --baseline ./before/report.json -o ./after
```

기본 기준은 같은 **선언된 계약**에서 예상 사이클이 이전의1.5배 이상인 후보입니다.
`--slowdown-ratio 1.2`처럼 바꿀 수 있습니다. 입력·출력 shape/dtype/stride, 규칙과 recipe를 비교하며
기준 구현이 여러 개여서 모호하면 자동으로 가장 빠른 것을 고르지 않습니다.
선언된 계약이 같아도 두 코드의 의미·반올림·출력 정확성이 같다는 증명은 아닙니다.
도구나 정책이 달라진 비교는 경고를 표시합니다. 기준 보고서가 없으면 비용 순위를 제공하며
“예상보다 느리다”는 판정을 만들지 않습니다.

## Python에서 호출하기

```python
from tclmachine import audit_tcl

report = audit_tcl(
    sources=["./model-a/tcl", "./model-b/tcl"],
    plans=["./model-a.fxbx.plan"],  # 호출 횟수·사용 위치가 필요할 때
    output="./audit-new",
    workers=2,
    total_threads=16,
)
print(report["estimated"], report["new_tool_calls"], report["reused_evaluations"])
```

기본값은2개 평가 프로세스×8스레드로 총16스레드입니다.
`--workers 4 --total-threads 16`이면4×4가 됩니다. Python의 반복문으로 차례차례 기다리지 않고
기존 결과 캐시·작업별 잠금·프로세스 감시를 재사용합니다. LLM 호출은 없습니다.

`--timeout`은 평가1건의 제한이며 기본120초입니다. 타임아웃은 평가 실패로 기록하고 다음 소스로 진행합니다.
TCL 파일당1MiB·한 번의 고유 원문256MiB가 수집 한도입니다. 더 큰 자료는 입력을 나누고 같은
`--data-root`를 사용합니다. 내부 평가는4096개씩 나누며 나머지를 조용히 생략하지 않습니다.
기존 출력 폴더를 덮어쓰지 않습니다. 캐시 기본 위치는 `~/.cache/furyno5/tcl-audit`입니다.
데이터 수집은 기존 저장 공간 한도를 적용합니다. 공유 서버에서는 실제 cgroup 메모리 여유를 확인하고
서버의 전체 메모리 가드 아래에서 실행합니다. NPU 미사용이 CPU 메모리 무사용을 뜻하지는 않습니다.

도구가 없거나 모든 소스가 누락돼도 가능한 실패 보고서를 작성하고 CLI는 종료코드2를 반환합니다.
평가 일부가 실패한 경우에는 종료코드만 보지 말고 비용 확보 수·누락·오류를 확인합니다.
SDK 설치·모델 다운로드·커널 수정·재패키징·게시를 자동으로 실행하지 않습니다.

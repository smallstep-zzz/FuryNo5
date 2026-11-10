# TCLMachine이 완료를 판정하는 FXB 생성

`build_verified_model`은 생성, 패키징, CPU 기준 계산, 새 프로세스의 fxbX 재적재/실행을 한 호출로 끝낸다. 검증을 통과해야 최종 `.fxb` 경로를 만든다. 검증 실패는 `VerifiedBuildError`이며 후보와 오류 증거는 남는다. fxbX는 기존 `GraphFXB`, safetensors 가중치 적재, 실행·상태 관리만 수행한다. 그래프 의미 분석이나 새 컴파일 엔진을 fxbX에 추가하지 않는다.

```python
import torch
import tclmachine

model = torch.nn.Sequential(torch.nn.Linear(8, 12), torch.nn.ReLU(),
                            torch.nn.Linear(12, 8)).bfloat16().eval().requires_grad_(False)
x = torch.randn(4, 8, dtype=torch.bfloat16)
report = tclmachine.build_verified_model(
    model, (x,), './model.fxb',
    validation_inputs=[(x + .5,)],
    atol=.02, rtol=.02, repeats=3, compile_workers=2,
)
assert report['status'] == 'verified'
```

TCLMachine이 허용 오차를 자동 완화하지 않는다. `atol`, `rtol`은 사용자가 지정한다. FP32/정수 등 다른 계약은 해당 연산 규칙이 실제로 지원해야 한다. 입력/CPU 기준 출력/가중치는 현재 평탄한 연속 CPU tensor로 제한한다. 모델의 모든 모듈이 eval이고 parameter/buffer가 frozen이어야 한다. 지원하지 않는 연산을 새로 지원하는 API가 아니며, 기존 export 규칙의 실패는 그대로 보존한다.

`validation_inputs`는 실제 값이 달라지는 외부 입력 tuple들의 목록이다. shape/dtype/stride는 예제와 같아야 한다. 입력 없는 정적 상수 그래프는 변경 입력 검사를 적용하지 않는다. 예제, 변경 입력, 마지막 입력 반복, reset 후 예제의 순서로 비교한다. 상태 모델은 `state_inputs`, `state_updates`, `user_output_indices`를 기존 export_model과 같은 의미로 지정한다. validation_inputs에서는 상태 인자를 빼고 전달한다. 상태 예제는 runtime의 zero-init과 일치해야 한다. CPU 기준 경로도 동일하게 순차 상태를 갱신한다.

## 독립 프로세스 검증

검증 worker는 모델 객체나 모델 Python 소스를 받지 않는다. FXB, 외부 가중치, 입력과 CPU 기준 출력만 읽는다. `tclmachine`/`tplmachine` import를 차단하고 public compiler 호출과 subprocess 실행을 금지한다. 모든 호출에서 출력 shape/dtype을 보존하는지와 CPU 수치 일치를 검사한다. 공식 trace의 모든 compute 실행 계획 span에는 대응하는 NPU Task가 필요하고 `run_by_cpu` 경로가 있으면 실패한다. Task 면제는 계약에 명시한 zero-input `static_value_preparation`만 허용하며, 단순히 입력이 없다는 이유로 compute 단계의 Task 누락을 허용하지 않는다. 준비 값도 span과 수치 비교는 필요하며 NPU 계산으로 표시하지 않는다.

기본 반복 횟수 3, 새 프로세스 timeout 600초다. timeout이면 자기 replay worker 프로세스 그룹만 TERM으로 종료하고 10초 안에 회수되지 않으면 KILL 후 5초간 다시 기다린다. 정리 시간은 요청 timeout에 추가될 수 있다. 종료를 회수하지 못한 경우와 장치 완료 불명 상태도 오류 증거에 남긴다. 이 timeout은 생성·컴파일 전체의 제한 시간이 아니며, 프로세스 종료만으로 NPU가 정상 복구됐다고 판정하지 않는다. 장치 예약은 fxbX 런타임 정책을 따르고 scheduler가 넘긴 lease FD는 검증한 뒤 child에 명시적으로 전달한다. 실행 전 다른 작업의 NPU 사용 여부를 확인하며 진행 중인 다른 서비스를 자동 중지하지 않는다.

## 전달물과 후속 사용

- `model.fxb`: 모든 검사를 통과한 뒤 원자적으로 공개하며 기존 파일을 덮어쓰지 않는다.
- `model.fxb.verified/weights/`: 실행 계획에 실제 필요한 외부 가중치. CPU에 전체 사본을 만들지 않고 tensor별로 저장하며 공유 tensor도 이름별로 전달한다.
- `model.fxb.verified/result.json`: 생성/검증 단계, 허용 오차, FXB·가중치·입력/기준값·worker/spec의 SHA256 및 replay 결과.
- `model.fxb.verified/qualification.json`: 현재 소비자·자료 조합을 확인하는 버전 있는 receipt. 상세 범위는 아래를 따른다.
- `replay.json`, `qualification-trace.json`, `replay.log`, `replay-traceback.txt`: 새 프로세스 결과와 공식 trace/실패 증거. 예전 검증 자료의 `trace-*.json`은 당시 형식으로 보존한다.
- 실패 시 `candidate.fxb`는 조사용 후보이며 검증된 배포물로 사용하지 않는다. 다시 실행하려면 새 output 이름을 사용한다.

가중치를 포함한 증거 디렉터리는 private 권한으로 만든다. 사용자가 제공한 입력·기준 출력이 저장되므로 결과를 공유할 때 포함할 파일을 구분한다. FXB 자체에는 가중치를 넣지 않는다.

```python
from pathlib import Path
from fxbx import GraphFXB, SafeTensorWeights
output = Path('./model.fxb')
with GraphFXB(output, weights=SafeTensorWeights(str(output) + '.verified/weights'),
              qualification=str(output) + '.verified/qualification.json') as runtime:
    result = runtime.predict((x,))
```

기존 `export_model` / `export_program`은 연구·진단용 낮은 수준의 API이며 `built_not_runtime_validated` 의미를 유지한다. 기존 호출을 자동으로 NPU 검증으로 바꾸지 않는다. 새 단일 호출을 실행 검증된 산출물의 진입점으로 사용한다. 이 버전은 단일 forward와 선택적 functional state를 지원하며 named multi-entry program 및 공식 Furiosa-LLM 빌드의 qualification은 별도 범위다. 공식 LLM의 scheduler/KV paging을 이 API가 대신하지 않는다.

## 검증의 의미

`verified`는 기록된 가중치, 환경, 고정 shape 및 **제공된 입력 사례**에서의 검증이다. 모든 입력과 context, 정량화 변형 또는 다른 SDK에서의 수학적 동등성 증명은 아니다. 새 사례를 추가하면 같은 호출에서 검사 범위를 넓힐 수 있다. 파일/가중치/환경을 변경하면 기존 결과를 새 실행의 검증으로 승계하지 않는다. 실패 이슈와 연산 지원 범위는 별도로 유지한다.

## 실제 검증 기록

[소형 NPU 검증 결과](validation/verified-build-20261110.json): 5번 서버 SDK 2026.4.0에서 MLP와 functional-state 모델을 직접 API와 fxbX 위임 API로 각각 실행했다. 총 4회 독립 프로세스에서 20회 호출 모두 CPU 수치 비교/step NPU trace/CPU route 0을 통과했고 producer import 및 compile 호출은 없었다. 틀린 CPU 기준값을 넣은 별도 시험은 수치 비교에서 실패하며 최종 FXB를 생성하지 않았다. 이는 전체 JEV나 임의 모델 지원을 증명하지 않는다. 25번 NPU 서비스는 건드리지 않았다.

25번 서버의 Python 3.10 별도 설치 패키지에서도 단위 테스트 17개가 통과했고, [fxbX 위임 경로의 MLP/상태 모델](validation/verified-build-server25-20261110.json)이 2회 독립 프로세스·10회 호출에서 동일 검증을 통과했다. 기존 서비스를 중지하지 않았으며 비어 있는 NPU를 확인한 뒤 실행했다.
## 소비자가 검사하는 검증 receipt

성공한 생산자 검증은 `model.fxb.verified/qualification.json`을 발행하고,
반환 보고서의 `qualification`에 그 경로를 기록한다. 기존 FXB·가중치·fixture
SHA 및 독립 replay 자료를 재사용하며, fxbX가 모델 의미 검증을 다시 구현하지 않는다.

이 경로는 새 fxbX 소스의 `fxbex.qualification.qualification_bindings`,
`validate_qualification` 및 `fxbex.settings.inherited_lease_fd`와
`GraphFXB(..., qualification=...)` 지원에 의존한다. 버전 문자열이 같은
개발 checkout도 기능이 다를 수 있으므로 기존 PyPI `fxbx==0.8.3` 설치만으로
지원이 있다고 가정하지 않는다. 이 TCLMachine 변경과 맞는 fxbX 후보를 함께
설치하고 실제 import 경로를 확인한다. 구형 소비자에 새로운 옵션을 빼고
재시도하여 strict 확인이 이뤄진 것처럼 처리하지 않는다.

```python
from fxbx import GraphFXB, SafeTensorWeights

with GraphFXB(
    'model.fxb',
    weights=SafeTensorWeights('model.fxb.verified/weights'),
    qualification='model.fxb.verified/qualification.json',
) as runtime:
    outputs = runtime.predict((x,))
```

새 소비자는 적재 전에 FXB/계획, 가중치 shard/index와 이름 매핑, 실제 소비자
소스 fingerprint 및 SDK 버전의 일치를 확인한다. 같은 shape의 다른 값 가중치나
수정된 소비자·SDK에 과거 검증을 자동 승계하지 않는다. receipt 없는 raw 적재는
유지하되 `unqualified`이며, 기존 API 사용만으로 새 기능이 강제되지 않는다.

v1 receipt 범위는 제공한 고정 shape fixture와 단일 `forward`, CPU 출력이다.
공식 LLM·named multi-entry·다른 output device를 검증했다고 표시하지 않는다.
qualified 세션은 범위 밖 entry나 NPU 출력 요청을 적재/실행 계약에 따라 거부한다.
가중치가 없는 모델은 불필요한 checkpoint 파일을 요구하지 않으며,
외부 가중치가 있는 strict 경로는 기록된 `SafeTensorWeights` 자료를 사용한다.
임의 dict tensor는 같은 shape라도 그 파일 identity를 입증할 수 없어 기존
qualification을 승계하지 않는다.
검증 worker는 실제 업로드 input, weight, 이전 state의 값을 tensor별 bitwise
fingerprint로 비교한다. 이는 해당 fixture의 입력 불변 확인이며 모든 입력에
대한 mutation/alias 부재의 형식적 증명이 아니다. CPU/NPU 전체 checkpoint를
추가로 복제해 보관하지 않는다.

검증은 하나의 공식 Profiler 안에 고유 call span을 두어 각 호출 시간 범위의
step span과 NPU Task를 대조한다. Task 면제는 명시적인 zero-input
`static_value_preparation`만 허용한다. zero-input compute에는 Task가 필요하다.
증거 누락은 수치 성공과 분리해 실패로 기록하며, 상태가 바뀐 호출을 재시도하지 않는다.
SDK collector는 worker의 SDK import 전 `FURIOSA_TORCH_PROFILE=info`로 선택한다.
이 검증 작업은 256 calls, trace 256 MiB를 상한으로 사용한다.

## 이번 수정의 확인 상태

위의 실제 검증 기록은 이번 receipt/trace 수명 변경 이전의 근거다. 그 기록을
새 source fingerprint에 대한 검증으로 승계하지 않는다. 25번 서버에서 이번
후보의 `test_verified_build.py` 회귀 검사 11개가 통과했으며, 여기에는 fake
replay를 사용한 receipt 발급·누락 증거 거부·CPU 입력 변경 거부와 trace parser
검사가 포함된다. 이 단위 검사 통과는 실제 NPU 통과를 뜻하지 않는다.

새 후보의 dense/state/prepared-value NPU 수용 검사는 별도의 결과 자료로
기록해야 한다. 아직 결과가 없는 범위를 여기서 성공으로 표시하지 않는다.

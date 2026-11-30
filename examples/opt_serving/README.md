# FuryNo5와 fxbX로 Furiosa 공식 vLLM을 사용하는 예제

예제 모델은 BF16 Qwen3-1.7B다. FuryNo5로 만든 `qwen3-1.7b-opt.fxbx`에는 모델 ID, 모델·토크나이저 리비전, 실행 조건, 채팅 어댑터가 들어 있다. 첫 기동 때 Hugging Face에서 실제 가중치를 받는다. 토큰을 계산하는 구현은 `furiosa-opt-models`에 등록된 공식 Rust 모델이다. 이 패키지에 Qwen 가중치나 FuryNo5가 컴파일한 Qwen EDF는 들어 있지 않다.

| 사용 목적 | 명령 | 실행을 담당하는 구성요소 |
|---|---|---|
| 공식 구현 그대로 대조군 실행 | `bash serve_opt.sh` | vLLM HTTP → 공식 스케줄러·Furiosa worker → RNGD |
| 같은 공식 서버를 FuryNo5 패키지로 설정 | `python serve_recipe.py qwen3-1.7b-opt.fxbx` | fxbX가 무결성 확인 → 로컬 실행기가 모델·리비전 전달 → 공식 vLLM HTTP |
| 기존 fxbX 사용법으로 채팅 | `fxbx serve ./qwen3-1.7b-opt.fxbx --port 8001` | fxbX HTTP → 번들 채팅 어댑터 → vLLM Python API → Furiosa worker |
| FuryNo5가 만든 자체 토큰 생성 계획 실험 | `python fxbx_decode.py …` | fxbX가 이름 붙은 prefill/decode를 단계별로 호출. 이 경로는 공식 vLLM 스케줄러와 독립적 |
| SDK에 등록된 모델로 공식 native FXB 서빙 | 예: `furiosa-llm serve Qwen/Qwen3-8B-FP8 --fxb ./model.fxb` | 해당 모델·SDK용 공식 FXB를 별도 Furiosa-LLM 런타임에서 로드 |

공식 Opt 플러그인은 HF 체크포인트 설정과 가중치 이름으로 컴파일된 구현을 고른다. 공식 native FXB, FuryNo5 자체 실행계획, 이 예제의 서빙 설정은 각각 로더가 다르다. [.fxb를 지정하는 Furiosa-LLM 공식 문서](https://developer.furiosa.ai/v2026.4.0/en/furiosa_llm/fxb.html) · [Opt 엔진 선택 코드](https://github.com/furiosa-ai/furiosa-opt-models/blob/c982976100d18d7a9641d5a8c22b89cec4544049/crates/furiosa-opt-engine/src/load.rs) · [FuryNo5 빌드 분기](https://github.com/smallstep-zzz/FuryNo5/blob/d7d43e5/tplmachine/fxb_export/model_export.py)

## 패키지로 공식 서버 시작하기

명령은 이 README가 있는 디렉터리 기준이다. RNGD 호스트는 [INSTALL.md](INSTALL.md)의 고정 버전 설치 절차를 먼저 따른다. 그 가상환경에 fxbX를 설치한다. 아래 예제 패키지는 이미 만들어져 있으므로 서빙만 할 때는 비공개 FuryNo5 소스가 필요 없다.

```bash
python -m pip install fxbx==0.9.4
fxbx validate ./qwen3-1.7b-opt.fxbx --integrity-only
python serve_recipe.py ./qwen3-1.7b-opt.fxbx --print-command
python serve_recipe.py ./qwen3-1.7b-opt.fxbx --port 8000
```

`--print-command`는 SDK·NPU 없이 실행할 수 있다. 실제 실행은 지정 버전과 Furiosa 플랫폼 선택을 검사한 뒤 fxbX 잠금을 잡고 동일 프로세스에서 vLLM CLI에 제어를 넘긴다. 잠금은 같은 규약에 참여하는 프로그램끼리 적용된다. 런처는 이 예제의 서빙 설정만 읽고 패키지에 담긴 Python을 import하지 않는다. 체크섬은 파일 손상을 검출하며 게시자 인증은 별도다.

다른 터미널에서 Python 표준 라이브러리로 요청할 수 있다.

```python
import json
from urllib.request import Request, urlopen

data = {
    "model": "Qwen/Qwen3-1.7B",
    "messages": [{"role": "user", "content": "7 더하기 5의 답만 쓰세요. /no_think"}],
    "temperature": 0, "max_tokens": 64, "stream": False,
}
req = Request("http://127.0.0.1:8000/v1/chat/completions",
              data=json.dumps(data).encode(), headers={"Content-Type": "application/json"})
with urlopen(req, timeout=180) as response:
    print(json.load(response)["choices"][0]["message"]["content"])
```

같은 모델을 fxbX 채팅 서버로 사용할 때는 위 서버를 종료해 장치를 반환한 뒤 다음 중 하나를 실행한다. 이때는 fxbX가 **패키지의 Python 코드를 실행**하므로 신뢰하는 패키지를 사용한다. SDK Python이 따로 설정되어 있다면 공식 플러그인을 설치한 현재 인터프리터를 지정한다.

```bash
export FXBEX_WORKER_PYTHON="$(command -v python)"
fxbx run ./qwen3-1.7b-opt.fxbx --sample
fxbx serve ./qwen3-1.7b-opt.fxbx --port 8001
```

이 경로는 공식 HTTP 서버를 뒤에서 하나 더 실행하지 않는다. 어댑터가 `vllm.LLM.chat()`를 호출하고 종료 시 엔진을 정리한다. fxbX 0.9.4 HTTP의 지원 범위는 단일 모델·직렬 요청·비스트리밍·greedy다. 전체 vLLM의 동시 배치, 스트리밍과 계측이 필요하면 `serve_recipe.py` 쪽을 쓴다. fxbX의 바깥 응답은 종료 사유를 `stop`으로 고정하므로 실제 길이 제한 도달 여부는 이 예제에서 `fxbex.finish_reason`을 본다. [fxbX HTTP 구현](https://github.com/smallstep-zzz/fxbX/blob/281f77c/fxbex/server.py)

## 새 패키지 만들기

빌드하는 환경에 fxbX 0.9.4와 FuryNo5 소스 리비전 `d7d43e58ea84587ebc16947c9628cb2109f0f2da`를 설치한다. 기존 예제와 다른 출력 파일을 쓴다. Linux 서빙 호스트와 다른 컴퓨터에서도 이 패키징 단계는 가능하다.

```bash
python -m pip install -e /path/to/FuryNo5
python build_recipe.py -o ./my-qwen-opt.fxbx
fxbx inspect ./my-qwen-opt.fxbx
```

`--model ORG/NAME --revision FULL_HF_GIT_SHA`로 다른 모델도 지정할 수 있다. 설정을 포장했다고 그 모델에 대한 RNGD 구현이 생기지는 않는다. 후보 모델은 먼저 [설치 문서의 LoadOptions.parse 예제](INSTALL.md)로 공식 레지스트리의 적합성을 확인한다. 실행 환경의 vLLM·플러그인 버전은 예제 코드에서 검사한다. 동일 버전으로 서로 다른 소스 빌드가 가능하므로 설치 시 사용한 Git 리비전도 기록한다.

## FuryNo5의 자체 EDF를 언어 모델 실행에 쓰는 방법

`build_tiny_decoder.py`는 고정 가중치와 작은 상태를 가진 교육용 모델이다. prefill과 decode는 같은 가중치를 참조하고 요청마다 별도 상태를 할당한다. 소비자는 두 진입점에 토큰과 절대 위치를 넘기고 마지막 위치의 logits에서 다음 토큰을 고른다. 아래 첫 명령은 CPU PyTorch로 실행된다. 마지막 두 명령에는 호환 FuryNo5 빌드 환경 및 RNGD가 필요하다.

```bash
python build_tiny_decoder.py --cpu-check
python build_tiny_decoder.py --out ./tiny-decoder
python fxbx_decode.py ./tiny-decoder/model.fxbx \
  --weights ./tiny-decoder/weights.safetensors --ids 2 --new 4
```

CPU 기준 토큰은 `[3, 4, 5, 6]`이다. 이 예제는 양산 LLM의 attention이나 페이지형 KV를 구현하지 않는다. 실제 모델에서는 tokenizer, 원본 가중치, 레이어별 K/V 축·dtype·위치 및 문맥 한도, 지원하는 입력 길이를 고정하고 원본의 logits와 대조해야 한다. 정해진 길이 밖의 prompt를 임의로 패딩하면 attention mask와 위치 계약이 달라지므로 예제는 거부한다.

**직접적인 vLLM worker 연동에 남은 일.** vLLM 스케줄러가 산출한 토큰 행, 요청 ID, 처리 위치, KV 블록 표를 FuryNo5가 선언한 입력과 연결해야 한다. 프리픽스 재사용, 인터리빙, 취소·선점·재개, 마지막 블록 반환, 예외 뒤 다른 요청의 상태 격리를 검증해야 한다. `new_state()`로 확보한 전용 상태는 이 단계의 비교 기준이다. 여러 요청이 공유할 수 있는 KV 페이지의 소유권을 대신 표현해 주지는 않는다. 이미 공식 모듈 조합으로 표현할 수 있는 새 모델은 Rust 조합·가중치 로더·registry를 확장하면 공식 worker와 캐시 처리를 그대로 사용할 수 있다. [공식 모델 추가 절차](https://developer.furiosa.ai/furiosa-opt-models/develop/add-model/) · [FuryNo5 상태 계약](https://github.com/smallstep-zzz/FuryNo5/blob/d7d43e5/docs/fxbx-producer/OFFICIAL_STATE_REUSE.md)

## 공식 포팅보다 나은 결과를 낼 조건과 비교 방법

Furiosa는 이미 기능·정확성·성능을 별도 평가하고, Opt 프로젝트에서 커널·모델·서빙 회귀를 측정한다. 고객의 요청마다 제공하는 범위와 기간은 공개 지원표로 확정할 수 없다. 우리가 차별화할 수 있는 부분은 **고객이 실제로 쓰는 조건에서 성과를 내고, 다음 요청에서 이전 포팅 비용을 줄이는 것**이다. [공식 모델별 검증 상태](https://developer.furiosa.ai/latest/en/furiosa_llm/supported_models.html) · [공식 벤치마크·독립 참조 출력](https://developer.furiosa.ai/furiosa-opt-models/develop/testing/)

| 비교할 가치가 있는 결과 | FuryNo5·FHA·fxbX에서 할 일 | 합격 여부를 판단하는 방법 |
|---|---|---|
| 새 체크포인트 제공까지 걸린 시간 | 먼저 공식 경로를 사전 판정한다. 검증된 구성이라면 즉시 패키징하고, 거부된 경우에만 실패한 연산·경계를 묶어 수정한다. | 동일 체크포인트 접수부터 독립 머신의 첫 정확한 결과까지 경과 시간, 엔지니어 작업 시간, NPU 시간, 다음 유사 요청에서 재사용한 수정 수 |
| 고객 요청에서의 성능 | 짧은 질의/긴 문서/동시 세션의 비중을 고정한다. 실제 병목인 구간에만 대체 packing·공유 입력·부분 융합을 적용한다. | 같은 체크포인트·dtype·칩 수·KV 예산·정확도에서 고객의 p95 제한을 만족하는 처리량. cold start, warm 지연, 메모리는 따로 기록 |
| 최적화 실패·업데이트 대응 | 기준 패키지, 후보, 입력 계약, 최적화에 사용한 SDK 및 출력 기준을 남긴다. 일부 구간 실패 시 기존 구현을 유지한다. | 두 번째 SDK·새 입력으로 재현율, 잘못 승격한 후보 수, 업데이트 후 복구 시간 |
| 폭넓은 모델 지원 | 텍스트 생성, 검출, 분할의 출력 계약을 각각 검증한다. 워커나 그래프 어댑터는 공통화한다. | 생성 logits·토큰, 검출 boxes/mAP, 분할 masks/IoU 등을 독립 참조와 비교. 추론 성공과 고객 최소 성능을 각각 판정 |

자체 실측 사례에서는 Qwen의 두 MLP 투영을 한 행렬곱으로 바꿨을 때 작은 시험은 빨라졌지만 전체 모델 출력이 허용오차를 넘었다. 두 행렬곱을 보존하고 입력 준비·호출만 공유한 방식은 이전 자체 기준보다 전체 요청 평균이 3.650→3.060초였고, 비교한 logits 벡터 27개는 비트 단위로 일치했다. 고정 입력 조건과 각 3회의 순차 비교 결과이므로 공식 vLLM과의 성능 비교에는 새 기준 측정이 필요하다. [기존 Qwen 실험](https://github.com/smallstep-zzz/FuryNo5/blob/d7d43e5/docs/validation/next-optimization-20261109/RESULTS.md)

`bench_chat.py`로 두 환경에서 같은 입력의 **비스트리밍** 응답을 재현할 수 있다. 같은 보드를 쓸 때는 서버 A를 종료한 후 B를 띄운다. 예제의 A와 B는 같은 공식 커널을 쓰므로, 이 비교는 배포 경로의 출력 차이나 HTTP 오버헤드를 찾는다. 자체 EDF의 우위를 평가하려면 같은 체크포인트를 실제로 실행하는 별도 후보를 넣어야 한다.

```bash
python bench_chat.py record --model Qwen/Qwen3-1.7B --label vllm-native \
  --comparison-id qwen17b-same-board-bf16 --endpoint http://127.0.0.1:8000/v1 --out a.json
# 첫 서버를 종료하고 같은 보드에서 두 번째 서버를 실행한 뒤
python bench_chat.py record --model Qwen/Qwen3-1.7B --label fxbx-opt \
  --comparison-id qwen17b-same-board-bf16 --endpoint http://127.0.0.1:8001/v1 --out b.json
python bench_chat.py compare a.json b.json
```

기본 3개 프롬프트를 각각 1회 워밍업하고 5회씩 반복한다. 지표는 종단 p50/p95, 초당 요청 수, 보고된 출력 토큰/초, 가시 응답 해시 일치 횟수다. 같은 워크로드와 동시성만 비교한다. `comparison-id`는 작업자가 실제 환경을 맞춘 뒤 붙이는 이름이다. 숫자 비교 전에 모델·토크나이저 SHA, 채팅 템플릿, reasoning 파서, context, prefix cache와 출력 토큰 수를 점검한다. 짧은 반복 예제는 캐시가 데워진 smoke test이며 고객 SLA 판정에는 고객을 대표하는 별도 입력과 충분한 표본이 필요하다. 첫 토큰 지연(TTFT)과 토큰 사이 지연은 스트리밍을 제공하는 공식 HTTP 경로의 `vllm bench serve`로 별도 측정한다. [공식 vLLM 측정 절차](https://developer.furiosa.ai/furiosa-opt-models/develop/testing/)

## 이번 예제에서 확인한 범위

검증 결과와 종료 재시험 기록은 [실측 보고서](../../docs/validation/opt-serving-20261120/REPORT.md)에 있다. 이 디렉터리의 Qwen 채팅 템플릿 설정은 해당 실행 예제에 적용한다.

3번 서버의 RNGD 한 장(`npu2`)에서 Qwen3-1.7B BF16을 구동했다. 공식 Opt 엔진 직접 호출과 공식 vLLM HTTP 서버 모두 산수·주문번호 추출에서 CPU PyTorch와 같은 토큰을 EOS까지 생성했다. HTTP 서버에서는 두 요청을 동시에 보내도 각각 같은 결과를 받았다. 예제의 fxbX 어댑터는 짧은 응답에 맞춰 채팅 템플릿의 `enable_thinking`을 끈다. `fxbx run --sample`은 32토큰 기본 한도에서 `2 + 2 = 4.`로 완료됐다. 공식 HTTP 런처도 같은 기본값을 쓰며, 요청별 `chat_template_kwargs`로 변경할 수 있다.

공식 엔진 직접 호출에서 로드는 5.85초, 두 번째 호출의 첫 토큰은 약 118ms, 이후 토큰의 중앙값은 36.6~37.0ms였다. 다른 CPU 컴파일이 진행되던 중 짧은 프롬프트 두 개로 측정했다. 초기 시험에서 발견한 워커 종료 예외와 닫힌 로그 스트림 오류의 수정 절차는 [INSTALL.md](INSTALL.md)에 있다. 3번의 검증용 환경에는 두 수정을 적용했다.

자체 EDF 경로는 소형 상태 디코더를 FuryNo5로 컴파일해 fxbX로 실행했다. 4개 EDF가 담긴 패키지에서 prefill 1회와 decode 3회 모두 logits와 다음 상태가 CPU와 비트 단위로 일치했다. 공식 SDK 추적에는 실행 단계 28개와 CPU 폴백 0건이 기록됐다. 이 경로에서 확인한 모델은 예제 디코더다.

```bash
# CPU PyTorch와 고정 FuryNo5·fxbX 소스가 설치된 환경
python -m unittest discover -v
```

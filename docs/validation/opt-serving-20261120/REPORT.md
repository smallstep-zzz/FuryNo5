# 3번 RNGD에서 Qwen3-1.7B 서빙 검증

2026-11-20에 3번 서버의 `npu2` 한 장(PE 0~7, 펌웨어 2026.4.0)을 사용했다. 모델은 Hugging Face의 `Qwen/Qwen3-1.7B` BF16, 리비전은 `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`다. FuryNo5 `d7d43e5`로 만든 Qwen 패키지에는 모델 ID, 리비전, 서빙 설정, fxbX 어댑터가 들어 있다. 가중치는 별도 HF 캐시에서 읽었고 Qwen의 실제 모델 계산은 공식 Opt 엔진이 수행했다. [체크포인트](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) · [공식 엔진과 플러그인 소스](https://github.com/furiosa-ai/furiosa-opt-models/tree/c982976100d18d7a9641d5a8c22b89cec4544049)

## 실제 출력

| 입력 | 입력 / 생성 토큰 | CPU BF16과 RNGD의 응답 | 공식 HTTP 순차 | 동시 제출 시 개별 지연 |
|---|---:|---|---:|---:|
| 7과 5의 합 | 27 / 14 | `The sum of 7 and 5 is 12.` | 0.958초 | 0.583초 |
| 배송 알림에서 주문번호 추출 | 31 / 9 | `Order number: F-028` | 0.436초 | 0.442초 |

직접 엔진에서 각 입력을 두 번 실행했다. 공식 HTTP 서버에는 순차로 한 번씩 보낸 뒤 두 입력을 동시에 제출했다. 두 경로 모두 입력 ID, 생성 ID 전체와 EOS가 CPU 기준과 일치했다. 추출 답변의 `Order number:` 접두사도 원본 모델이 낸 결과다. HTTP 요청은 최종 서빙 설정의 기본 채팅 템플릿과 greedy decoding을 사용했다. [CPU 기준](cpu-reference.json) · [엔진 기록](engine-results.json) · [공식 HTTP와 SMI 결과](http-results.json)

## 속도와 메모리

가중치는 시험 전에 다운로드했다. 공식 엔진에서 장치에 모델을 로드하고 동기화할 때까지 5.85초가 걸렸다. 장치 API가 반환한 가용 메모리는 로드 전후 약 3.21GiB 줄었다. 이 값은 모델 로드 시점의 차이이며 피크 메모리는 측정하지 않았다. `furiosa-smi ps`에서도 엔진 프로세스가 같은 NPU를 점유한 것을 확인했다. [장치 기록](engine-smi.txt)

두 번째 직접 실행에서 첫 토큰까지 118.0ms와 118.9ms, 이후 토큰 간격의 중앙값은 각각 37.0ms와 36.6ms였다. 단일 요청의 후속 생성 속도로 환산하면 약 27토큰/초다. 입력은 미리 토큰화했다. 공식 HTTP 서버를 새로 시작해 모델 목록 조회에 성공하기까지는 36.0초였다. 격리된 사용자 공간, 제한한 CPU 코어, 별도 컴파일이 함께 동작한 조건이다. 고객 처리량, 최대 문맥 길이, 장시간 안정성, 자체 Qwen 커널의 성능 우위는 이 시험 범위 밖이다.

## fxbX 샘플과 자체 EDF

fxbX `281f77c`(0.9.4)의 기본 샘플은 원래 Qwen이 사고 과정을 생성하다 32토큰에 도달했다. 예제에 짧은 답변용 채팅 템플릿 기본값을 적용하고 다시 패키징했다. 기본 명령으로 `What is 2+2?`에 `2 + 2 = 4.`라고 답하고 9토큰에서 `stop`으로 끝났다. 최종 패키지 SHA-256은 `a5b82f52e93f9718cb0be60b033125a97a14a652c6dba87c8ce29f95007ae6fe`이다. fxbX 어댑터에서 얻은 메모리 값은 미측정이다. [샘플 결과](cli-result.json)

`fxbx serve`로 같은 패키지를 열고 fxbX 자체 HTTP 서버에도 위 두 질문을 보냈다. 준비에 36.06초가 걸렸고 순차 요청은 1.403초, 0.453초에 끝났다. 두 응답의 본문, 입력·출력 토큰 수, 실제 엔진 종료 사유(`fxbex.finish_reason=stop`)를 확인했다. 이 API는 개별 토큰 ID를 노출하지 않는다. [fxbX HTTP와 장치 반환 기록](fxbx-http.json)

자체 컴파일 경로는 작은 상태 디코더로 별도 시험했다. FuryNo5가 4개 EDF를 담은 패키지를 만들고 fxbX가 prefill 1회와 decode 3회를 실행했다. 토큰은 `[3, 4, 5, 6]`이었다. 각 위치에서 logits와 장치에 보관한 상태 모두 BF16 CPU 출력과 비트 단위로 일치했다. SDK 공식 추적에는 계산 단계 28개, Task 이벤트 56개가 기록됐고 CPU 폴백은 0건이었다. [단계별 수치·트레이스 집계](tiny-result.json)

## 11월 20일에 재현한 종료 문제

단발 CLI는 결과 파일을 쓰고 코드 0으로 종료했다. 워커 정리 단계에서 vLLM 0.31.0이 CPU 전용 PyTorch에 가속기 캐시 해제를 요청하면서 `RuntimeError: Cannot access accelerator device when none is available`를 기록했다. 추론은 이미 끝났고 장치는 반환됐다. 공식 HTTP 시험에서는 API 종료 시 기본 abort 정책이 자체 워커를 종료했다. 11월 21일에는 vLLM의 캐시 해제 조건과 fxbX 진단 로그의 수명을 수정했다. 후속 시험에서 CLI 샘플 1건, 공식 HTTP 4건, fxbX HTTP 2건의 응답과 워커 종료를 확인했다. 세 경로 모두 오류 기록 0건, 워커 관리자 종료 완료, NPU 반환을 통과했다. [종료 재검증 결과](shutdown-results.json)

## 3번에서 재실행

호스트의 glibc 2.35에서는 공식 vLLM 휠을 바로 사용할 수 없어, 캐시 아래에 격리한 Ubuntu 24.04 사용자 공간에서 `vllm 0.31.0+cpu`와 `furiosa-opt-vllm 0.1.0`을 실행했다. 두 런처는 실제 장치 번호 `FURIOSA_VISIBLE_CHIPS=2` 및 호스트와 공유하는 NPU 잠금을 사용한다. 시험 경로는 `/root/fury/opt-serving/validation.C2kunh`, 모델·사용자 공간 캐시는 `/root/.cache/fury-opt-serving/`이다.

```bash
ssh furiosa-npu3
cd /root/fury/opt-serving/validation.C2kunh
bash run-sample.sh
```

같은 디렉터리에서 `bash serve-http.sh 8000`으로 공식 서버를 띄우고, 같은 호스트의 다른 터미널에서 요청할 수 있다.

```bash
curl --fail-with-body -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-1.7B","messages":[{"role":"user","content":"What is 2+2?"}],"temperature":0,"max_tokens":32}'
```

PR 준비 단계에서는 최신 FuryNo5 기준 브랜치에서 예제 테스트 10개가 3번 CPU 환경으로 통과했다. fxbX의 CLI와 로그 수명 회귀 테스트 15개는 로컬에서 통과했다. NPU 결과는 위에 명시한 고정 소스 리비전과 설치 환경의 기록이다.

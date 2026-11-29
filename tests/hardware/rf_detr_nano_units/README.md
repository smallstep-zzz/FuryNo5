# RF-DETR-Nano BF16을 SDK 컴파일 단위 3개로 (RNGD 서버 1, SDK 2026.4.0, 2026-11-29)

`stages.py`가 모델을 A(백본)·B(제안+top-k)·D(디코더)·E/F(헤드)로 나누고, `compile_stage.py GROUP`이 묶음을
SDK 컴파일 한 번으로 넘긴다. `pipeline.py`는 [AB] → [층 0] → [층 1+LN+헤드] 3개 단위로 측정한다.
경로(`/root/dongjin/rfbuild`)는 서버 기준이다. 결과와 막힌 지점은 docs/SEMANTIC_PATTERNS.md가 아니라 이 폴더의 설명과
세션 보고를 따른다.

- 단일 단위 실패 원인: SDK 전역 컴파일러의 `there is no axis inside the row to pad`(좁은 행)와 `memory explosion`.
- 막힌 곳 두 가지를 모델 쪽에서 바꿨다: (1) `grid_sample` → hat 가중치 행렬곱(`FastMSDA`), (2) 그래프 입출력 행을 32열로
  패딩(`ref32`). 디코더 전체(층 2개)는 `memory explosion`이라 층 단위로 나눈다.
- 측정: 공개 패키지 18.95~18.99ms(52.6 FPS) vs 3단위 5.74~5.90ms(169~174 FPS), 같은 서버 번갈아 측정.

## COCO val2017 5000장 (같은 서버, 고정 processor, top300·점수 임계값 없음, maxDets 100)

| 모델 | AP | AP50 | AP75 |
| --- | ---: | ---: | ---: |
| 원본 FP32 CPU | 48.0233 | 67.1124 | 51.0005 |
| 3단위 BF16 NPU | 47.5235 | 67.0103 | 50.4144 |
| 차이 | −0.4998 | −0.1021 | −0.5861 |

게시된 BF16(86그룹)의 차이는 −0.0429였다(`docs/validation/rf-detr-nano-dual-20261127.json`). 이 구성은 변형 어텐션의
샘플링을 BF16 hat 행렬곱으로 바꿔 약 12배 더 벗어난다. 엄격한 "AP 하락 없음" 기준은 통과하지 못한다.

## 백본(A)에 FuryCharm 후보 적용 (순차, `fury run -x`, 2026-11-29)

| 후보 | 교체 수 | 백본 지연 | CPU 대비 최대 오차 |
| --- | ---: | ---: | ---: |
| 기준(분해 그대로) | — | 2.873ms | 0.060 |
| 재작성 `qkv_fusion` | 12 | 2.894ms | 0.078 |
| 공식 `layer_norm` | 28 | 4.072ms | 0.125 |
| 공식 `sdpa` | 12 | 5.000ms | 0.097 |
| 공식 `layer_norm`+`sdpa` | 40 | 4.118ms | 0.114 |

네 후보 모두 빨라지지 않았다. 이 백본(384폭, 창 145토큰)에서는 SDK가 분해된 그래프를 통째로 최적화한 기준이 가장 빠르다.
동시에 4개를 컴파일하면 컨테이너(memory.max 200GiB)가 재시작되어 순차 실행과 `memguard.sh`(memory.max−5GiB에서 컴파일 중단)를 쓴다.

## 정확도 개선: 좌표 계산만 FP32로 (2026-11-29)

−0.50 AP의 원인은 BF16으로 계산되던 좌표 관련 부분이었다. `Stages(fp32=...)`로 네 부분만 FP32로 계산한다
(파라미터는 BF16 그대로 두고 계산할 때만 올린다. FP32 파라미터가 생기면 `prepare_model`이 SDK의 자동 형변환을 끄고,
그러면 BF16·FP32 혼합 Add가 거부된다).

| 부분 | 내용 |
| --- | --- |
| `pos` | 디코더 기준점의 사인 위치 임베딩 |
| `loc` | 변형 어텐션 샘플링 오프셋 Linear |
| `prop` | 2단계 제안 좌표(inverse-sigmoid 공간) |
| `box` | 마지막 박스 층과 박스 보정 |

CPU 500장(`acc_cpu.py`, FP32 51.13): 기준 −0.69, `pos` −0.63, `loc` −0.65, `prop` −0.62, `box` −0.32, 넷 다 −0.15.
박스 MLP 전체 FP32는 더 나아지지 않았다.

NPU COCO val2017 5000장(같은 서버, 고정 processor, top300, maxDets 100):

| 모델 | AP | AP50 | AP75 | 지연 |
| --- | ---: | ---: | ---: | ---: |
| 원본 FP32 CPU | 48.0233 | 67.1124 | 51.0005 | — |
| 3단위 BF16 NPU, 좌표 FP32 | **48.0377** | 67.1306 | 51.1077 | 5.835ms (171 FPS) |
| 3단위 BF16 NPU, 이전 | 47.5235 | 67.0103 | 50.4144 | 5.7~5.9ms |
| 게시된 BF16(86그룹) | 47.9804 | 67.0972 | — | 18.8~19.0ms |

AP 차이 +0.014로 원본과 같은 수준이고, 게시본보다 정확하며 약 3.3배 빠르다.

## 배포용 패키지: runnable-dag-v1 (2026-11-29)

세 SDK Runnable을 fxbX의 `RunnableDAG`로 장치 위에서 이어 붙인 `.fxbx` 하나로 묶었다
(`build_dag_package.py`, 어댑터 `adapter.py`, `DirectModel.export_parts()`). 단위 사이 텐서가 호스트를 거치지 않는다.

| 항목 | 값 |
| --- | --- |
| 패키지 | 76.02MB, sha256 `e265ea22…09f5`, standalone (Runnable 7.6MB + BF16 가중치 67.5MB) |
| 새 프로세스 소비자 검증 | `forge_fxbex.runtime_checks` 통과, 컴파일 호출 0, 의존성 일치 |
| 신경망 지연 (번갈아 측정 2회) | 3.947 / 4.082ms (약 250 FPS) — 공개 BF16 패키지 18.976 / 18.996ms (52.7 FPS), 약 4.7배 |
| 호스트를 거치는 이전 구성 | 5.8ms (171 FPS) |
| COCO val2017 5000장 AP | 48.0377 (원본 FP32 48.0233) |

측정 범위는 기존과 같다: CPU 픽셀 텐서 → 완료된 CPU logits/boxes, 이미지 전처리·후처리 제외, 첫 호출과 워밍업 3회 제외.
이전 패키지와 달리 변환한 가중치를 패키지에 담는다(Apache-2.0, `licenses/NOTICE.txt`에 명시). 게시에는 이 정확한 해시에 대한
사람의 재배포 승인이 필요하다.

`jobrun.py`는 무거운 작업을 `/root/.cache/<사용자>/<날짜_작업요약>/`에 기록하며 실행한다(`job.json`, `resume.sh`, `criu/`).
CRIU 일시정지(`--pause`)는 이 컨테이너에 criu와 권한이 없어 동작하지 않고(실행 시 사유를 알리고 아무것도 멈추지 않는다),
재개(`--resume`)는 SDK 컴파일 캐시 덕분에 컴파일 단위에서 이어진다. `peak_memory_bytes`는 작업별이 아니라 컨테이너 전체 최대치다.

### 게시 (2026-11-29)

HF `softandsweet/roboflow-rf-detr-nano-bf16-rngd-fxbx`에 릴리스 `2026.4.0-bf16-384-dag3-fxbx1` 추가(커밋 `9a334701`),
FuryAwesome 카탈로그 갱신(커밋 `88f9c33d`). 공개 URL에서 받은 파일의 sha256이 일치하고 `fxbx run --sample`이 두 번 같은 결과를 냈다.
기존 릴리스(`merged86`)는 그대로 남아 있다.

웹 사용 예제: FuryAwesome 커밋 `fc86138`(`web-usage.json`, 소개 문구, 정적 사본). `fxbx serve` HTTP 검증은 통과
(준비 4.0초, 정상 응답, 잘못된 threshold는 400 거부 후 같은 작업자에서 정상 요청 성공, 25회 중 앞 3회 제외 중앙값 13.03ms).
HF 모델 카드는 두 릴리스를 설명하도록 갱신했고(HF 커밋 `3ffb54a0`) 검증 기록 두 개를 릴리스 폴더에 추가했다. 공개 사이트에서 새 릴리스의
소개·실행 명령·성능 문구가 표시되는 것을 확인했다.

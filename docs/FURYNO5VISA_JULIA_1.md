# Julia-1의 FuryNo5vISA 이식

SupersonicLabs/Julia-1 revision
`9c4e0c5870f7841fb74a23033eab723b3fea7bd7`의 실제 자료를 사용했다.
9번에서 기존 68구간 TCL 패키지의 공개 요청과 고정 입력 추론을 다시 실행했다.
19번에서 원본 체크포인트와 공개 choice40 패키지의 정확한 해시 및 구조를 확인했다.
배포된 choice40 요청 계약은 한 문항, 선택지 세 개, 최대 40토큰이다.
원본 모델과 고정 캡처의 8,192토큰 범위는 별도 계약이다.

## 기존 TCL 기준

| 9번 기존 68구간 TCL | 첫 호출 | 이후 p50 | 이후 p95 |
| --- | ---: | ---: | ---: |
| 공개 요청 | 9.014ms | 4.770ms | 5.388ms |
| CPU 입력 텐서 → CPU logits | 6.491ms | 4.328ms | 5.122ms |

2 CPU 스레드, 첫 호출과 워밍업 8회를 제외한 경로별 101회 측정이다.
고정 입력 두 개의 결정이 FP32 기준과 일치했고, 상대 L2는 0.00745 및
0.00440이었다. 별도 공식 추적에서 전체 68구간에 걸쳐 136개의 Task,
CPU 폴백 0건, 런타임 재컴파일 0건을 확인했다.

REA 4.0.1로 확인한 별도 공개 패키지는 1,960개 논리 단계, 88개 EDF,
144개 병합 파일을 보존했다. 이 수는 위 68구간 후보의 NPU Task 수와
측정 단위가 다르다. 공개 패키지의 첫 EDF에 연결된 연산은 토큰 임베딩이다.
이어 임베딩 LayerNorm과 두 종류의 어텐션이 나온다. 8,192토큰 기존 TCL
46구간 실험은 세 구간만 컴파일한 뒤 네 번째 Q/K RoPE 구간에서 내부
`Concrete(1)` / `Concrete(2)` 라벨 충돌로 중단됐다. CPU 일치와
컴파일러 실패를 보존했으며 그 8,192토큰 전체 NPU 성능 수치는 없다.

## FuryNo5vISA에서 확인한 경계

초기 실험에서는 40·8,192토큰 원본 `.pt2` 모두 `[256000,384]` 토큰
임베딩 가중치에서 거부됐다. 이 포트는 토큰 ID·어텐션 마스크·
선택지 위치·유효 선택지 마스크·질문 유형의 INT32 입력 다섯 개를 받아,
마지막에 FP32 `[1,3]` 점수를 반환한다. 각 캡처의 실제 연산은 1,345개,
보고된 연산 종류는 38개였다.

토큰 임베딩을 별도로 생성할 수 있도록 공통 타입 지정 DMA 행 조회를 추가했다.
토큰 ID를 검사한 뒤 손실 없이 i32 바이트 오프셋으로 바꾸고, 행 선택과
결과 이동을 RNGD에서 실행한다. 9번의 실제 BF16 `[256000,384]` 가중치와
40토큰 고정 입력 두 개에서 출력 30,720개를 CPU 기준과 비트 단위로 비교했다.
8,192토큰 캡처에서도 BF16 가중치와 두 고정 입력을 사용해 출력
6,291,456개가 CPU 기준과 비트 단위로 일치했다. 두 입력 크기 모두 원본
토큰 배열 길이를 유지했고, 네 요청에 대해 공식 Opt 프로파일과 두 클러스터
완료를 확보했다. 원본 체크포인트 파일의 FP32와 두 캡처의 BF16 임베딩
저장 dtype은 별도 기록이다.
상한을 넘는 토큰 ID는 실행 전 오류로 반환한다.

토큰 임베딩을 혼합 dtype 그래프의 정식 단계로 연결했다. 9번에서 원본
choice40 임베딩을 네이티브 fxbX로 다시 생성했다. 공개 `Session.predict`의
고정 입력 두 건 모두 CPU 기준과 비트 단위로 일치했고, 같은 세션에서
범위를 벗어난 ID 한 건을 거부한 뒤 정상 요청을 처리했다.

40토큰 전체 원본 그래프는 정적 dtype·레이아웃 검사를 통과하고 첫
마스크 변환 `aten.to.dtype`에서 멈춘다. 임베딩의 ABI와 DMA 조회를
해결한 이후에도 다음 연산들의 네이티브 lowering이 필요하다.

### 전체 fxbX에 필요한 후속 계약

| 실제 경계 | 필요한 vISA 기능 |
| --- | --- |
| 정수 입력 다섯 개와 BF16·FP32 중간값 | 정수 인덱스와 임베딩 ABI 지원. 마스크용 dtype 변환 및 후속 연산 추가 필요 |
| 임베딩 뒤 rank-three LayerNorm 및 잔차 | FP32 평균·분산·축 브로드캐스트의 수치 계약, BF16 승격·반올림 경계 |
| QKV 1,152 및 GEGLU 2,304 채널 투영 | 큰 축의 타일·정확 누산, 편향과 게이트 활성화를 포함한 별도 경계 |
| 전역·슬라이딩 Attention, Q/K RoPE | head 배치 변환, 비인과 마스크, softmax/누산 및 Time/DM 수명 관리 |
| 토큰·선택지 인덱싱과 판정 헤드 | 인덱싱·mask semantics, bias, FP32 logits, 실제 결정 비교 |

가중치 해시, 정적 그래프, 수치 판정, NPU trace 및 성능 범위를 따로 보존한다.
임베딩 경로의 검증 결과는 해당 구간에 적용된다.

    FuryNo5vISA graph audit --exported capture.pt2 --output audit.json
    python tests/hardware/visa_embedding_probe.py prepare capture.pt2 samples.safetensors probe
    python tests/hardware/visa_embedding_probe.py compile probe
    python tests/hardware/visa_embedding_probe.py run probe

8,192토큰 고정 자료의 이름으로 선택하려면 `prepare`에
`--cases billing long_head`를 전달한다.

## 실험용 전체 choice40 fxbX

정확한 기존 공개 fxbX의 임베딩 한 단계만 vISA로 바꾼다. 같은 칩을 두
런타임이 동시에 예약할 수 없어, 요청마다 Opt가 임베딩을 완료하고 장치를
반납한 뒤 기존 TCL 본체가 예약한다. 두 런타임 사이에 BF16 임베딩이
호스트를 한 번 거친다. 전체 경로에서 모델 연산 CPU 폴백은 비활성화한다.
TCL 본체의 논리 단계 1,959개와 나머지 병합 그룹 143개를 보존한다.
이 경로는 공개 choice40과 같은 요청 경계를 검증하기 위한 실험이다.

    FuryNo5vISA julia-bridge published-julia.fxbx fury-visa-gather julia-visa-handoff.fxbx \
      --runner-sha256 <verified-runner-sha256>

19번에서 두 고정 질의의 공개 답변과 FP32 logits가 기존 공개 fxbX와 정확히
일치했다. 장치 전환이 있는 실제 요청과 기존 TCL 요청은 같은 서버에서
`Session.predict` 전체 시간을 재며 첫 호출 및 추가 워밍업 8회를 제외한다.
프로파일은 지연 시간 집계와 분리해 한 요청에서 수집한다.

| 19번 choice40 공개 fxbX | 표본 | p50 | p95 |
| --- | ---: | ---: | ---: |
| 기존 TCL, 실험 후보 전후 표본 합산 | 42 | 9.98ms | 10.28ms |
| vISA 임베딩 → TCL 본체, 요청마다 NPU 인계 | 21 | 4,354.70ms | 4,453.62ms |

별도로 추적한 한 요청에서 vISA 작업자의 시작·가중치 전송·실행·종료는
316.57ms, TCL 작업자의 시작·로딩·실행·종료는 3,920.14ms였다.
공식 프로파일에서 vISA의 두 클러스터 작업과 TCL 344개 작업을 확인했다.
기존 TCL의 공식 프로파일에는 324개 작업이 있었으며 두 경로의 CPU 모델
폴백은 0건이었다. 실험 경로를 속도 개선안으로 채택하지 않았다.

- [고정 Julia-1 원본](https://huggingface.co/SupersonicLabs/Julia-1/tree/9c4e0c5870f7841fb74a23033eab723b3fea7bd7)
- [Furiosa Opt DMA gather](https://developer.furiosa.ai/furiosa-opt/book/moving-tensors/dma-engine.html)

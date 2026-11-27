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

40·8,192토큰 원본 `.pt2` 모두에서 전체 그래프 플래너의 첫 거부는
`[256000,384]` 토큰 임베딩 가중치였다. 기존 플래너는 rank-two 고정 BF16
행렬과 각 축 16–1,024 조건을 사용했다. 이 포트는 토큰 ID·어텐션 마스크·
선택지 위치·유효 선택지 마스크·질문 유형의 INT32 입력 다섯 개를 받아,
마지막에 FP32 `[1,3]` 점수를 반환한다. 각 캡처의 실제 연산은 1,345개,
보고된 연산 종류는 38개였다. 40토큰의 전체 빌드 명령은 생성 전 거부됐다.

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

### 전체 fxbX에 필요한 후속 계약

| 실제 경계 | 필요한 vISA 기능 |
| --- | --- |
| 정수 입력 다섯 개와 BF16·FP32 중간값 | 정수 인덱스 및 상태 Tensor를 포함한 그래프 ABI, 임베딩 lowering 연결 |
| 임베딩 뒤 rank-three LayerNorm 및 잔차 | FP32 평균·분산·축 브로드캐스트의 수치 계약, BF16 승격·반올림 경계 |
| QKV 1,152 및 GEGLU 2,304 채널 투영 | 큰 축의 타일·정확 누산, 편향과 게이트 활성화를 포함한 별도 경계 |
| 전역·슬라이딩 Attention, Q/K RoPE | head 배치 변환, 비인과 마스크, softmax/누산 및 Time/DM 수명 관리 |
| 토큰·선택지 인덱싱과 판정 헤드 | 인덱싱·mask semantics, bias, FP32 logits, 실제 결정 비교 |

임베딩은 독립 진단 경로다. 대상 전체에 대한 vISA fxbX와 matched
end-to-end p50/p95는 위 그래프 계약을 구현하고 독립 추론을 통과한 뒤에 생성한다.
가중치 해시, 정적 그래프, 수치 판정, NPU trace 및 성능 범위를 따로 보존한다.

    FuryNo5vISA graph audit --exported capture.pt2 --output audit.json
    python tests/hardware/visa_embedding_probe.py prepare capture.pt2 samples.safetensors probe
    python tests/hardware/visa_embedding_probe.py compile probe
    python tests/hardware/visa_embedding_probe.py run probe

8,192토큰 고정 자료의 이름으로 선택하려면 `prepare`에
`--cases billing long_head`를 전달한다.

- [고정 Julia-1 원본](https://huggingface.co/SupersonicLabs/Julia-1/tree/9c4e0c5870f7841fb74a23033eab723b3fea7bd7)
- [Furiosa Opt DMA gather](https://developer.furiosa.ai/furiosa-opt/book/moving-tensors/dma-engine.html)

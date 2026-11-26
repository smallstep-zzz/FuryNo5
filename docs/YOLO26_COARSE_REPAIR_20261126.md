# YOLO26 후속 수정 상태 — 2026-11-26

> 아래는 최초 수정 시점의 기록입니다. 이후 패딩·연결 차단점 해소와 실제 NPU
> 검증 결과는 [후속 결과](YOLO26_COARSE_FOLLOWUP_20261126.md)를 보세요.
> 초기의 stem 컴파일 실패는 후속 수정에서 해결됐습니다. 전체 모델은 아직 미검증입니다.

중단 이유는 지원 불가능 판정이 아니라 이전 보고서·병합 뒤 후속 구현을 이어가지
않은 작업 진행의 문제였습니다. 이번에는 9번·19번만 사용해 실제 수정을 시도했습니다.
3번 서버는 접속하거나 사용하지 않았습니다. 기준 main은 `537a243`입니다.

## 확인한 진전

첫 FP32 Conv 전체를 기존 `tcl_conv2d`의 패킹·벡터 수축 규칙으로 생성해
**TCL 하나, 외부 Runnable 호출 하나**로 컴파일·NPU 검증했습니다.
작은 EDF들을 실행하는 경로가 아닙니다.

- 실제 입력 `[1,3,640,640]`, 가중치 `[16,3,3,3]`, stride 2·padding 1.
- 실제 컴파일 3.782929초. 같은 실제 이미지 및 좌우 반전 입력을 사용했습니다.
- 최대 절대오차 `1.7166138e-5`, `1.9073486e-5`.
- 고정 허용오차 `atol=1e-4`, `rtol=1e-4`. FP32 유지, 암묵적 형변환 비활성.
- 공식 추적: 예상 호출 1 / 관찰 호출 1, 내부 NPU Task 2개,
  unknown graph 0개, CPU 폴백 0건.
- 감시된 peak cgroup 메모리 68,375,019,520 bytes.

이 결과는 첫 Conv의 정확성 검증입니다. 전체 YOLO26의 FPS, 성능 개선 또는
40 FPS 게시 기준 통과를 의미하지 않습니다. 새로운 YOLO26 모델을 게시하지 않았습니다.

`build_conv2d(..., dtype='float32', coarse=True)`는 전체 공간 축을 가진 TCL을
만듭니다. 기존 기본 경로의 작은 타일 정책은 유지했습니다. 명시적 coarse 경로는
batch 1·일반 FP32 Conv와 512 MiB의 보수적인 논리 작업량 추정 한도를 적용합니다.
이 추정은 물리 HBM 측정값이 아닙니다. 별도로 실행 감시가 cgroup 72 GB에서
작업을 중단하며, 사용자 지정 75 GB 한도보다 낮게 잡았습니다.

## 아직 실패하는 연결

| 시도 | 실제 결과 |
|---|---|
| 원래 slice·matmul 패킹, 첫 Conv 하나 | 51.24초 후 `Inconsistent tensor group offsets for T1097 and T1035` |
| 축별 index_select 패킹 | `from_table_lookup expects a 1D table` |
| 1차원 테이블 패킹 | `there is no axis inside the row to pad` |
| 공개 TCL 패킹·수축, 첫 Conv 하나 | 위 NPU 검증 통과 |
| 두 공간 Conv의 TCL + native 1×1 Conv를 하나의 SDK 그래프에 연결 | 21.82초 후 offset `T509 / T751` |
| Conv 3개·Sigmoid 3개·Mul 3개를 **TCL 하나**로 합성 | 22.10초 후 offset `T391 / T757` |
| 같은 TCL + 공식 reshape/concat 경계 보존 옵션 | 22.19초 후 같은 offset `T391 / T757` |

마지막 옵션은 `reshape_remover_ignores_slice_concat=False`입니다.
기본값은 `True`였지만 바꾸어도 이 재현 사례는 해결되지 않았습니다.
통합 가설 세 가지의 기록을 남겼으며 같은 설정을 반복하지 않습니다.

`coarse_convolution.emit_conv_chain`은 모델 이름에 의존하지 않고 연결된
Conv 및 정확한 `Sigmoid(x) → Mul(x, sigmoid)` 구조를 처리하는 실험용 생성기입니다.
producer 출력의 축을 다음 consumer 입력에 재사용하고, Sigmoid 결과와 Mul 결과를
각각 FP32로 씁니다. 분기·중간 live-out·다른 연산이 있으면 거부합니다.
현재 실제 stem 연결이 컴파일되지 않으므로 기본 export/패키징에는 연결하지 않았습니다.

후기 tensor ID만으로 어느 원본 노드가 잘못됐다고 단정할 수는 없습니다.
다음 최소 구분은 **첫 Conv→활성화**, **두 번째 Conv 단독**,
**첫 활성화→두 번째 패치 패킹**입니다. 합성 가능한 소스와 실패 TCL을 보존했으므로
전체 모델의 가중치를 다시 살피지 않고 이 경계부터 재현할 수 있습니다.
수정한 소스가 없는 동일한 전체 모델 컴파일을 반복하지 않습니다.

## 순위 헤드의 별도 차단점

TopK 인덱스 remainder를 int64 quotient/residual과 제수 부호 보정으로 바꾼
실험은 CPU에서 원본과 정확히 일치했지만, SDK가 정수 나눗셈을 `floor`로 낮춘 뒤
primitive 검증에서 거부했습니다. 범위를 증명한 FP32 quotient 실험은 floor를
통과했으나 Cast primitive에서 막혔습니다. 또한 0 제수의 오류 의미를 그대로
보존해야 하므로 이 대안은 기본 소스에서 제거했습니다. 원본 실험 소스는 작업 폴더의
`reports/yolo26-coarse-20261126-failed-repairs.tgz`에 보존했습니다.

## 재현 자료

9번의 단일 Conv 성공:

```bash
SDK=/root/miniconda3/envs/furiosa02/bin/python
CASE=/root/.cache/fury-coarse-conv-repro-20261125
SRC=/root/.cache/fury-depthwise-outer-rows-20261125/coarse-repair-source
export PYTHONPATH="$SRC:/root/.cache/fury-dual-flux3-20261124/runtime-099"
RAYON_NUM_THREADS=16 OMP_NUM_THREADS=2 "$SDK" "$SRC/tests/hardware/repro_coarse_conv.py" \
  --fixture "$CASE/conv-fixture.safetensors" --contract "$CASE/result.json" \
  --coarse-tcl --output /root/.cache/new-coarse-conv-check
```

출력 디렉터리는 새 경로를 사용합니다. 운영 실행에는 기존 메모리 감시와 NPU lease를
유지해야 합니다. 테스트 스크립트 자체는 lease·폴백 금지·수치/공식 추적 게이트를 적용합니다.

원본 결과와 실패 TCL:

- 9번: `/root/.cache/fury-depthwise-outer-rows-20261125/coarse-conv-tcl-run3/`
- 19번: `/root/.cache/fury-effective-fusion-audit-20261125/coarse-stem-one-tcl-run3/`
- 로컬 복사: 작업 폴더 `reports/yolo26-coarse-repair-20261126/server9/`, `server19/`.

각 실행의 `result.json`, `traceback.log`, `chain.tcl`/`coarse.tcl`, 상위 감시 폴더의
`started.json`·`result.json`을 함께 봅니다. 모델 가중치는 이 보고서에 포함하지 않습니다.
단위 검사 성공과 실제 컴파일 실패는 서로 다른 결과로 기록했습니다.

최종 CPU 회귀 검사: 30개 통과·15 subtest 통과. 생성기 검사에서 처음에는
padding 연결을 reshape로 기대한 테스트 1개가 실패해 concat 연결 기대를 바로잡고
다시 실행했습니다. 수치 게이트를 바꾼 수정이 아니며 두 실행 로그를 모두 보존했습니다.
GitHub CI와 전체 YOLO26 추론·성능 검증은 이번 통과 항목에 포함하지 않습니다.
코드는 별도 작업 브랜치에만 보관했으며 main 병합·모델 게시는 하지 않았습니다.

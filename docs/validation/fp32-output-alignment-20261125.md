# FP32 K80 출력 투영 실패와 정렬 후보

이 문서는 수정에 필요한 원인·검증 자료다. 이 브랜치에는 아직 공통 Conv2d 생성기
수정을 적용하지 않았다. 정확히 검증한 TCL은
[소스 묶음](fixtures/qualified-k80-source-bank.json)에 있고 모델 가중치는 포함하지 않는다.

## 실패 위치

FuryNo5 `tcl_conv2d.py:_fp32_patch_source`는 `[P,F] × [K,F]`의 FP32 곱과 F축 합을
`tk.EinsumByVe`로 계산해 `[K,P]`에 쓴다. 실제 K80 계약에서 공식 TCC가 내부 K128
계획을 물리 K80 범위로 사영하다 거부한다. 단순 dtype 불일치나 메모리 부족 판정이 아니다.

대표 입력은 x `[1,80,8,8]`, w `[80,80,1,1]`, bias `[80]`, 모두 밀집 FP32,
stride1/pad0/dilation1/groups1이다. 출력은 `[1,80,8,8]`이다.
YOLO26n R3의 요청 `2e5761a99a76301673cabb3e`에서 다음 오류가 났다.

```text
Fail to cover valid range
Self: axis = K_1=80; Other: axis = K_1=128
projection.rs:1183; global_adder_tree.rs:561
Compilation failed: On populating O8
```

SDK는 furiosa-tcc/furiosa-torch2026.4.0, 컴파일러 ae27d44cd8,
renegade-8pe, fusion8, single mesh다. R3는940개 중708 compiled,
1 failed,231 not_started로160.620초에 끝났고 피크64.645GB였다.
동일 원인의 다음 계약이 있는지 전체940개 요청의 메타데이터를 먼저 검사했다.

## 그룹과 실제 검증

같은 출력 K80인 pointwise1×1은 다음10개 ABI다.

| 입력 채널 C | 타일 H×W |
|---|---|
| 64 | 8×8 |
| 80 | 8×8,8×4,4×8,4×4 |
| 128 | 8×8 |
| 256 | 8×8,8×4,4×8,4×4 |

K80 depthwise3×3 요청7개도 있지만 별도 구현이므로 같은 근본 원인으로 단정하지 않는다.
원본·반전 버스 이미지의9개 실제 투영 노드에서 총180개 입력·가중치·bias·출력 crop을
수집했다. 기준은 원래 전체 CPU Conv2d 출력 crop이며 후보 구현으로 정답을 만들지 않았다.
직접 타일 CPU 연산도 원본 crop에 고정 atol=rtol=1e-4를 통과했다.

후보는 독립 출력 채널만 K80→128로 0 padding하고, 원래 F축·FP32 곱/합 순서와 bias를
유지한 뒤 실제80채널을 복사해 반환한다. reduction 축에0을 추가하지 않는다.
입력·출력 ABI와 dtype은 그대로다. 코드 생성기에서는 정렬된 작업 텐서의 메모리도 계산해야 한다.

5·9·19번의 실제180건은 고정 atol=rtol=1e-4를 통과했다. 최대 절대차4.578e-5,
각 단일 계산 단계의 공식 Task 표지가 모두 확인됐고 unknown0·CPU 경로0이었다.
독립 재적재는 producer 컴파일 모듈을 로드하지 않았다.
처음 일부 합성 입력의 SDK 표지가 누락된 자료도 남겼다. 단일 EDF/단일 호출인 경우에는
기존 exclusive UID 방법과2호출 음성 대조를 별도로 기록했으며, 이 방법을 여러 EDF를
포함한 모델 전체 추적의 대체물로 쓰지 않았다. 실제180건은 모두 단계 표지로 확인됐다.

## 공통 수정 경계와 남은 검사

1. `_fp32_patch_source`에 순수 출력 채널 정렬 생성을 추가한다. 모델 이름을 검사하지 않는다.
2. 정렬 후 weight/output/중간 작업량을 `_fp32_tile_fits`에 반영하고 초과 시 기존 분할로 넘긴다.
3. 기존 성공 계약과 BF16·depthwise·다른 속성의 생성 경로를 보존한다.
4. 소스 묶음10개, 인접 거부·메모리 경계, 전체 CPU 및 실제 NPU를 다시 확인한다.
5. 원래 전체940개 요청·209개 가중치 바인딩을 검증한 후 전체 모델의 수치·추적·지연을 확인한다.

19번 R4는 검증한10개 정확한 계약만 원래 별도 소스에 적용하고 성공 EDF를 재사용해
컴파일 중이다. 경로는 `/root/.cache/fury-yolo26-upstream-cpu-20261125.mDoTX8/full-r4-k80-family-20261125/`다.
2 worker×Rayon8, 개별2.5GB·전체72GB 가드를 사용한다.
전체 모델과 FuryAwesome 게시 완료는 아직 아니다. 일반화한 공통 생성기 수정도 별도 작업이다.

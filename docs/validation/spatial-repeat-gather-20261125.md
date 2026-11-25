# 정수배 공간 반복의 정적 gather 경로

YOLO26의 두 nearest ×2 레이아웃은 TCC `prelower → postlower`에서
약600초 예산을 넘겼다. 기존 공개 gather의 2열 표 방식으로 같은 ABI의 복사를 수행한다.

`tcl_layout.build_layout`의 적용 범위는 다음과 같다.

- 밀집 rank4 FP32 입력256KiB~1MiB.
- 정확히 H축 repeat_interleave(2), W축 repeat_interleave(2)의 두 연산.
- 음수 축 -2/-1은 같은 정규화 계약으로 처리한다.
- 정수 순번에만 반복을 적용해 gather index를 만들고, 원래 float 비트를 복사한다.
  둘째 동일 lane은 SDK gather가 요구하는 행 폭을 만족시키며 마지막에 제거한다.
- 입력·출력 shape/dtype/stride, dense-value storage와 alias 계약을 보존한다.
  BF16·정수·작거나 큰 값·다른 순서·추가 연산은 기존 경로에 남긴다.

원래 모델의 실수 연산, 해상도, 채널 수 또는 정밀도를 변경하지 않는다.
모델 이름을 분기에 사용하지 않는다. `compiler_sources('layout')`가 이미
이 소스를 추적한다. 높은 수준 인덱스가 무효화돼도 정확한 TCL·ABI·SDK·옵션·EDF SHA를
검증하는 기존 source cache는 그대로 재사용할 수 있다.

## 실제 검증

SDK2026.4.0, fusion8, single mesh, fxbX0.9.9에서 확인했다.

| 계약 | 서버 | 공통 생성기 컴파일/준비 | 결과 |
|---|---|---:|---|
| [1,256,20,20] → [1,256,40,40] | 5 | 0.918초 | random/IEEE3건 및 원본·반전 실제 활성2건 비트 일치 |
| [1,128,40,40] → [1,128,80,80] | 9 | 1.233초 | random/IEEE3건 및 원본·반전 실제 활성2건 비트 일치 |
| [2,64,40,40] → [2,64,80,80] | 5 | 1.228초 | batch2 이웃 계약의 random/IEEE3건 비트 일치 |

각 사례의 공식 계산 단계는 NPU1/1, unknown0, CPU 경로0이다.
실제 활성의 독립 패키지 reload는 producer 컴파일 모듈을 로드하지 않았다.
IEEE 입력에는 임의32비트 패턴·signed zero·subnormal·Inf·NaN payload를 포함했다.
실제 입력은 고정 YOLO26n ONNX의 버스/좌우 반전 이미지에서 수집했고,
원래 준비 그래프의 Resize 출력과 명시적 반복 결과가 비트 일치함을 먼저 확인했다.
fixture SHA256은 `dfdc4dcd19c09f94baf87ea11286b4fa8b8056a9470c8b13c9db7076265892a7`이다.

공통 생성기 적용 후 5번 전체 CPU855 passed/5 skipped 및 FXB102 passed,
9번 레이아웃 검사15개가 통과했다. 5번 전체 작업51.517초·피크45.768GB,
9번8.254초·피크67.303GB이며 전체72GB 가드를 사용했다.
이 시간은 커널 준비와 검증의 범위이며 전체 모델 추론 가속률이 아니다.

```bash
RAYON_NUM_THREADS=16 python tests/hardware/probe_spatial_repeat_gather.py \
  --common --channels 256 --size 20 --output /tmp/nearest-common
```

원시 trace와 독립 결과는 두 서버의
`/root/.cache/fury-yolo26-nearest-common-20261125/`에 보존했다.
전체 YOLO26 패키지는 아직 검증하지 않았다. 남은 K80 FP32 projection과
기존 패딩/덧셈 보완을 합친 전체 빌드·실제 출력·성능 검사가 게시 조건이다.
이 PR은 PR #28 위에 쌓았고, GitHub CI는 계정 결제/spending limit 문제로
시작되지 않아 별도 대기 상태다. 로컬 검사 성공을 GitHub CI 성공으로 표시하지 않는다.

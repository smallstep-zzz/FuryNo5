# RF-DETR-Nano BF16을 SDK 컴파일 단위 3개로 (RNGD 서버 1, SDK 2026.4.0, 2026-11-29)

`stages.py`가 모델을 A(백본)·B(제안+top-k)·D(디코더)·E/F(헤드)로 나누고, `compile_stage.py GROUP`이 묶음을
SDK 컴파일 한 번으로 넘긴다. `pipeline.py`는 [AB] → [층 0] → [층 1+LN+헤드] 3개 단위로 측정한다.
경로(`/root/dongjin/rfbuild`)는 서버 기준이다. 결과와 막힌 지점은 docs/SEMANTIC_PATTERNS.md가 아니라 이 폴더의 설명과
세션 보고를 따른다.

- 단일 단위 실패 원인: SDK 전역 컴파일러의 `there is no axis inside the row to pad`(좁은 행)와 `memory explosion`.
- 막힌 곳 두 가지를 모델 쪽에서 바꿨다: (1) `grid_sample` → hat 가중치 행렬곱(`FastMSDA`), (2) 그래프 입출력 행을 32열로
  패딩(`ref32`). 디코더 전체(층 2개)는 `memory explosion`이라 층 단위로 나눈다.
- 측정: 공개 패키지 18.95~18.99ms(52.6 FPS) vs 3단위 5.74~5.90ms(169~174 FPS), 같은 서버 번갈아 측정.

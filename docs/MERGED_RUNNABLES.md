# 실행 단계 병합 (merged Runnables)

FuryNo5 실행 계획은 단계마다 EDF를 하나씩 실행한다. RF-DETR Seg Nano는 프레임당 23,443번 실행하며, 프로파일에서 NPU가 실제로 일한 시간은 5.8%였다. `tplmachine.merging`은 연속된 단계의 TCL 원본을 SDK `CompileModule` 하나로 컴파일한다. 그 결과를 패키지 옆 `MODEL.fxbx.merged/`에 두면 fxbX가 하나의 `RunnableSequence`로 재생한다.

## 절차

```bash
python -m tplmachine.merging.extract MODEL.fxbx WORK ~/.local/share/tclmachine/artifacts /root/.cache
python -m tplmachine.merging.maxmerge WORK OUT --rules merge-rules-tcc<버전>.json --model NAME --cap 256
python -m tplmachine.merging.sidecar MODEL.fxbx OUT
```

- `extract`는 EDF SHA-256으로 보관된 TCL 원본을 찾는다. 원본이 없는 커널이 있으면 종료 코드 2를 반환한다.
- `maxmerge`는 알려진 충돌을 모두 끊는 최소 개수의 그룹을 만들어 병렬로 컴파일한다.
  - 실패한 그룹은 끝 지점을 먼저, 시작 지점을 나중에 이분 탐색해 최소 실패 구간을 찾는다.
  - 찾은 구간은 TCL 원본과 연결 구조의 서명으로 규칙 파일에 저장한다. 같은 서명의 다른 층과 다른 모델은 컴파일하지 않고 미리 자른다.
  - 혼자서도 실패하는 단계는 패키지 EDF로 남긴다.
  - OOM이나 시그널로 죽은 컴파일은 충돌로 기록하지 않고 다시 시도한다.
  - cgroup 여유가 `--reserve-gib`보다 작으면 새 컴파일을 시작하지 않는다. 페이지 캐시는 회수 가능한 메모리로 본다.
  - 컨테이너 메모리 한도는 80 GiB이고, 컴파일 하나가 27 GB까지 썼다.
- `sidecar`의 멤버는 EDF가 아닌 SDK 직렬화 Runnable이다.
  - 계획 해시, furiosa-torch·furiosa-tcc 버전, 멤버 해시, 단계 연속성, 데이터 흐름, shape가 모두 맞을 때만 fxbX가 사용한다(smallstep-zzz/fxbX#10).
- 단위 시험: `python -m unittest tests.test_merging`

## 측정 (RNGD, SDK 2026.4.0, ExecutionFXB 한 세션에서 번갈아 측정)

| 패키지 | 실행 횟수 | p50 | 확인 |
|---|---:|---:|---|
| all-MiniLM-L6-v2 | 300 → 14 | 9.18 → 1.35 ms | CPU 기준 통과 |
| Qwen3-Embedding-0.6B | 2,396 → 114 | 61.3 → 7.0 ms | CPU 기준 통과 |
| Julia-1 | 2,047 → 1 | 1,030 → 95 ms | 병합 전과 최대 차이 2.9e-6 |
| Laya Typed-Decisions (`--cap 64`) | 4,612 → 73 | 79.9 → 29.8 ms | CPU 기준 통과 |

## 합칠 수 없는 조합 (TCC 2026.4.0과 2026.4.1에서 같음)

| 모델 | 규칙 | 적용 위치 | SDK 오류 |
|---|---:|---:|---|
| MiniLM | 2커널 1개 | 13 | `Option::unwrap() on a None value` (panic) |
| Qwen3-Embedding | 4개 | 113 | `Inconsistent tensor group offsets` 등 |
| RF-DETR Seg | 진행 중 | — | `Inconsistent tensor group offsets` |
| Julia, Laya | 0 | — | Julia는 2,047단계 전체가 그룹 1개로 컴파일됨 |

RF-DETR Seg에서 4단계까지 쪼개도 실패한 다섯 구간은 모두 같은 순서였다.

`layout` → `SiLU` → `constant_padding` → 행 슬라이스 `layout`

이때 `constant_padding`은 zero 텐서를 `concat`으로 붙여 만든다. concat으로 만든 버퍼를 같은 그룹 안에서 오프셋 view로 다시 읽으면 global compiler가 텐서 그룹 오프셋을 맞추지 못하는 것으로 보인다. 생산자에서 패딩을 concat이 아닌 연산으로 쓰면 이 충돌 자체를 없앨 수 있을 것이다(미검증).

## 주의

- 256단계 그룹 두 개가 연달아 실행되면 HAL `PXI-122 (IPC: Duplicate submission)`가 났다(Laya; TCC 2026.4.0과 2026.4.1 모두). 그룹은 하나씩 넣으면 모두 실행된다. `--cap 64`로 다시 만든 73그룹은 정상이었다. 그룹이 하나뿐인 경우(Julia 2,047단계)도 정상이었다. 기본 상한은 64로 두고, 병합 묶음은 배포 전에 실제 NPU에서 병합 전 결과와 비교한다(`fxbX tests/hardware/compare_merged_sidecar.py`).
- 컴파일 시간은 커널 수에 따라 늘어난다. 256단계 그룹은 붐비는 16코어에서 3.5~8분이 걸렸다. 88,504단계 계획은 수 시간이 걸린다.

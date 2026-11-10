# 빈도 우선 첫 구현: 닫힌 배치 영역의 물질화

**transpose/expand→행렬곱 사례 4개가 실제 NPU·수치·반복 실행을 통과했고, 실제 모델 4개에서 규칙 차단이 감소했다. bool 마스크·고차원/FP32 contraction 등은 남아 있으며 전체 모델 NPU 성공은 아니다.**

## 구현

Core ATen 빈도 큐의 첫 대상은 5개 모델에서 직접 317개 노드를 막은 transpose였다. 기존 TCL은 permutation/broadcast 값을 만들 수 있었지만, 캡처된 비연속 뷰와 후속 연산의 연속 입력 계약을 연결하지 못했다. 같은 연산의 TCL을 새로 작성하지 않고 기존 닫힌 layout 생성기를 재사용했다.

`graph_capture.materialize_value_inputs`는 FakeTensor 메타데이터를 보고 안전한 내부 뷰 뒤에 `aten.clone(memory_format=torch.contiguous_format)` 경계를 명시한다. 이 경계는 기존 layout TCL에서 NPU read/write로 컴파일되며 CPU 활성값 복사가 아니다. `aten.t`도 transpose/permute 별칭으로 연결한다.

승인 조건:

- 입력은 정적인 CPU FakeTensor 메타데이터이며 BF16/FP32다. 실제 외부 입력은 기존 contiguous ABI 검사를 유지한다.
- 원래 연산이 기존 layout 생성기에 속해야 한다. 모든 사용자는 불변의 값 연산이며 캡처된 출력은 연속 텐서여야 한다.
- 뷰 자체가 반환되거나 알 수 없는/stride-sensitive 연산·변경 연산으로 흘러가면 변경하지 않는다. 안전한 값 소비자들만 공유하면 하나의 경계를 재사용한다.
- 전체 닫힌 영역이 기존 길이/바이트 예산 안에서 승인되어야 한다. 안 되면 삽입을 되돌려 새 실패 노드를 늘리지 않는다. 미지원 stride-2 slice나 비연속 pointwise producer를 억지로 통과시키지 않는다.
- 수치 dtype을 낮추지 않고 입력/출력 ABI·모델 설정·가중치를 변경하지 않는다. 모델 ID 조건문은 없다.

이는 범용 비연속 텐서 지원 완료가 아니다. 미지원 소비자, 외부로 탈출하는 alias, bool/int64, 예산을 넘는 영역은 기존 차단을 유지한다. 추가 NPU 복사/중간값 메모리가 발생하므로 정확성 개선을 속도 향상이라고 부르지 않는다.

## 작은 실제 NPU 검증

5번 서버 SDK2026.4.0, 기존 fusion8/Single 경로에서 최종 소스를 검증했다. [JSON 증거](validation/value-materialization-20261110/summary.json)에 소스 해시, shape, dtype, 허용 오차와 각 단계의 공식 trace coverage를 보관한다. 원본 FXB/trace는 서버에 남는다.

| BF16 사례 | NPU 확인된 실행 단계 | 변경 입력 반복 | CPU 최대 절대 오차 |
|---|---:|---:|---:|
| t → mm | 2/2 | 5 | 0 |
| transpose → mm | 2/2 | 5 | 0 |
| transpose → bmm | 2/2 | 5 | 0 |
| expand → bmm | 2/2 | 5 | 0 |

모든 사례에서 unknown compute step과 SDK `run_by_cpu` 경로가 0이며 consumer의 CPU fallback이 꺼져 있다. 총 벽시계 34.52초는 컴파일/검증 포함 시간이다. profiler를 켠 호출 시간은 진단용이며 성능 벤치마크가 아니다. 8개 step 위치를 8개 고유 EDF로 세지 않는다. 기존 31개 feature와 합친 35개 사례도 전체 모델 수가 아니다.

```bash
# 호환 SDK가 설치되고 사용 승인을 받은 NPU 서버에서 실행
python tests/hardware/probe_value_materialization.py --out /new/evidence
```

## 실제 모델 사전검사

같은 체크포인트·입력과 CPU-only preflight로 비교했다. 아래 숫자는 현재 producer의 미해결 노드이며 컴파일/NPU 성공 수가 아니다.

| 모델 fixture | 수정 전 | 수정 후 |
|---|---:|---:|
| MiniLM | 54 | 30 |
| LFM2-350M | 273 | 267 |
| Whisper Tiny | 82 | 74 |
| Qwen3.5 소형 fixture | 8,093 | 7,907 |
| DeiT | 65 | 65 |
| ResNet | 62 | 62 |
| SegFormer | 경계 계약 검사에서 차단 | 동일 |
| 양성 대조군 | 0 | 0 |

Qwen 소형 fixture는 기존 9B 패키지나 전체 컨텍스트 검증이 아니다. 체크포인트 ID·입력 범위는 JSON에 기록한다. SegFormer처럼 연산별 승인 이전에 중단된 모델을 0개 실패로 계산하지 않는다. 어떤 모델에서도 수치가 측정 불가능하거나 실패가 증가한 것을 개선으로 세지 않는다.

관련 CPU 테스트 57개 통과(2.09초), 캡처 cohort 105.51초. SDK/패키지 업그레이드·HF 다운로드·25번 서버 접근은 없었다. 훈련/역전파는 실행하지 않았다.

## 다음 수리 순서

갱신된 [전체 Core ATen 표](validation/core-aten-20261110/CORE_ATEN_SUPPORT.md)와 `priority.json`을 사용한다. 현재 bool expand는 5개 모델, matmul과 softmax는 각각 4개 모델을 막는다. matmul은 FP32 입력 126건, 고차원 계약 54건 등으로 나뉘므로 같은 오류로 뭉개지 않는다. 기존 layout 규칙을 보완했다고 이 계약들까지 NPU 실행된 것으로 승격하지 않는다. 원래 실패와 새 큐를 보존하고 해당 공통 계약만 작은 테스트부터 해결한다.

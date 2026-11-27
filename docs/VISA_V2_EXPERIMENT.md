# FuryNo5vISA 단일 GEMM 실험

`FuryNo5vISA`를 사용한다. 아래의 `python -m tplmachine visa … --backend visa`는
같은 실험 경로의 모듈 실행 명령이다. 이 문서는 단일 RNGD의 정적 BF16 GEMM을
다룬다. 입력은 연속 배열 A[M,K], B[N,K], 출력은 C[M,N]이다. FP32로 누산하고
BF16으로 변환한다. 여러 연산은 [그래프 백엔드](FURYNO5VISA_GRAPH.md)를 참고한다.

## 실행

```sh
python -m tplmachine visa build --backend visa --spec examples/visa-gemm.json \
  --output visa-run --optimize --compile
python -m tplmachine visa schedule --backend visa \
  visa-run/m32-n128/opt-artifacts/schedule.json
```

Linux x86-64에서 공식 Furiosa Opt 0.10.0, 같은 버전의 표준 라이브러리·런타임,
`nightly-2026-05-01`, C 호스트 및 AArch64 링커와 libclang을 준비한다.
`--compile`을 생략하면 검증된 JSON에서 소스와 ABI만 생성하므로 NPU나 Rust가 필요 없다.
신뢰할 수 있는 `torch.export` 캡처가 있으면 `--spec` 대신 `--exported layer.pt2`를
사용할 수 있다. 두 입력을 명시하는 bias 없는 정적 BF16 `aten.linear` 영역을 받는다.

컴파일 디렉터리는 신규 경로를 사용한다. 타일별 원본 vISA·스케줄·컴파일 로그와
해시를 남긴다. `--optimize`는 기본 매핑을 컴파일한 뒤 가장 짧은 스케줄의
출력 DMA store가 span의 60% 이상이면 연속 출력 폭을 넓힌 후보를 추가한다. 그 뒤 최단
스케줄에서 오른쪽 입력 전송이 span의 60% 이상이면, 출력 폭을 유지하며 오른쪽
입력 복제 횟수를 줄이는 스트라이프 후보를 추가한다. `--output-dma`와
`--input-dma`로 두 탐색에 해당하는 후보를 처음부터 포함할 수 있다.
`static_shortlist`는 공식 정적 스케줄 순서이며
실측 전의 `selection`은 비어 있다. 기본 배치는 256개 slice를 사용한다.
스트라이프 배치에서도 오른쪽 입력 전송이 span의 50% 이상이면 M 타일을 두 배로
넓힌다. 스트라이프마다 128, 64 또는 32개 활성 slice에 padding을 섞어 256개
물리 매핑 범위를 유지한다.

후보를 명시적으로 링크하거나 `--link-runner auto`로 정적 1순위를 먼저 검증한다.
후보별 Cargo target과 Opt 산출물 폴더를 분리한다. 같은 이미지가 나온 후보는
별개의 런타임 성능으로 해석하지 않는다.

```sh
python -m tplmachine visa link --backend visa visa-run --candidate m32-n128

root=visa-run/m32-n128
python -m tplmachine visa package --backend visa --output gemm.fxbx \
  --abi visa-run/abi.json --schedule "$root/opt-artifacts/schedule.json" \
  --image "$root/linked/gemm.image" --registry "$root/linked/registry.json" \
  --runner "$root/linked/target/release/fury-visa-gemm" \
  --link-receipt "$root/linked/result.json"

python -m tplmachine visa validate --backend visa gemm.fxbx \
  --runtime-python /path/to/installed-fxbx-venv/bin/python --report-dir visa-validation
fxbx run gemm.fxbx --sample
```

단독 컴파일에는 Opt 자체의 `.bin` 및 `.edf` 산출물이 있다. 위 FXBX 경로는
공식 링커가 만든 네이티브 ELF의 Registry Entry에서 이미지 바이트를 읽는다.
패키지는 ABI·정적 스케줄·레지스트리·실행기·이미지를 링크 기록과 대조한다.
같은 이미지가 해당 ELF에 들어 있는지 검사하고 런타임에서 선택한
Entry의 이미지·ABI를 한 번 더 확인한다. 실행기는 공식 `furiosa-opt-rt`를 호출한다.
패키지 예제는 요청마다 네이티브 호스트 프로세스를 띄우므로, 이 요청 지연과
상주 버퍼를 사용하는 커널 실험의 결과를 따로 해석한다.

동일 호스트에 기존 Furiosa Torch/TCC, fxbX와 이 브랜치를 설치한 환경에서 비교한다.

```sh
python tests/hardware/visa_abba.py --build visa-run --output visa-measurement \
  --sdk-python /path/to/furiosa-torch-venv/bin/python
python -m tplmachine visa compare --backend visa --build-report visa-run/build.json \
  --evidence visa-measurement/evidence.json
```

## 최적화 루프

1. **서명 고정.** 연산·shape·dtype·stride·반올림·장치 topology를 고정한다.
   ATen 영역 경계에서 두 배열과 반환 형상을 확인한다. 지원하지 않는 레이아웃이나
   fusion을 발견하면 해당 경계를 실패로 남긴다.
2. **합법적인 후보만 생성.** 타일의 덮임·축 정렬·DPE reduction packet을 먼저
   검증한다. HBM→DM 이동, RHS의 Sub Context→TRF 적재, Main Context의 DPE와 BF16
   commit을 동일한 의미 계약으로 생성한다. Rust는 이 단계의 내부 산출물이다.
3. **스케줄로 비싼 자원을 찾는다.** 원본 ResourceLir에서 cycle 범위, 자원별 겹침을
   제거한 점유, 가장 긴 연산을 본다. `Latency` 대기와 그 원인인 DMA가 겹치면
   두 시간을 더하지 않는다. 이 GEMM은 N 타일을 넓히자 출력 store가 짧아졌다.
   다음으로 오른쪽 입력 DMA가 가장 길어졌고, N 타일을 유지하면서 M 타일을
   넓혀 오른쪽 입력의 복제 수를 줄였다. 논리적인 타일 바이트를 기록하고 물리
   DM·TRF 배치와 뱅크 충돌은 공식 컴파일러의 검증·스케줄에서 확인한다.
4. **정확성 뒤에 실측.** 두 다른 유한 입력의 CPU 기준, 독립 패키지 재로드,
   NPU 완료 순서로 검사한다. 같은 호스트·카드·firmware·입력·완료 경계에서
   단독 실행한다. H2D/D2H, 프로파일러, 초기 로드와 워밍업을 상주 지연에서 분리한다.
   프로파일러에는 별도 호출을 사용한다. ABBA 또는 BAAB로 저장하고
   `visa compare --backend visa --build-report ... --evidence ...`로 평가한다.
   후보의 중앙값이 두 번 모두 기존보다 짧고, 각 반복과 합산 p95가 악화되지 않으며
   지정한 개선 폭을 넘어야 선택한다. 새 shape·SDK·카드에서는 다시 측정한다.
5. **전체 모델로 확장.** 다음 계약은 살아 있는 중간값과 상태를 보존하는
   Linear+Residual, 게이트/업 프로젝션의 입력 재사용, QKV, Attention 순이다.
   완성된 영역의 layout과 scratch 수명을 함께 비교한다. fusion이 중간 저장을
   줄이면서 동시에 TRF나 DM 압력을 키우면 두 안을 같은 전체 구간 경계에서 시험한다.
   여러 영역을 가진 HF 모델에서는 호출 빈도와 실제 병목 비중으로 탐색 예산을
   배정한다. 해당 모델의 출력·실행 순서·메모리 수명을 검증해야 배치할 수 있다.

### 512×512×64 BF16에서 확인한 배치

| 배치 | 활성 slice | 연속 출력 폭 | 공식 정적 span | 가장 긴 DMA |
| --- | ---: | ---: | ---: | --- |
| 16×64 | 256 | 128 B | 45,968 cycles | 출력 store 36,915 cycles |
| 8×128 | 256 | 256 B | 18,125 cycles | 오른쪽 입력 12,882 cycles |
| 16×128 스트라이프 | 128 | 256 B | 12,433 cycles | 오른쪽 입력 6,678 cycles |
| 32×128 스트라이프 | 64 | 256 B | 10,381 cycles | 오른쪽 입력 3,602 cycles |
| 64×128 스트라이프 | 32 | 256 B | 10,902 cycles | 오른쪽 입력 2,075 cycles |

19번 동일 RNGD에서 8×128과 16×128을 ABBA, 경로별 202개 유효 표본으로 비교했다.
상주 완료 중앙값은 25.920→21.205µs, p95는 27.851→23.680µs였다.
별도로 실행한 공식 vISA 프로파일에서 호출별 클러스터 최대 시간은
16.772–17.115→10.307–10.728µs였다. TCL의 공식 Task와는 이벤트 경계가 달라
장치 내부 지연을 수치 하나로 등치하지 않는다.

같은 장치에서 다시 16×128→32×128을 비교한 결과 상주 완료 중앙값은
19.705→17.825µs, p95는 21.440→19.631µs였다. 공식 vISA 프로파일의
호출별 클러스터 최대 시간은 10.260–11.273→8.517–9.141µs였다.
64×128은 오른쪽 입력 DMA가 더 짧았으나 Main Tensor Unit이 2,313→4,361 cycles로
길어져 전체 정적 스케줄은 32×128보다 길었다.

| 같은 장치의 TCL → 32×128 vISA | 상주 완료 p50 | 상주 완료 p95 |
| --- | ---: | ---: |
| 9번 | 79.186→19.935µs | 92.191→22.010µs |
| 19번 | 68.417→17.866µs | 74.222→19.900µs |

각 비교에서 경로별 202개 유효 표본을 사용했다. 첫 호출과 반복당 워밍업 8회,
호스트와 장치 간 복사 시간은 표에서 제외했다. 공식 장치 프로파일의
32×128 클러스터 최대 시간은 8.50–9.26µs, TCL Task 구간 합집합은
7.51–9.15µs였다. 별도 fxbX 재로드에서 두 고정 입력의 BF16 출력은 두 서버에서
각각 262,144개 원소가 CPU 기준과 일치했다. 양쪽에 같은 fxbX 바이트를 사용했다.

19번의 독립 release 링크와 32×128 정적 스케줄 생성은 성공했다. 뒤이은 새 타깃
재컴파일은 파일 캐시를 포함한 cgroup 총량이 77 GB에 닿아 멈췄다. 확정 비교는
9번에서 봉인한 동일 이미지·실행기의 해시를 확인한 다음 두 서버에서 재실행했다.

### 다음 최적화에서 관측할 것

| 관측 | 구현 후보 | 다음 검증 |
| --- | --- | --- |
| 짧고 끊긴 출력 store | N 타일과 실제 출력 layout의 연속 폭 변경 | 동일 dense ABI, DMA cycle과 D2H 포함 지연 |
| 같은 RHS 반복 전송 | 상주 가중치와 재사용 범위를 호스트 계획에 명시 | 동일 가중치 해시, 메모리 사용량과 재할당 횟수 |
| Main/Sub가 서로 대기 | 후보별 실행 순서와 두 버퍼 사용 | 공식 메모리 의존성, 뱅크 한계 및 실제 중첩 |
| QKV나 gate/up이 같은 입력을 읽음 | 공유 fetch 또는 동일한 축에서의 묶음 | 분기별 dtype와 출력 순서, 전체 영역의 수치 동일성 |
| 빠른 커널인데 서비스 지연이 큼 | 프로세스·이미지·버퍼 상주, 전송과 완료 경계 분리 | 단일 요청 p95와 연속 처리량을 별도 측정 |
| 균형이 안 맞는 디코드/프리필 | 형상·호출 빈도 범위로 후보 묶음 구성 | 최대 지원 문맥과 상태/KV 수명, 입력 잘림 없음 |

버퍼 재사용, 두 버퍼 스케줄, fusion은 지금의 단일 GEMM에 자동 적용하지 않는다.
경계가 생기는 원인을 그래프·스케줄과 함께 기록하고 주효과가 분명한 후보부터 추가한다.

TVM의 규칙 기반 후보 생성과 실측 선택을 가져왔다. OpenXLA의 실측 결과 재사용
방식은 같은 워크로드·도구 체인·장치의 검증 기록에만 적용할 수 있도록 설계했다.
정적 추정 모델은 관측 표본과 경계가 늘어난 뒤 개선한다. 현재 구현에서 전역
HF 그래프 컴파일, 장치 간 분할, QKV/Attention fusion은 후속 계약이다.

- [Furiosa Opt v0.10.0 릴리스](https://github.com/furiosa-ai/furiosa-opt/releases/tag/v0.10.0)
- [GEMM 매핑과 검증](https://developer.furiosa.ai/furiosa-opt/book/quick-start/kernel-design.html)
- [스케줄과 뱅크 경합](https://developer.furiosa.ai/furiosa-opt/book/scheduling/schedule.html)
- [Furiosa의 튜닝 절차](https://developer.furiosa.ai/furiosa-opt/book/scheduling/tuning.html)
- [Furiosa Opt 런타임 및 Registry](https://github.com/furiosa-ai/furiosa-opt/blob/v0.10.0/furiosa-opt-rt/README.md)
- [Apache TVM MetaSchedule](https://tvm.apache.org/docs/deep_dive/tensor_ir/tutorials/meta_schedule.html)
- [OpenXLA 실측 결과 재사용](https://openxla.org/xla/persisted_autotuning)

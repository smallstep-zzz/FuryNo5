# YOLO·SAM 3.1·FLUX.2의 레이어별 최적화

실행 계획이나 원본 모델에서 반복되는 구간을 직접 골라, 실제 가중치와 입력에서 비교했다. 측정은 Furiosa SDK 2026.4.0, PyTorch 2.10.0+cpu, RNGD fusion=8로 진행했다. 속도 측정은 워밍업 이후 실행 순서를 교대하며 완료를 동기화했다. NPU 추적은 별도 호출에서 수집했다.

## YOLO11n·YOLO26n의 SPPF

공식 Ultralytics ONNX의 9번 SPPF에서 5×5 풀링 세 번을 연속 실행하고 입력과 세 출력을 채널 방향으로 연결한다. 이 네 동작을 한 SDK Runnable로 묶었다. 이어지는 1×1 합성곱은 원래 경계를 유지했다. [Ultralytics 공식 테스트 체크포인트](https://github.com/ultralytics/assets/releases/tag/v8.4.0) · [YOLO26 문서](https://docs.ultralytics.com/models/yolo26/)

9번 서버에서 두 모델의 실제 FP32 `[1,128,20,20]` 중간값을 사용했다. 원본 이미지와 좌우 반전 및 합성 입력의 출력이 기준과 비트 단위로 일치했다. 호출당 Runnable은 3→1, NPU Task는 6→2, 연결을 위한 장치 내 복사는 4→0이다. CPU 폴백은 0건이었다.

| 구간 | 상주 입력부터 CPU 출력까지 P50 | 입력·출력 전송 포함 P50 |
| --- | ---: | ---: |
| 공식 YOLO11n SPPF | 0.874 → 0.347 ms | 1.032 → 0.507 ms |
| 공식 YOLO26n SPPF | 0.860 → 0.344 ms | 1.025 → 0.504 ms |

별도 후보는 겹치는 비교를 공유해 단일 풀의 `aten.maximum`을 8→6으로 줄였으나 실행 시간 차이가 작았다. 세 풀 전체에 적용하면 SDK 스케줄 검사에서 `T770(64..640) is used without wait`가 발생했다. [부분 결과](validation/representative-optimizations-20261124/yolo-sppf.json) · [단일 풀 비교](validation/representative-optimizations-20261124/yolo-sppf-reuse-single.json) · [컴파일 기록](validation/representative-optimizations-20261124/yolo-compile.txt)

기존 공개 YOLO11 전체 경로는 다른 체크포인트를 쓰므로, 해당 패키지를 별도로 복사해 SPPF만 바꿨다. 원본 이미지 두 건의 raw 탐지 결과가 기준 경로와 비트 단위로 일치했고, 기존 ONNX 기준 허용 오차를 통과했다. 추가 컴파일과 CPU 폴백은 0건이었다. 두 독립 비교의 P50은 상주 입력 26.479→26.023 ms와 25.407→24.839 ms, 전송 포함 27.496→26.817 ms와 26.298→25.721 ms였다. YOLO26n의 검증 범위는 SPPF다. [전체 비교 1](validation/representative-optimizations-20261124/yolo11-full-first.json) · [전체 비교 2](validation/representative-optimizations-20261124/yolo11-full.json) · [체크포인트 구분](validation/representative-optimizations-20261124/yolo-model-provenance.json)

## SAM 3.1의 QKV 재배치

25번 서버에서 실제 프레임의 QKV 투영 결과를 비교했다. 기존 경로는 Q·K·V를 각각 선택하고 순서를 바꾸는 gather를 호출한다. 대안은 `[B,S,3,H,D]`에서 인접한 폭 `D` 행을 단위로 한 번에 gather해 `[3,B,H,S,D]`를 만들고, NPU에서 세 contiguous view로 반환한다.

| FP32 입력 | 장치 상주 완료 P50, 세 독립 비교 | 감소율 |
| --- | ---: | ---: |
| 윈도우 `[9,576,3,16,64]` | 0.906~0.912 → 0.883~0.889 ms | 2.48~2.65% |
| 전체 토큰 `[1,5184,3,16,64]` | 0.908~0.912 → 0.887~0.891 ms | 2.24~2.28% |

원본과 부호를 반전한 입력에서 출력이 비트 단위로 일치했다. 호출당 Runnable은 3→1이었고 완전한 추적 반복에서 NPU Task는 6→2였다. CPU 폴백은 0건이었다. 세 텐서를 TCL의 직접 반환값으로 내보내는 시도는 `prelower → postlower`에서 45초 상한에 걸렸다. 기존 전체 인코더는 FP32 QK 수축, 전체 마스크 빌드는 `[14400,2] × [2,256]` 수축의 컴파일러 오프셋 검사에서 멈췄다. [실측 결과](validation/representative-optimizations-20261124/sam31-qkv.json)

## FLUX.2 Klein 4B의 RoPE 회전

5번 서버에서 512×512, 128텍스트 토큰, 4단계 설정을 사용했다. 기존 디노이저는 25개 블록의 Q와 K에 대해 단계마다 50번, BF16 `[27648,128] × [128,128]` 곱셈으로 RoPE의 인접 채널 교환과 부호 반전을 수행한다. 고정 회전 행렬을 확인하고, 같은 출력을 내는 직접 채널 교환 TCL을 작성했다. [공식 체크포인트](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) · [Diffusers FLUX.2 구현](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/transformers/transformer_flux2.py)

원본 4단계에서 뽑은 여덟 BF16 Q·K 입력의 결과가 비트 단위로 일치했다. TCL 컴파일은 4.16초였다. 입력 상주와 장치 동기화 기준 P50은 0.0768→0.0759 ms, CPU 출력까지는 1.237→1.233 ms였다. CPU 폴백은 0건이었다. 회전만 디노이저 50곳에 적용한 P50은 7.837→7.836초로 차이가 작았다. [회전 커널 비교](validation/representative-optimizations-20261124/flux-rotate.json) · [디노이저 비교](validation/representative-optimizations-20261124/flux-rotate-denoiser.json)

인접한 FP32 곱셈, 덧셈과 BF16 변환까지 함께 줄이는 시도에서 SDK의 `elementwise_fusor.rs:242`가 `Option::unwrap()` 오류로 컴파일을 끝내지 못했다. 재현 입력과 로그는 5번 서버의 `/root/.cache/fury-opt-three-20261124/flux`에 보관했다. [거부된 TCL](validation/representative-optimizations-20261124/flux-rejected-rope.tc)


## FLUX.2의 실제 병목인 V 재배치

회전 커널 50회의 장치 시간 합계는 1.409ms였다. 전체 추적에서는 20개 단일 스트림 블록의 V 선택·전치에서 7.253초가 관측됐다. 이는 추적에서 확보한 장치 작업 구간 7.741초의 약 94%다. 기존 TCL은 `[1,1152,9216]`에서 마지막 3,072개 채널을 잘라 여러 번 materialize한 후 헤드를 앞으로 옮긴다. 대안은 폭 128인 연속 행을 직접 `[1,24,1152,128]` 순서로 gather해 최종 버퍼를 한 번에 만든다. [단계별 추적 집계](validation/representative-optimizations-20261124/flux-trace-hotspots.json)

| 측정 범위 | 기존 → V gather | 확인 |
| --- | ---: | --- |
| V 레이아웃, 장치 상주 완료 P50 | 362.614 → 0.264 ms | 원본 두 스텝에서 CPU 기준과 비트 일치 |
| 디노이저 한 단계 P50 | 7,837.165 → 565.431 ms | 92.8% 단축. 실제 네 단계 입력의 출력이 비트 단위로 일치 |
| 512×512 이미지 한 장, 네 단계 | 34.219 → 4.844초 | 같은 초기 시드와 프롬프트 임베딩. 네 디노이저 출력과 최종 픽셀 일치 |

디노이저 비교는 워밍업과 로드를 제외한 각 8회 호출이다. 이미지 비교는 한 장씩 생성했다. 스케줄러·VAE는 두 경로 모두 CPU에서 같은 원본 구현을 실행했다. 오프라인 디노이저 프로파일에서 교체된 20곳 모두 양쪽에서 NPU Task를 확인했다. SDK의 타임스탬프 경고로 나머지 계산 단계 중 기존 6개와 후보 11개의 추적은 미확인이다. CPU 폴백은 비활성화했고 `run_by_cpu` 관측은 0건이었다. [단일 레이아웃 실측](validation/representative-optimizations-20261124/flux-value-layout.json) · [디노이저 비교](validation/representative-optimizations-20261124/flux-value-denoiser.json) · [교체 지점 추적](validation/representative-optimizations-20261124/flux-value-coverage.json) · [이미지 비교](validation/representative-optimizations-20261124/flux-images.json)

FuryNo5의 기본 레이아웃 빌더는 검증된 BF16 shape과 slice·view·permute 계약에서 gather를 선택한다. 정상 빌드 진입점에서 실측한 것과 같은 TCL 및 EDF를 생성했다. 레이아웃과 실행계획 관련 회귀 테스트 73개를 통과했다. 비교에 사용한 FXBX는 5번의 `/root/.cache/fury-opt-three-20261124/flux/v-layout-exp.fxbx`에 보관했다.

## 재현

[하드웨어 비교 코드](../tests/hardware/representative_optimizations)에 스크립트를 보관했다. 보존한 모델 가중치와 입력은 각 서버의 캐시에서 읽는다. 테스트는 별도 산출물을 만든다.

- YOLO의 `sppf_bench.py`는 현재 폴더의 공식 `yolo11n.onnx`, `yolo26n.onnx`, `bus.jpg`로 부분 입력을 캡처한다. `full_yolo11_bench.py`는 기존 공개 실행 패키지를 푼 폴더와 결과 폴더를 받는다.
- SAM 3.1의 `bench_sam_qkv.py`는 저장된 FP32 투영 입력으로 `prepare`와 `run`을 나눠 실행한다.
- FLUX의 `capture_query_key.py`, `pair_swap.py`, `bench_rotate.py`는 원본 레이어의 입력 캡처, TCL 컴파일, 실행 비교를 맡는다. `build_rotate_candidate.py`는 고정 행렬과 패키지 체크섬을 확인한 뒤 디노이저의 해당 위치만 교체한다. `compare_denoiser.py`는 네 스텝의 실제 입력으로 전체 디노이저를 재생한다.
- `value_layout.py`는 기본 빌더의 V 레이아웃을 컴파일한다. `capture_value.py`와 `bench_value_layout.py`는 실제 입력을 만들어 비교한다. `build_value_candidate.py`는 같은 ABI의 EDF로 20곳을 교체한다. `compare_image.py`는 두 패키지를 같은 설정으로 돌려 PNG를 비교한다.

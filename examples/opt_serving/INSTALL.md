# Furiosa 공식 vLLM 경로로 Qwen3-1.7B 서빙

이 예제는 `furiosa-opt-vllm` 플러그인이 Hugging Face의 BF16 Qwen3-1.7B 체크포인트를 공식 Rust 모델 구현으로 실행하는 경로다. FuryNo5가 생성한 커널로 같은 모델을 실행한다면 이 서버의 출력을 정확성과 지연의 대조군으로 사용할 수 있다. [공식 Quickstart](https://github.com/furiosa-ai/furiosa-opt-models/blob/c982976100d18d7a9641d5a8c22b89cec4544049/docs/getting-started/quickstart.md)

## 실행 환경 준비

공식 설치 대상은 Linux x86_64, glibc 2.39 이상(예: Ubuntu 24.04), SDK 2026.4 이상의 RNGD 드라이버다. 호스트 C 컴파일러, aarch64 크로스 컴파일러와 개발 헤더, Rust/rustup, cargo-binstall, uv가 필요하다. vLLM은 CPU wheel로 호스트 스케줄러를 실행하고 모델 계산은 Furiosa 플러그인이 맡는다. [고정 버전의 설치 문서](https://github.com/furiosa-ai/furiosa-opt-models/blob/c982976100d18d7a9641d5a8c22b89cec4544049/docs/getting-started/installation.md)

다음 명령은 장치가 있는 Linux의 빈 작업 디렉터리에서 실행한다. 드라이버와 시스템 도구는 운영 환경에 맞게 먼저 준비한다.

```bash
getconf GNU_LIBC_VERSION
ls /dev/rngd

git clone https://github.com/furiosa-ai/furiosa-opt-preview
git -C furiosa-opt-preview checkout --detach 9481ae2db8c465b9c7008dcfa787721982789d3e
git clone https://github.com/furiosa-ai/furiosa-opt-models
git -C furiosa-opt-models checkout --detach c982976100d18d7a9641d5a8c22b89cec4544049

cd furiosa-opt-models
uv venv --python 3.11 .venv
source .venv/bin/activate
cargo binstall --manifest-path ../furiosa-opt-preview/cargo-furiosa-opt/Cargo.toml \
    --install-path "$VIRTUAL_ENV/bin" cargo-furiosa-opt
CARGO=cargo-furiosa-opt uv pip install --torch-backend cpu ./integrations/furiosa-opt-vllm
python -c 'import furiosa_opt_engine as e; print(e.LoadOptions())'
```

`cargo binstall`은 지정한 manifest에서 이 컴파일러 스냅샷과 일치하는 바이너리 위치를 읽는다. 플러그인을 처음 설치할 때 엔진과 모델 함수를 컴파일하므로 시간이 든다. 플러그인은 0.1.0, vLLM은 0.31.0+cpu, 모델과 토크나이저는 동일 리비전으로 고정했다. [컴파일러 지문](https://github.com/furiosa-ai/furiosa-opt-models/blob/c982976100d18d7a9641d5a8c22b89cec4544049/Cargo.toml) · [컴파일러 패키지](https://github.com/furiosa-ai/furiosa-opt-preview/blob/9481ae2db8c465b9c7008dcfa787721982789d3e/cargo-furiosa-opt/Cargo.toml) · [Qwen 체크포인트](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e)

## 실행하고 요청 보내기

검증 환경은 vLLM 0.31.0+cpu와 fxbX 0.9.4 소스에 동봉한 종료 패치를 적용했다. 새 전용 가상환경에 두 패키지를 설치한 후 이 예제 디렉터리에서 아래 명령을 한 번 실행한다. GNU `patch`가 필요하다. 각 명령은 현재 Python이 import하는 패키지의 위치를 사용하며, 이미 수정된 소스는 재적용할 필요가 없다.

```bash
vllm_root=$(python -c 'import importlib.util as u; from pathlib import Path; print(Path(u.find_spec("vllm").origin).parent.parent)')
fxbx_root=$(python -c 'import importlib.util as u; from pathlib import Path; print(Path(u.find_spec("fxbex").origin).parent.parent)')
patch --dry-run --forward --fuzz=0 -d "$vllm_root" -p1 < vllm-cpu-allocator.patch &&
  patch --forward --fuzz=0 -d "$vllm_root" -p1 < vllm-cpu-allocator.patch
patch --dry-run --forward --fuzz=0 -d "$fxbx_root" -p1 < fxbx-session-log.patch &&
  patch --forward --fuzz=0 -d "$fxbx_root" -p1 < fxbx-session-log.patch
```

vLLM은 PyTorch 가속기를 사용할 수 있을 때 캐시를 해제한다. Opt 엔진이 소유한 장치와 분산 실행 상태는 기존 종료 경로에서 정리한다. fxbX CLI는 모델을 불러올 때 연 로그 파일을 워커 종료까지 유지한다. 공식 HTTP 런처는 처리 중인 요청과 워커 정리를 위해 종료 대기 시간을 30초로 설정한다.

할당된 장치 번호를 `furiosa-smi status`로 확인한다. 예를 들어 3번 서버처럼 `npu2` 한 장을 할당받았다면 서빙 프로세스의 환경에 다음 값을 설정한다. 검증한 플러그인은 마스크가 없으면 첫 번째 로컬 랭크를 물리 칩 0에 연결하려 했다.

```bash
export FURIOSA_VISIBLE_CHIPS=2
```

위 가상환경을 활성화한 상태에서 이 예제의 `serve_opt.sh`가 있는 디렉터리로 이동한다.

```bash
bash serve_opt.sh --check
bash serve_opt.sh
```

`--check`는 설치된 패키지 버전과 vLLM이 선택한 플랫폼을 확인한다. 실제 장치 실행은 서버를 시작하고 요청을 보낸 뒤 확인한다. 첫 시작 때 가중치 및 토크나이저를 HF 캐시에 받고 가중치를 NPU에 적재한다. 서버가 준비되면 같은 호스트의 다른 터미널에서 요청한다.

```bash
curl --fail-with-body -sS http://127.0.0.1:8000/v1/models
curl --fail-with-body -sS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-1.7B","prompt":"The capital of Korea is","temperature":0,"max_tokens":12}'
```

응답의 `choices[0].text`에서 생성된 텍스트를 확인한다. 중지는 서버 터미널에서 Ctrl+C를 누른다. 최초 요청은 cold start로 별도 기록하고, 이후 같은 프롬프트 길이·생성 길이·동시성으로 후보와 비교한다.

## 지원 범위를 확인하는 방법

이 리비전에서 모델 로더는 체크포인트의 아키텍처와 설정에 맞는 컴파일된 구현을 레지스트리에서 선택한다. 실행 계획을 담은 `.fxbx`는 다른 형식이다. Qwen3-1.7B의 성공만으로 Qwen3.5, 임의의 양자화, KV 레이아웃, 다른 모델의 생성 지원을 판정할 수 없다. [공식 선택 코드](https://github.com/furiosa-ai/furiosa-opt-models/blob/c982976100d18d7a9641d5a8c22b89cec4544049/crates/furiosa-opt-engine/src/load.rs#L150-L207)

새 체크포인트를 조사할 때는 설정과 원본 가중치가 담긴 로컬 HF 디렉터리를 사용해 엔진의 사전 판정을 먼저 호출할 수 있다. 이 단계는 장치를 열지 않으며, 통과해도 실제 weight load·정확도·속도는 별도로 확인해야 한다. [엔진 Python 예제](https://github.com/furiosa-ai/furiosa-opt-models/blob/c982976100d18d7a9641d5a8c22b89cec4544049/docs/engine/python.md)

```bash
python - /path/to/local/hf-snapshot <<'PY'
import sys
from pathlib import Path
import furiosa_opt_engine as engine

directory = Path(sys.argv[1])
if not (directory / "config.json").is_file():
    raise SystemExit("Pass the HF snapshot directory containing config.json")
print(engine.LoadOptions().parse(engine.Checkpoint(str(directory))))
PY
```

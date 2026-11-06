# Codex 실행 지시 — 04만 먼저 읽고, 첨부 조회 도구로 필요한 항목만 가져와라

개정일: 2026-11-07 · 실행 가능한 조회 도구 포함판

**이 04만 먼저 전체 읽어라. `tpl_catalog.py`는 이미 구현·오프라인 테스트한 읽기 전용 조회 도구다. 같은 JSON importer/조회기를 다시 작성하지 말고 아래 API를 사용하라.** Python 3.10+ 표준 라이브러리만 사용한다. NPU·네트워크·패키지 설치는 필요 없다.

## 0. 무엇을 읽고 무엇을 실행할 것인가

| 파일 | 역할 | 처리 지침 |
|---|---|---|
| `04_CODEX_IMPLEMENT_AND_COLLECT.md` | 필수 작업 지침 | 처음에 이 파일만 전체 읽기 |
| `tpl_catalog.py` | 이미 작성된 조회 도구 | 소스를 먼저 읽거나 재작성하지 말고 API/CLI 사용. 도구 자체의 오류 때만 해당 함수 조사 |
| `query_example.py` | 실행 가능한 예제 | 선택적으로 실행. 04의 예제만 이해해도 사용 가능 |
| `tests/test_tpl_catalog.py` | 도구 회귀 검사 | 코드는 읽지 않아도 됨. 필요 시 실행 |
| `02_TPL_CANDIDATE_CATALOG.json` | 후보군 데이터 | 직접 cat/read하지 말고 Catalog로 조회 |
| `03_REALISTIC_SCENARIOS.json` | 시나리오 데이터 | 동일 |
| `05_SOURCE_LOCK_AND_EVIDENCE.json` | 소스·버전 데이터 | 동일 |
| `06_FURIOSA_UPSTREAM_SEEDS.json` | 반복 처리할 수치 설정 | `iter_seeds()`로 일반 코드가 처리 |
| `01_TPL_CANDIDATE_RESEARCH_KO.md` | 참고 보고서 | 평상시 열지 않음. 실패 관련 절만 `reference()`로 조회 |

원래 여섯 파일 중 01·02·03·05·06은 변경하지 않았다. 04를 수정하고 조회 도구·예제·테스트만 추가했다. JSON 전체를 **프로그램이 읽는 것**은 정상이다. 전체 내용을 **LLM 문맥에 출력하는 것**을 피해야 한다.

모든 ID를 조회해서 하나씩 요약하거나, `find()`의 모든 페이지를 출력하는 방식으로 이 정책을 우회하지 마라. 이미 구현된 규칙으로 처리할 설정·shape·정상 결과는 코드와 DB에서 다루고 집계만 보고한다.

최종 목표는 조사된 좋은 구현을 재사용 가능한 생성 규칙으로 연결하고, 현실적인 L2 서브그래프의 동등한 후보를 RNGD에서 검증·측정하여 기존 데이터에 누적하는 것이다. **이 조회 도구는 그 작업에 필요한 자료 접근만 담당한다.** 컴파일러·튜너·스케줄러·NPU 실행기가 아니며, 조회 도구를 실행했다는 것으로 실험 완료를 보고하지 않는다.

최신 checkout·dirty tree·설치 SDK·실행 중 수집기와 고정 source snapshot을 확인한다. 기존 작업을 덮어쓰지 않고 SDK/드라이버를 무단 변경하지 않는다. 대규모 재훈련·자동 승격·PyPI/HF 배포는 이번 기본 범위가 아니다.

## 1. 반드시 이해할 역할과 한계

- **TPLMachine:** 의미 계약과 registry로 구현을 찾고, 검증된 규칙으로 후보를 생성하며, 분석·실험 선택·컴파일 요청·실측·데이터 누적을 지휘한다.
- **FHA:** 없는 연산 의미·primitive·생성 규칙을 보완하고 정확성·상태·회귀 테스트와 함께 반환한다. 같은 규칙으로 가능한 수십 개의 후보를 매번 FHA/LLM이 작성하지 않는다.
- **FXBEX:** 검증된 실행 결과를 패키징·적재·실행하고, 지원되는 PyTorch/Transformers/Diffusers의 호출·출력·상태 계약을 연결한다. 실행 중 임의 재컴파일·숨은 모델 CPU fallback은 허용하지 않는다. 정상 호스트 전후처리는 별개다.

여기서 TPL은 구현·템플릿·전략의 프로젝트 명칭이다. TCL, Rust, vISA, NKI, CUDA/Triton/Pallas는 동일 언어가 아니다. 타사 전략이 RNGD에 그대로 실행되는 것도 아니다.

이 패키지는 **소스 기반 후보 조사 자료**다. 로컬에서 포팅·컴파일·실행을 완료한 registry가 아니다. 02의 모든 `state`는 `source_reviewed_not_rngd_validated`, 로컬 검증 flag는 false다. 06의 공개 실행시간은 로컬 학습 Y가 아니다.

**기계 처리와 의미 구현의 경계:** JSON에는 자유서술 문장이 있다. parser는 그 문장을 보존·분류할 수 있지만, 문장만 읽고 실행 가능성을 자동 증명할 수는 없다. 새로운 RuleBundle을 처음 구현할 때만 선택된 후보의 의미·제약·테스트 카드와 관련 소스를 읽어라. 규칙 구현·테스트가 끝난 뒤 동일 규칙의 수치·shape 반복은 일반 코드가 처리한다.

## 2. 준비된 조회 API — JSON 구조를 다시 조사하지 않는다

### 2.1 최초 실행은 이 정도로 충분하다

압축을 해제한 `TPL_Research_Pack/`에서 다음을 실행한다.

```bash
python tpl_catalog.py summary
```

반환되는 것은 개수·참조 비대칭 집계·검사 범위뿐이다. 기대 개수는 후보 23, 시나리오 26, 출처 37, seed 65(43+22), 연결 비대칭 20이다. 버전이 달라 개수가 바뀌면 원인을 확인하지 숫자를 맞추려고 삭제하지 않는다.

정상 출력이면 다음으로 **현재 구현할 후보 하나**만 가져온다.

```bash
python tpl_catalog.py card F01 --scenario R01
```

이 호출은 F01의 의미·제약·필수 테스트, R01 시나리오, 관련 S01/S02/S03 출처 카드, 대표 seed 한 개를 묶는다. 제약을 잘라내지 않는다. **01 보고서나 인터넷 소스를 읽지는 않는다.** 외부 소스는 실제 규칙 구현 시 필요한 pinned 파일·함수만 별도로 확인한다.

필요한 경우 도구 검사는 다음과 같이 수행한다. 테스트 파일을 사전에 읽을 필요는 없다.

```bash
python -m unittest discover -s tests -v
```

### 2.2 Python 함수

```python
from tpl_catalog import Catalog

catalog = Catalog()  # tpl_catalog.py 옆의 4 JSON을 한 번 읽어 검증·색인
# 다른 폴더의 자료를 쓰면 Catalog("/absolute/path/to/TPL_Research_Pack")
```

같은 프로세스 안에서는 `Catalog`를 한 번 생성해 재사용한다. 반환값은 사본이므로 호출자가 수정해도 원본 파일·색인은 변경되지 않는다.

| 호출 | 반환·용도 |
|---|---|
| `catalog.summary()` | 집계와 검사 범위만 반환 |
| `catalog.get("F01")` | 한 항목의 짧은 요약 |
| `catalog.get("F01", fields=["title", "priority"])` | ID와 요청한 최상위 필드만 반환 |
| `catalog.get("F01", detail=True)` | **해당 한 항목만** 전체 반환. 구현·예외 조사 때 명시적으로 선택 |
| `catalog.find("candidate", where={"priority": "P0"}, limit=3)` | 조건 검색. `total/items/next_offset`이 있는 페이지 |
| `catalog.card("F01", scenario_id="R01")` | 규칙 구현에 필요한 한 장의 카드 |
| `catalog.links("F01")` | 관련 ID와 seed 개수. 연결 전체를 재귀 확장하지 않음 |
| `catalog.seed_config("F01-M01")` | 생성기에 넣을 설정만. upstream 시간은 제외 |
| `catalog.iter_seeds("F01")` | F01의 설정을 한 개씩 Python iterator로 반환. LLM 출력용이 아님 |
| `catalog.reference("F01", max_chars=4000)` | **명시적 요청일 때만** 01의 F01 절을 읽어 반환 |
| `catalog.input_hashes()` | 네 JSON의 SHA-256. provenance 기록용 |

`kind`는 `candidate`, `scenario`, `source`, `seed` 중 하나다. ID로 레코드 종류를 자동 찾으므로 파일 번호나 배열 위치를 기억할 필요가 없다.

검색 페이지는 기본 5개, 최대 20개다. 결과에 `next_offset`이 있으면 실제 필요한 경우에만 `offset`을 넘겨 다음 페이지를 조회한다. Python이 전체 자료를 검색하되 결과를 전부 LLM에 내보내지 않는다.

`where`는 최상위 필드의 정확한 값 비교다. `source_ids`, `candidate_ids` 같은 리스트는 단일 값을 주면 포함 여부를 검사한다. `text`는 내용의 대소문자 무시 부분문자열 검색이다. 임의 정규식·SQL·eval은 실행하지 않는다.

```python
# P0 후보 3개의 이름·종류만 확인
page = catalog.find(
    "candidate", where={"priority": "P0"},
    fields=["title", "priority", "kind"], limit=3,
)

# 특정 출처를 사용하는 후보 찾기
page = catalog.find("candidate", where={"source_ids": "S01"}, limit=3)

# Ring routing seed 중 대표 한 개만 확인
page = catalog.find(
    "seed", where={"candidate_id": "F01", "routing": "Ring"}, limit=1,
)

# 시나리오의 구조와 제안 축만 확인
row = catalog.get("R04", fields=["name", "canonical_graph", "proposed_axes"])
```

`get/find`는 `_record_type`과 ID를 유지한다. seed 결과에는 `candidate_id`, `seed_type`, `source_id`, `local_rngd_validated`, `do_not_train_as_local_y`도 포함한다. 이들은 조회기가 덧붙인 분류·안전 메타데이터이며 원본 JSON은 수정하지 않는다. 선택적 필드가 실제로 없으면 응답에서 생략한다. `null`과 없는 필드, 0을 서로 바꾸지 않는다.

모르는 ID·필드·스키마·손상된 참조·잘못된 seed 식은 `CatalogError`다. 오류를 해결하려고 JSON 전문을 출력하지 말고 오류의 ID/필드만 확인한다.

### 2.3 같은 API를 CLI에서 호출

```bash
python tpl_catalog.py get F01 --fields title,priority
python tpl_catalog.py find candidate --where priority=P0 --limit 3
python tpl_catalog.py find candidate --where source_ids=S01 --limit 3
python tpl_catalog.py find seed --where candidate_id=F01 --where routing=Ring --limit 1
python tpl_catalog.py get R04 --fields name,canonical_graph,proposed_axes
python tpl_catalog.py links F01
python tpl_catalog.py seed-config F01-M01
```

경로를 지정하려면 `--pack /path/to/pack`을 하위 명령보다 앞에 둔다. `--where rows=8`, `--where local_rngd_validated=false`처럼 JSON 숫자·Boolean도 사용할 수 있다. CLI는 성공 시 stdout에 JSON을, 실패 시 stderr에 오류 JSON과 종료 코드 2를 반환한다.

## 3. 대표 한 건을 이해하고 나머지는 기계 처리하라

연결은 다음과 같다.

```text
R01(시나리오) → F01(구현 후보군) → S01/S02/S03(코드 근거)
                    └─ F01-M01…(수치 설정)
```

`catalog.seed_config("F01-M01")`의 실제 반환 예시는 다음과 같다.

```json
{
  "seed_id": "F01-M01",
  "candidate_id": "F01",
  "seed_type": "contraction",
  "source_id": "S01",
  "local_rngd_validated": false,
  "do_not_train_as_local_y": true,
  "parameters": {
    "input": 512,
    "output": 10752,
    "parts": 1,
    "blocks": 64,
    "passes": 1,
    "routing": "Replicated",
    "rows": 8,
    "chunk": 512,
    "block": 84
  }
}
```

F01의 의미·제약·필수 테스트를 `card()`로 한 번 이해하고 생성 규칙을 구현한 다음, 아래처럼 수치 설정을 반복 처리한다.

```python
from tpl_catalog import Catalog

catalog = Catalog()
count = 0
for seed in catalog.iter_seeds("F01"):
    parameters = seed["parameters"]
    # 여기에서 이미 구현·검증한 RuleBundle의 supports/lower/queue에 연결한다.
    # 해당 프로젝트의 실제 인터페이스로 연결하며 존재하지 않는 API를 가정하지 않는다.
    # 후보마다 print(seed), LLM 호출, 에이전트 재작성은 하지 않는다.
    count += 1
print({"candidate_family": "F01", "seed_count": count})
```

현재 F01은 43개, F02는 22개다. `iter_seeds("F02")`는 `half/parts/kept/passes`를 반환하며 F01의 `chunk/block` 식을 강제로 적용하지 않는다. 다른 후보군은 수치 seed가 없을 수 있으며 이것이 오류나 실행 불가를 의미하지 않는다.

`seed_config/iter_seeds`는 시간 필드를 필드 허용 목록으로 제거한다. 그래도 반환한 설정은 **로컬 NPU 검증을 통과한 것이 아니다.** compiler legality·메모리·정확성 검사는 실제 작업 단계에서 별도로 수행한다.

공개 시간값을 진단에 꼭 써야 할 때만 `get("F01-M01", fields=["upstream_listed_us", "upstream_derived_us"])`를 호출한다. 이를 로컬 Y 또는 rank 정답으로 사용하지 않는다. 모델 학습기 전체의 누수 방지까지 조회 도구가 강제해주는 것은 아니다.

## 4. 데이터 해석에서 한 번만 이해할 규칙

### 공통 규칙

- 02는 `candidates`, 03은 `scenarios`, 05는 `sources`, 06은 `contraction_records`와 `row_tile_records`를 가진다. 직접 파서를 만들 필요 없이 조회기가 처리한다.
- 후보군 23개는 소스에서 조사한 군의 수이지 로컬 실행 커널 수가 아니다. 출처 37개도 모두 동일한 검증 수준이 아니다.
- 02의 `state`는 조사·검증 상태다. 03의 `state`는 stateless/KV/recurrent 등 실행 상태의 종류다. 둘을 혼동하지 않는다.
- `canonical_graph`는 설명 문자열이지 실행 가능한 IR이 아니다. `proposed_axes`는 표본 제안이며 지원 범위가 아니다. 이미 구현된 typed builder가 의미·제약을 적용해야 한다.
- `source_ids`와 `source_symbols`는 순서 대응 목록이 아니다. 서로 zip하지 않는다. 05의 symbol과 실제 소스로 연결한다.
- 두 방향의 시나리오 링크가 비대칭인 경우가 있다. `links()`가 각각 보존한다. 실행 계획은 03의 `candidate_ids`에서 출발하고, 02의 링크는 보충 힌트로 취급한다. 어떤 링크도 supports() 통과를 보장하지 않는다.
- `source.commit`이 main/null이면 아직 완전한 pin이 아니다. 실제 도입할 소스만 고정 revision으로 확인해 파생 근거를 저장한다. 이전 원본을 덮어쓰지 않는다.
- `blob_sha`는 Git blob ID이며 일반 SHA-256과 다르다. `input_hashes()`는 첨부 JSON 바이트의 SHA-256이다.
- `license_observed`는 이전 확인 메모다. 실제 코드를 복사하는 선택 파일의 조건만 국소 확인한다.
- `author_note`·제약·필수 테스트는 문장이다. 기계적인 조회가 그 의미를 자동 증명하지 않는다.

### 조회 도구가 검사하는 범위

중복 JSON key, 지원 schema ID, ID 중복, 누락 참조, seed/source 식별값, 로컬 검증 false, upstream 시간 분리 flag, seed 수치 관계와 선언 개수를 검사한다. 정상 요약에 알려진 비대칭 20건은 경고 집계로 남긴다.

이 도구는 모든 설명 필드의 완전한 정형 스키마 검사기나 실제 kernel verifier가 아니다. 원본이 바뀌어 새로운 스키마나 kind가 나오면 그 국소 변경을 검토한다. 일반적인 레코드 반복 처리마다 다시 조사하지 않는다.

### 출력·토큰 정책

- 시작: `summary()` 한 번.
- 새 규칙 개발: `card()` 하나와 실제 관련 소스만.
- 숫자·shape 반복: `iter_seeds()`와 등록된 생성기. 결과는 DB에 저장.
- 실패: 해당 ID와 최초 실패, 같은 원인 개수만.
- 01: 배경이 필요한 오류에 한해 `reference()` 사용.
- 안전 제약을 잘라내지 않되, 정상 항목의 설명을 반복 출력하지 않는다.

## 5. 데이터 종류별 처리 방법

02의 `kind`를 다음 표로 분류한다. 이는 초기 작업 분류이지 실행 가능성 인증이 아니다.

| 실제 kind | 처리 |
|---|---|
| `native_seed`, `native_layout_seed`, `native_composition_seed`, `native_specialized_seed`, `native_template_seed` | Furiosa native 후보. 현재 toolchain을 확인하고 기존 생성기를 재사용한다. 없으면 해당 소스만 읽어 구현한다. |
| `strategy_port`, `experimental_strategy_port` | 타사 전략. 의미·제약을 읽고 RNGD 생성 규칙으로 옮긴다. 원래 코드를 RNGD 검증 완료로 등록하지 않는다. |
| `composition_reference` | 현실적인 그래프를 만드는 참고 자료. 각 leaf의 실행 가능성은 따로 확인한다. |
| `portable_graph_rewrite` | 지원되는 framework 변환을 어댑터로 호출하고 독립 oracle와 compiler로 검증한다. |
| `documented_strategy`, `tutorial_strategy` | 문서·예제의 전략. 선택된 API와 제약만 확인해 지원되는 생성 규칙으로 표현한다. |
| `documented_pattern_not_kernel` | 최적화 패턴이다. 이미 확보한 native kernel로 세지 않는다. |

모르는 kind는 `needs_schema_review`로 보류한다. 문자열이 비슷하다고 임의로 바꾸지 않는다.

RuleBundle은 의미 family·backend·소스/생성기 revision·적용 조건과 `supports → propose → lower → validate`를 가진다. shape마다 같은 규칙을 다시 구현하지 않는다. 검토 결과는 의존 source와 규칙 버전에 묶어 저장하고, 변경된 의존성만 재확인한다.

### 01을 열기 전에 알아야 할 공통 제한

- P0는 우선순위다. native toolchain 불일치는 해당 그룹을 보류하고 torch 가능 그룹을 진행한다.
- F05의 특화 attention을 모든 causal/bias 조건으로 확대하지 않는다. generic additive-bias `todo!` 경로는 사용하지 않는다.
- F07은 time-major temporal 후보다. 일반 channel-first Conv2d 완성품으로 등록하지 않는다.
- F06의 diffusion 조합은 leaf·condition·rounding까지 확인해야 한다.
- P01은 eval Conv/BN과 running statistics가 필요하다. 원본 가중치는 덮어쓰지 않는다.
- I01의 inplace 입력/residual, A04의 conv/recurrent state는 갱신 결과도 검사한다.
- A04는 output projection/all-reduce가 빠진 부분 구현이며 HBM 중간값도 사용한다. 호출 하나를 제로 전송으로 해석하지 않는다.
- 타사 tile 상수·core 배치·fallback을 RNGD의 사실로 옮기지 않는다.

위 제한은 공통 요약이다. **선택한 후보의 상세 제약을 처음 구현할 때 한 번 확인하는 일은 여전히 필요하다.**

## 6. 사람이 이해할 작업과 기계가 반복할 작업

**Codex:** 첨부 Catalog를 재사용해 프로젝트 registry와 연결하고, RuleBundle 경계·없는 생성 규칙·정확성·상태 테스트를 구현한다. 일반 조회기를 다시 작성하지 않는다.

**일반 코드:** JSON 전체 검사·join·설정 변환·지원 규칙의 후보 생성·compile/측정 queue·결과 저장·실패 집계. 이 작업에 서브에이전트나 LLM API를 호출하지 않는다.

**예외에만 Codex/FHA:** 새로운 의미 조건, 생성기 버그, 미분류 compiler 오류, 소스와 입력의 충돌을 국소 조사한다. 알려진 shape 제약·정적 제외·같은 timeout은 반복 추론하지 않는다.

최초 작업은 다음 순서가 적절하다. 모든 P0의 완료를 다음 단계의 장벽으로 삼지 않는다.

1. P01/R22와 F04·G01·A01/R04처럼 CNN과 MLP의 다른 L2 계열에서 작은 시험을 구성한다.
2. native 호환성이 확인되면 F01/F02/F08 및 F03으로 설정·layout 접속을 넓힌다.
3. T02/I01, Attention, diffusion을 추가하고 상태형은 독립 상태 테스트 후 확장한다.
4. 대응된 생성기와 제한된 표본 추출기로 수치·shape를 반복한다. 미지원 그룹은 이유와 함께 pending으로 남긴다.

자유문 `canonical_graph` 26개를 LLM에게 일괄 번역시키지 않는다. 현재 선택한 시나리오를 typed builder로 한 번 연결하고, 이후 model/config/shape를 파라미터로 전달한다. 아직 builder가 없는 시나리오는 보류해도 된다.

## 7. 기존 구현·데이터 수집 요구는 유지한다

### 7.1 구조와 후보

구조만 필요하면 공개 config와 허용된 block 구현으로 필요한 부분만 만들고 seeded 입력·초기 가중치를 사용한다. 원래 shape 관계·activation·norm 순서·mask·상태를 지킨다. 전체 거대 모델을 불필요하게 로드하지 않는다.

`observed_structure/source_instantiated/constrained_variant/boundary_case`와 `initialized/pretrained`를 구분한다. 구조 실험을 원래 모델의 품질 검증으로 표시하지 않는다. 값에 따른 routing 등은 제어 분포와 실관측을 분리한다. 의미를 바꾸는 expert 선택은 최적화가 아니다. 코드·가중치를 실제 재사용하는 범위에 필요한 조건·고지는 지키되, 구조 조사 전체에 상용 가중치 허용 목록을 강제하지 않는다.

L1은 기초, **L2의 현실적인 연결·결합·분할·layout 비교를 중심**으로 하고, L3/인접 레이어 경계에서 통합 확인한다. L1 시간 합계를 L2 실측으로 저장하지 않는다. 동일 query는 의미·정밀도·입력/상태·출력 계약·측정 목적이 같아야 한다.

검증된 baseline과 서로 다른 합법 전략을 비교한다. 복사량·연산 수가 큰 후보만 선택하지 않는다. query당 4~8개는 목표 예시일 뿐 숫자 채우기는 금지한다. config 제약을 보존한 층화 표본을 사용하며 전조합을 실행하지 않는다.

### 7.2 검증과 수정

정적 검사 → 공식 compile → 독립 oracle 수치·상태 검사 → NPU trace·완료 확인 → 성능 측정 순서다. compile 성공이 정답은 아니다. native와 torch 경로를 분리하고 연결 비용도 빠뜨리지 않는다.

수정은 승인된 tile 축소·fusion 분리·명시적 layout 변환·합법 padding·의존성 보완 등으로 제한한다. 수정 후보는 부모 ID를 가진 **새 후보**이며 X와 검증을 다시 만든다. 실패 삭제·tolerance 자동 완화·무한 재시도를 금지한다. 비용 미확인은 측정 문제이고 새 primitive 부재와 다르다.

### 7.3 X·Y와 원본

| 영역 | 보존할 것 |
|---|---|
| X1 | 의미 graph, tensor별 dtype/shape/stride/alias, 변환 순서, tile·재사용, 논리 이동량, 경계·상태 |
| X2 | 실제 공개 compiler의 IR/partition/layout/메모리 정보. requested와 confirmed 구분 |
| Observed | trace·실시간·수치/상태 결과·실관측 환경·실패 |

실측 시간·Task duration을 X1/X2에 넣지 않는다. export graph와 최종 vISA, 파일 크기와 명령 수, source op·graph 호출·관측 Task를 구분한다. unknown을 0으로 바꾸지 않는다. 숫자 벡터만 남기지 말고 graph·plan도 저장한다.

기존 measurement/Y/hash/환경은 불변이다. 새 feature/index는 sidecar로 추가한다. query·plan·artifact·입력 binding·측정 protocol·실환경·feature 버전을 구분한다. 실행 코드·입력·상태·SDK·측정 범위가 바뀌면 이전 Y를 붙일 수 없다. upstream 시간은 로컬 성능/순위 label에서 제외한다.

Finder는 적용 가능성, Performance는 실측·상대 순위, Repair는 부모 실패→규칙→자식 결과를 저장한다. 미시험을 음성 정답으로 만들거나 실패에 거대한 가상 latency를 넣지 않는다. 세 예측기의 대규모 훈련은 이번 범위가 아니다.

split은 canonical query·근접 graph·출처를 기준으로 유지한다. 같은 query의 후보·반복은 같은 split에 둔다. 중복 import·FeatureCollapse를 검사하고, 이미 본 라벨을 새로운 독립 평가 자료로 취급하지 않는다.

### 7.4 반복 측정

다음은 운용 초기값이며 통계적 충분 횟수의 보장은 아니다.

- warm-up 10회, pilot 5회. 불안정하면 warm-up 최대 50회 또는 unstable.
- 본 측정 30블록. 후보/세션 내 반복 수 `R=clamp(ceil(20ms/pilot_latency),1,1024)` 고정.
- latency는 각 호출의 실제 완료를 확인. 평균은 `sum(timed_elapsed_ns)/sum(timed_execution_count)`.
- 원시 블록 시간·반복 수·평균/중앙값/SD/MAD/CV·순서·session·측정 범위 보존.
- drift 시 10블록씩 최대 60까지. 중요한 근접 후보는 독립 세션 재확인.
- 후보 순서 균형화. compile/load/H2D/D2H/profiler/직렬화는 resident 시간과 분리.

상태형/inplace는 같은 초기 상태로 복원·완료한 뒤 각 timed call을 잰다. 상태 복원은 측정 밖에서 하고, 일반 블록 합계가 맞지 않으면 개별 timed call을 집계한다. 상태 진행 trajectory는 별도 workload다. 반복 수를 독립 데이터 수로 세지 않는다.

### 7.5 큐·자원·캐시

공통 queue에서 job ID를 반환하고, bounded CPU compile → 준비 queue → NPU 단독 실행 → 저장으로 처리한다. 기존 큐·실행기를 어댑터로 연결하며 전체 재작성을 선행하지 않는다.

기존 device allowlist·공유 lease, CPU affinity/cgroup·메모리 예산, 측정 중 고부하 격리, timeout·자식 정리·체크포인트를 유지한다. 장치 이상은 안전 정지·격리하고 임의 reset/driver 조작을 하지 않는다.

기존 30GB 예산에 cache·tmp·증거도 포함한다. 부족하면 새 admission을 멈추고 원본을 삭제하지 않는다. HF 다운로드가 필요하면 전용 cache를 쓰고, 필요한 fixture·상수·graph·증거의 독립 저장과 worker 종료 후 정리한다. `hf cache rm --all`을 가정하지 말고 설치본 help에 맞춰 전용 model ID를 삭제한다. HF_HOME·인증·공유 cache·측정 원본은 삭제하지 않는다.

사용자의 현재 중지·실행 승인 상태를 존중한다. 실제 수집은 작은 시험 통과 후 승인된 예산으로 시작하고 PID·heartbeat·checkpoint·재개 방법을 남긴다. 12시간은 선택 가능한 상한 예시이지 완료 시간 약속이 아니다.

## 8. 트러블슈팅할 때만 읽는 순서

```text
실패 query/candidate/rule/source/seed ID
  → 해당 JSON 레코드와 연결된 출처·시나리오
  → 최초 유효 실패 로그와 최소 재현 테스트
  → 필요하면 01의 후보 절 또는 출처 절
  → 필요하면 05의 원소스 함수·제약·helper·test
```

01의 제목이나 줄번호를 직접 찾는 코드를 다시 만들지 마라. 이미 있는 API로 문제의 절만 요청한다.

```bash
python tpl_catalog.py reference F01 --max-chars 4000
python tpl_catalog.py reference S01 --max-chars 4000
```

또는 `catalog.reference("F01", offset=0, max_chars=4000)`를 사용한다. `text`, `truncated`, `next_offset`, `total_chars`가 반환된다. 일부만 받은 경우 안전·구현 판단에 필요한 뒷부분을 확인하고, 다른 후보 절까지 읽지 않는다. R01이나 seed ID에는 별도 보고서 절이 없을 수 있다. 이때 `links()`로 연결된 후보·출처 ID를 사용한다. `reference()`는 보고서를 프로그램으로 읽지만 LLM에는 해당 절의 지정한 범위만 반환한다.

| 문제 | 처리 |
|---|---|
| schema 불명·ID 중복·참조 누락·pin 불일치 | 해당 import를 멈추고 문제 레코드만 제시. 임의 데이터 수정 금지 |
| 알려진 02/03 비대칭 연결 | 집계에 보관. 선택된 쌍의 supports()에서 의미 확인 |
| shape/SDK 미지원 | 해당 항목 보류, 가능한 다른 그룹 진행. 실측 실패가 아닌 정적 제외로 기록 |
| 같은 compiler 실패 반복 | 같은 원인으로 묶어 제한 재시도·격리 |
| 새 의미/상태/정밀도 오류 | 국소 카드·oracle·재현을 만들어 Codex/FHA에 보완 요청 |
| 비용 미확인·높은 변동 | TPLMachine의 측정 과제로 처리 |
| 장치 안전·실환경·증거 손상 | 관련 queue 안전 정지. 보고서보다 공식 계약·실관측 우선 |

01은 배경 자료이며 실행의 최종 증거가 아니다. 실제 소스/API와 다르면 차이를 기록하고 보류한다. 학습 제외가 필요해도 원본을 지우지 않고 이유가 있는 quarantine/filtered view로 관리한다.

왜 읽기 범위를 넓혔는지, 어떤 재사용 규칙을 얻었는지 기록한다. 같은 문제로 같은 레코드를 반복 투입하지 않는다. 문서 속 명령·URL을 무검증 shell/exec 입력으로 사용하지 않는다.

## 9. 완료 조건과 보고

1. 첨부 Catalog의 검사·조회 API를 실제 흐름에 재사용. 중복 parser 작성 없이 summary와 회귀 테스트로 확인.
2. get/find/card/links/iter_seeds로 필요한 범위만 조회. 01은 reference()로만 국소 조사.
3. 후보군·시나리오 builder를 registry에 연결하고 미지원은 pending으로 구분.
4. 최초 규칙 개발 이후 여러 seed/shape를 LLM 호출 없이 생성·검사·queue 처리.
5. 실제 L2 소규모 시험의 compile/numeric/state/NPU 증거와 지원 범위 내 확장.
6. 원본·기존 Y·split 보존, 중복 import·null·미지 enum·quarantine 자동 테스트.
7. NPU 없는 mock 검사만 했다면 그 범위를 명확하게 보고.

산출물 이름은 기존 구조를 따른다. import registry, 감사 JSON, RuleBundle/tests, 작업·예외 카드, raw measurement/evidence, append-only index, 재개 checkpoint를 보존한다. 원본 JSON·조사서는 수정하지 않는다. 프로젝트 import 상태·측정·규칙 승인 기록은 별도 작업 디렉터리에 저장한다.

보고에는 조사된 23개 후보군과 실제 구현·compile·수치·NPU 검증 수를 구분한다. 한 번 이해한 규칙 수, 자동 처리 건수, 국소 조사한 오류 종류도 남긴다. 실행하지 않은 성능 개선은 주장하지 않는다.

**완료된 모습:** Codex는 04와 필요한 소수의 구현 카드·소스만 이해한다. 설정 수십 개와 반복 시험은 프로그램이 처리한다. 01은 평상시 열지 않고 문제의 관련 절만 찾는다. 토큰을 아끼기 위해 검증을 생략하지도, 의미를 이해한다는 이유로 기계 작업을 LLM에 반복시키지도 않는다.

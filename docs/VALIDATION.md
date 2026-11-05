# 실제 검증 결과 — 2026-11-05

## 수행한 것

| 항목 | 결과 |
|---|---|
| Python | 3.13.5에서 실행 |
| unittest | **56개 중 55개 통과, 1개 skip** |
| skip | Rust 실행 파일이 없어 native differential test를 실행하지 않음 |
| 무작위 DAG | 200개 DAG × source/critical 두 전략에 대해 capacity·dependency·결정성 검사 |
| CLI | validate/simulate/tune/fit/compare/inspect-schedule/fha-trials/fxbex-sidecar 종단간 호출 통과 |
| 수치 비교 | shape/dtype/tolerance·NaN·잘못된 출력 거부 검사 |
| 안전 경계 | unknown cost, malformed JSON, local capacity, alias lifetime, environment drift, 소스 덮어쓰기 거부 검사 |
| Python bytecode | `compileall` 통과 |
| 패키징 | setuptools로 순수 Python wheel 생성 |

최초 실행 환경의 Python site startup hook 때문에 일부 child interpreter가 시작 단계에서 지연됐습니다. 원인을 분리한 뒤 dependency-free 경로를 `python -S`로 실행했습니다. 종단간 테스트도 표준 라이브러리 전용임을 확인하도록 child command에 `-S`를 사용합니다. 이것은 시뮬레이터의 성능 결과나 실제 NPU 결과가 아닙니다.

원본 테스트 로그: [python-tests.txt](validation/python-tests.txt).

## 합성 예제에서 재현한 것

[원래 예측](validation/synthetic-prediction.json): 40 가상 ns.

[배치 탐색](validation/synthetic-search.json): 12개 설정/전략 조합, 8개 허용 조합, 2개 불법 배치(각각 두 전략 적용 전 거부). 같은 region의 offset을 바꿔 선택된 후보는 20 가상 ns. 입력 b=128, 출력 out_b=192.

[합성 ML 모델](validation/synthetic-calibration.json): 80개 합성 측정 group을 나누어 train/calibration/test. 독립 test 16개에서 analytic baseline MAPE 약 33.39%, 회귀 보정 MAPE 약 0.545%. 이 데이터는 의도적으로 간단한 잔차 함수를 갖도록 생성됐습니다. **실제 NPU 정확도나 새로운 모델 일반화 성능을 입증하지 않습니다.**

## 수행하지 않은 것

- Rust 컴파일, Rust 5개 단위 검사, Python/Rust 차등 테스트: 도구체인 부재로 미실행.
- GitHub Actions: 설정 파일만 작성. 아직 실행/통과 증거 없음.
- 실제 Furiosa SDK/컴파일러 실행: 해당 실행 환경 없음.
- 실제 RNGD NPU 추론·cycle 측정·정확도·성능 개선: 미실행.
- 실제 vendor schedule/vISA의 완전한 파싱/재작성: 미구현.
- FHA/FXBEX 소스 저장소 수정과 실운영 통합: 미수행. 인터페이스와 연동 계획만 제공.
- **원격 GitHub 커밋/푸시:** 이 대화의 GitHub 도구는 조회만 제공하므로 수행하지 못함. 저장소는 읽기로 확인했으며, 코드를 업로드했다고 주장하지 않음.

## 게시

압축을 푼 소스의 `scripts/publish.py --dry-run`은 파일 해시만 검사하며 네트워크나 원격 변경이 없습니다. 실제 게시 명령은 사용자의 인증된 로컬 환경에서 실행해야 합니다.

```bash
python3 scripts/publish.py
# SSH 인증을 사용하는 환경:
python3 scripts/publish.py --ssh
```

대상은 `smallstep-zzz/TPLMachine`에 고정돼 있습니다. 저장소가 비어 있을 때만 최초 main 커밋을 만들고 push합니다. 비어 있지 않으면 중단하며 force push하지 않습니다. 로컬 Git의 사용자 정보와 기존 인증을 사용하고 저장소 공개/비공개 설정을 바꾸지 않습니다. 소스가 수정돼 manifest와 다르면 자동 게시를 중단하므로, 수정본은 검토 후 일반 Git 절차로 게시하세요.

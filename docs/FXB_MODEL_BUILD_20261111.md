# 실제 모델 FXB 생성 재검증

## MiniLM

25번 서버에서 기존 캐시의 `sentence-transformers/all-MiniLM-L6-v2` 리비전 `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`을 사용했다. `66251c4` 생산자와 `f4025ef` fxbX 소비자 소스를 지정하니 사전 검사 차단점 3개가 사라졌다. `gather`에 필요한 `supports_frozen_buffer_guards` 기능이 이전 설치본에서 비활성 상태였다. 두 소비자의 패키지 버전 표기는 모두 `0.8.3`이었다.

| 항목 | 결과 |
|---|---|
| 입력 | `[1,16]` int32 토큰 ID와 마스크, BF16 인코더 |
| FXB | 1,955,179바이트, 고유 EDF 33개 |
| SHA256 | `d476ff4a79dd45d98ab558cb4db97758d312af2bdc497d5c7287dd1184457073` |
| 빌드 및 검증 | 506.52초, 그중 병렬 컴파일 500.22초 |
| 독립 프로세스 | 입력 변경과 재실행을 포함해 8회 CPU 기준 통과 |
| 실제 문장 | 두 문장 모두 `atol=0.03, rtol=0.02` 통과. CPU 기준 출력과 코사인 유사도 0.99994 이상 |
| NPU 증거 | 위 10회에서 매번 330개 단계 확인, CPU 폴백 0 |
| 준비 후 반복 실행 | 중앙값 13.92ms |

25번 서버의 `/root/fxbx_tclmachine_test/minilm-verified-66251c4-20261111/evidence/minilm.fxb`와 인접한 `minilm.fxb.verified/weights`를 `fxbx.GraphFXB`와 `SafeTensorWeights`에 전달한다. 검증 범위는 고정 길이 인코더의 토큰별 출력이다. 증거는 같은 `evidence` 디렉터리의 `summary.json`, `minilm.fxb.verified/replay.json`, `text-smoke/summary.json`에 있다.

5번에서도 수정한 캠페인 명령으로 같은 체크포인트의 FXB 생성과 CPU 수치 비교를 통과했다. `--consumer-source`가 실제 모듈 위치와 기능을 검증하고, 비영구 버퍼를 원래 이름으로 로더에 넘긴다. 기존 EDF 33개를 모두 재사용한 실행은 12.92초였다. `model.fxb`와 결과는 `/root/fxbx_tclmachine_test/lfm2-verified-66251c4-20261111/minilm-cli/minilm`에 있다. 공식 `fxb show`, `fxb inspect`와 NPU 단계 330개 확인을 통과했다.

5번의 새 `model.fxb`를 `/root/fxbx_tclmachine_test/minilm-native-qualification/minilm.fxb.verified/weights`의 저장 가중치와 함께 새 프로세스에서 다시 적재했다. 실제 문장 두 개가 CPU 수치 기준을 통과했고, 각 호출에서 NPU 단계 330개와 CPU 폴백 0개를 확인했다. 프로파일러의 span 시간 기록 경고 1건 이후에도 필요한 단계가 모두 기록됐다. 요약은 `minilm-cli/minilm/text-smoke/summary.json`에 있다.

```bash
cd /root/fxbx_tclmachine_test/lfm2-verified-66251c4-20261111
PYTHONPATH="$PWD/source" LIBRARIAN_PROVIDED_MODELS="$PWD/minilm-provided-models.json" \
  /root/TCLMachine_test/.venv/bin/python collector-matched-20261111.py run \
  --cases minilm --out minilm-cli-next --consumer-source /root/fxbX \
  --artifact-root /root/fxbx_tclmachine_test/minilm-native-qualification/artifacts
```

## LFM2 컴파일 수정

5번의 전체 LFM2 빌드는 830개 단계, 고유 커널 83개로 사전 검사를 통과했다. 첫 시도에서 워커가 `EDFExportError`를 반환할 때 역직렬화에 실패했다. 예외의 코드와 메시지를 보존하도록 수정했다.

남겨진 EDF 기록에서 BF16 `[1024] × [1,16,1024]` 곱셈의 DFG lowering 오류를 확인했다. 이 계약을 쓰는 노드가 33개였다. 전체 출력 형상을 가진 피연산자를 VE에서 먼저 읽고, FXB 입력 순서와 연산의 좌우 순서를 보존했다. 같은 형상의 BF16 곱셈·뺄셈과 FP32 덧셈을 5번에서 12회 실행해 비트 단위로 CPU와 일치했다. NPU Task 24개, CPU 폴백 0개를 확인했다. 전체 모델 재시험 기록은 `/root/fxbx_tclmachine_test/lfm2-verified-66251c4-20261111/repair-job`에 있다.

## 남은 차단점

- LFM2-350M과 Qwen3.5-0.8B는 같은 소비자로 `sin`·`cos` 사전 검사를 통과했다. LFM2는 2개에서 0개, Qwen3.5는 20개에서 `cumsum` 18개로 줄었다.
- SegFormer-B0의 공개 logits는 channels-last stride를 가진다. 레이아웃 정규화가 내부 복사로 이 출력 stride를 바꾸지 않도록 수정했다. DeiT와 ResNet-18에는 별도 Conv2d 경로가 필요하다.
- Whisper tiny는 300초 한도까지 BF16 Conv1d 두 개를 컴파일하고 있었다. 이전 빌드는 컴파일에 3,826.61초가 들었으며 생성된 FXB가 독립 수치 검증에서 실패했다. 완료된 EDF를 보존할 때에는 새 시도 디렉터리와 기존 `--artifact-root`를 함께 지정한다.

# 공간 crop→채널 행 패킹

조밀한 FP32 NCHW에 H slice→contiguous→W slice→contiguous→NHWC permute→contiguous→2D view가 이어지는 제한된 연산열을 하나의 공간 주소 gather로 생성한다. 입력 batch1, C2–16, 원소1Mi 이하, 양의 step1/2, 결과의 두 공간축 길이2 이상에 한정한다. dtype·표현 비트·결과 shape/stride 및 dense-value 계약은 유지한다. BF16·정수·다른 batch/채널·다른 연산열은 기존 경로를 유지한다.

## 같은 서버 비교

서버9/SDK2026.4.0의 [1,16,79,162]→[12320,16] 계약에서 동일한 두 NPU 상주 입력을 번갈아 사용하며 baseline/candidate 순서도 바꿔100회씩 측정했다. 기존 중앙값9.034958ms/p959.354804ms, 후보0.206650ms/p950.235651ms로 이 패킹 한 개의 중앙값은43.72배 개선됐다. 양쪽 공식NPU추적을 확인했고 후보의 random/IEEE/경계비트3건이 비트 일치했다. 전체 모델 FPS나 전처리/전송 포함 성능이 아니다.

## 공통 생성기 확인

별도19번에서 실제 모델의72개 패킹 계약을 공통 build_layout으로 생성했다. 후보 소스는 기존 공개 single-spatial-gather 프로토타입과 동일했다. 계약당3개 입력, 총216건의 출력 비트와 dense stride가 일치했고 공식 실행단계1/1·unknown0·CPU경로0이었다. 같은 프로세스에서 반복한 최초 두 검사 중 일부 SDK profiler 기록이 누락됐다. 그 기록은 보존하고, source/package SHA와 완전한 기존 증거가 일치한31개는 재사용하고 나머지41개는 새 SDK 프로세스로 분리했다. 수치 실패를 재시도로 덮지 않았다.

CPU 회귀859passed/3skipped와 FXB102passed를 확인했다. 첫 CPU 검사 환경에 pytest가 없어 import가 실패했으며, SDK를 바꾸지 않고 별도 test-deps에 설치한 뒤 실제 pytest 수집으로 완료했다. main8173ce7을 fetch했고 이 변경은 PR29의 spatial-repeat 부모 위에 있다.

## 모델 성능과 공개 조건

이전 전체 YOLO26n은0.98초/장으로40FPS 미달이다. 이 공통 패킹만으로 전체40FPS 달성을 주장하지 않는다. 후보를 통합한 전체 실행·원래 수치/추적·지연은 별도 확인하며, 단일 RNGD·640px·batch1 전체 경로40FPS 전에는 게시하지 않는다.

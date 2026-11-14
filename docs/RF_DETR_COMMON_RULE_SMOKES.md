# RF-DETR 공통 실행 규칙 소형 시험

기준 커밋: `ea47b18`. 모델 이름으로 분기하지 않으며, 전체 Nano·Seg Nano 빌드와 최종 박스·마스크 비교는 이번 범위에 포함하지 않았다.

| 수정군 | 적용 범위 | 확인 |
| --- | --- | --- |
| 레이아웃과 빈 슬라이스 | 공개 ABI의 stride와 별칭 경계를 유지하며 값 전용 소비자 입력을 패킹하고, 유효한 `cat`의 빈 슬라이스만 제거 | 소형 CPU 회귀 |
| FP32 합성곱 | batch 1 일반·depthwise, 큰 출력의 공간 타일과 halo, bias | 일반 3×3 NPU 최대 절대 오차 `5.72e-6`; depthwise·타일 경계는 CPU 규칙 시험, depthwise 소형 EDF는 40초 제한 도달 |
| rank 6 브로드캐스트 | 공통 singleton 축을 접고 결과 shape 복원 | NPU 최대 절대 오차 `1.19e-7` |
| 마스크 | 닫힌 비교·논리·`all`→`masked_fill` 구간을 수치형 내부 표현으로 처리. 개별 Boolean EDF 텐서는 미지원 | `gt → all → masked_fill` NPU 정확히 일치 |
| 위치/좌표 상수 | 닫힌 `meshgrid` 투영 및 `floor`·`div`·`pow` 주파수 표. 외부 버퍼는 기존 해시 검사 범위 유지 | 주파수 표로 나누는 NPU 예제 최대 절대 오차 `7.45e-9`; 격자 투영은 CPU 비교 |
| `sin`·`cos`·`exp` | sigmoid와 정적 산술로 증명된 FP32 범위 및 16 배수가 아닌 짧은 `exp` | NPU 삼각함수 최대 절대 오차 `4.77e-7`(NaN 포함), `exp` 정확히 일치 |
| Grid sampling·resize | FP32 bilinear zero padding, 고정 크기 bilinear, nearest identity·2배 확대·정수 다운샘플 | NPU grid와 nearest 정확히 일치. bilinear `1.19e-7`; 별도 단일 채널 경계/비유한 입력도 일치 |
| Proposal 선택 | `max → sorted topk → gather` 닫힌 시제품, 기본 경로 미연결 | 8행 NPU 정확히 일치(명시적 동점 정책 사용). `676×91/k=300` 소구간은 컴파일 55초 제한 도달 |
| Seg 헤드 | FP32 affine 행/채널 및 matmul 출력 축 분할, K는 보존 | 분리한 Seg 입력 모양의 CPU 비교, 전체 모델 미실행 |

5번 서버에서 통과한 소형 NPU 시험의 공식 Task trace와 CPU 폴백 0건을 확인했다. 로그: `/root/.cache/rf-common.TRvAiu/`. 관련 단위 테스트 130개 중 129개 통과, 1개 건너뜀. 분할 SDPA도 소형 CPU 비교를 통과했다.

비정수 nearest는 소형 컴파일 제한을 넘겨 허용하지 않는다. 실제 모델에서 stride 또는 별칭 계약이 다른 입력, 제안 선택의 동점 순서, 두 완성 패키지의 실행은 별도 확인이 필요하다.

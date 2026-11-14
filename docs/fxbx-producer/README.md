# FXB 생산 경로

FuryNo5가 모델 컴파일과 실행 연결을 준비하고, 완성한 아티팩트를 공개 fxbX 런타임이 읽습니다. `.fxbx`는 패키지 파일이며, 공식 형식을 사용하는 `.fxb`는 별도 경로로 생성합니다.

```bash
python -m pip install -e '.[fxb]'
python -m unittest discover -s tests/fxb_export
```

재생 및 텐서 검사는 CPU PyTorch가 필요합니다. NPU가 없는 환경의 가짜 SDK 테스트는 실제 추론 증거가 아닙니다.

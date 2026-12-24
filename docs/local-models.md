# Ollama 로컬 모델

이 PC의 Ollama에 받아 둔 모델 가운데 새로 추가한 것과 측정 결과를 적습니다. 하네스가 업무별로 쓰는 태그는 [설치 안내](setup.md#ollama)에 있습니다. 아래 모델은 받아 두기만 했고 하네스 작업에는 아직 연결하지 않았습니다.

## 2026-12 추가

| 모델 | 크기 | 비고 |
|---|---:|---|
| `hf.co/tencent/Hy-MT3-7B-GGUF:Q4_K_M` | 5.1GB | 번역 전용 |
| `hf.co/tencent/Hy-MT3-30B-A3B-GGUF:Q4_K_M` | 19GB | 번역 전용 |
| `gemma4:31b-it-qat` | 18GB | |
| `batiai/qwen4-35b:iq3` | 25GB | IQ3_XXS 양자화, 글만 입력 |

Qwen4 35B 원본은 37GB라 RAM 32GB + VRAM 8GB PC에 무리여서 양자화판을 받았습니다. 사진 입력이 되는 unsloth 판은 파일이 둘로 나뉘어 있어 Ollama pull이 거절했습니다.

### 외국어→한국어 번역 비교

별도 로컬 앱에서 33문항을 번역시켜 블라인드로 채점했습니다. 점수는 5점 만점입니다.

| 모델 | 영·일·중 | 그 밖 언어 | 뜻 오류 |
|---|---:|---:|---:|
| Hy-MT3-30B | 4.56 | 3.88 | 9 |
| `gemma4:latest` | 3.78 | 3.54 | 17 |
| Qwen4 35B iq3 | 3.67 | 3.04 | 20 |

Qwen4 35B iq3의 속도는 약 40토큰/초였고 CPU 76%, GPU 24%로 나뉘어 실행됐습니다. 적재 11번 중 4번은 llama-server CUDA 오류(`0xc0000409`)로 실패했습니다.

### 하네스 적용 상태

하네스 번역 작업의 기본 모델은 아직 `gemma4:latest`입니다. 남은 일은 이슈에서 다룹니다.

- [#47](https://github.com/youngdaragon/local-ai-harness/issues/47): Hy-MT3 도입 검토
- [#48](https://github.com/youngdaragon/local-ai-harness/issues/48): 번역 답 검사의 빈틈
- [#49](https://github.com/youngdaragon/local-ai-harness/issues/49): Ollama 러너 비정상 종료

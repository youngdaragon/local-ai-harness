# Laya 0.6.0 최신화와 이미지·소리 판정 보고서

2026-12-16, Windows 11 CPU(16 스레드), Orca 에이전트 측정.

## 바뀐 것

- 고정 버전: `laya==0.5.3` → `laya[vision,audio]==0.6.0`(PyPI 최신). 설치는 `.runs/laya`(또는 `HARNESS_LAYA_ROOT`)에만 합니다. Windows PyPI의 torch 2.15.0은 `+cpu`판이라 별도 색인 없이 CPU판이 설치됩니다. 설치 278초(pip 캐시 일부 사용), 설치 폴더 987 MB.
- 하네스가 쓰는 API(`Router(device="cpu")`, `predict(state, questions, model="english")`, `preload(["english"])`, `answers.worker.choice`·`answer_confidence`, `HF_HOME`·`HF_HUB_OFFLINE`)는 0.6.0에서 그대로입니다. 0.6.0의 새 규칙(도구 호출·모델 라우팅·AI-ops 질문을 vega로 보냄)은 명시한 `model=`보다 뒤에 적용되므로 워커 배정은 계속 영어 인코더에서 판정합니다. 같은 9개 배정 묶음(로그 1, 업무 4종 × 수정 유무)을 0.5.3과 0.6.0에 보내 선택과 신뢰도가 소수 넷째 자리까지 모두 같았습니다(호출당 약 4초, 둘 다 같음).
- 새 진입점: `python harness.py judge-media --image|--audio FILE --question Q --option 이름=설명 ...`, Python `local_ai_harness.api.judge_media(...)`. Laya 답(`choice`, `answer_confidence`, `calibrated`, `route`, `route_reason`, `prediction_set`, `abstain`, 소리면 `transcript`)을 그대로 돌려주고 0.65 문턱을 적용하지 않습니다. 판정은 300초 한도의 별도 프로세스에서 오프라인(`HF_HUB_OFFLINE=1`)으로 합니다.
- `python route_laya.py --preload-media`: vega 판정기와, 처음 쓸 때에야 받는 시각·받아쓰기 모델까지 받습니다(작은 빈 이미지와 무음 소리로 한 번씩 판정). 74초, 받은 용량은 아래와 같습니다.

| 모델 | 용도 | 용량 |
|---|---|---|
| `convaiinnovations/laya` | 워커 배정(영어 인코더, `--preload`) | 808 MB |
| `Qwen/Qwen3.5-0.8B` | vega 읽기 모델(글·이미지) | 1.7 GB |
| `distil-whisper/distil-small.en` | 소리 받아쓰기 | 321 MB |
| `nandakishorm/vega-U` | vega 판정 머리 | 63 MB |

## 실측

시험 입력의 내용(이미지 글귀·장면, 음성 대본, 질문·선택지·정답)은 Codex(`gpt-6.2-sol`)가 만들었습니다. 이미지는 Pillow로 그리고, 음성은 Windows 내장 음성 합성(SAPI, 16 kHz 모노)으로 로컬에서 만들었습니다. 무음은 3초 0값 WAV입니다. 시간은 판정기를 한 번 읽어 둔 프로세스에서 잰 호출당 시간입니다. 새 프로세스에서 부르는 CLI 한 번은 이미지 9.6초, 소리 14.8초였고 답은 같았습니다. `calibrated`는 16건 모두 `false`였습니다.

| 입력 | 질문 | 정답 | Laya 답 | 신뢰도 | route | 초 |
|---|---|---|---|---|---|---|
| 영수증(가로 글) | 글 방향 | horizontal | horizontal | 0.750 | auto | 4.1 |
| 경고 표지(가로 글) | 글 방향 | horizontal | horizontal | 0.744 | auto | 1.6 |
| STOP(세로 글) | 글 방향 | vertical | **horizontal** | 0.608 | review | 1.6 |
| 언덕 그림(글 없음) | 글 방향 | none | **horizontal** | 0.671 | **auto** | 1.5 |
| 영수증 | 내용 종류 | receipt | receipt | 1.000 | auto | 1.6 |
| 경고 표지 | 내용 종류 | sign | **scene** | 0.567 | review(abstain) | 1.8 |
| STOP | 내용 종류 | sign | **scene** | 0.524 | review(abstain) | 1.6 |
| 언덕 그림 | 내용 종류 | scene | scene | 0.741 | auto | 1.5 |
| 환불 요청 말소리 | 원하는 것 | refund | **restore_service** | 0.715 | **auto** | 9.0 |
| 회의 변경 말소리 | 원하는 것 | reschedule | reschedule | 0.981 | auto | 8.9 |
| 서버 장애 말소리 | 원하는 것 | restore_service | restore_service | 0.653 | auto | 9.1 |
| 무음 | 원하는 것 | nothing_said | **refund** | 0.429 | review(abstain) | 11.3 |
| 환불 요청 | 급한가 | no | no | 0.526 | review(abstain) | 8.6 |
| 회의 변경 | 급한가 | no | no | 0.571 | review(abstain) | 8.7 |
| 서버 장애 | 급한가 | yes | yes | 0.773 | auto | 8.9 |
| 무음 | 급한가 | no | **yes** | 0.504 | review(abstain) | 11.7 |

- 이미지 4/8, 소리 5/8 정답. `route: auto`로 나온 9건 중 7건이 정답이고, 틀린 2건(글 없는 그림을 가로 글로, 환불 요청을 서버 복구로)은 신뢰도 0.67·0.72로 0.65를 넘었습니다. 보정되지 않은 신뢰도에 워커 배정 문턱을 쓰면 안 되는 이유입니다.
- 받아쓰기는 합성 음성에서 많이 틀렸습니다. 환불 요청은 "Could I get a written report on a notebook? ... There is knowledge.", 서버 장애는 "To check out, we support each town, ... Please risk to it immediately."로 받아 적었습니다. 무음은 마침표만 이어진 글이 되었고 `abstain`이 참이었습니다. 소리 답의 `modality`는 `audio`로 나오며, 글 경로를 탄 근거는 `transcript`입니다.

### 참고: OCR 측정 이미지의 가로·세로·섞임

OCR 측정 이미지(합성 86장, 실제 21장, 일본어·한국어·중국어·영어)에 "How is the text on this page laid out?"를 가로(h)/세로(v)/섞임(mixed)으로 물었습니다. 정식 비교가 아닌 곁들임 측정입니다.

| 묶음 | 장 | 정답 | 세로 정답 수 | review |
|---|---|---|---|---|
| 합성 | 86 | 22 (가로 29장 중 22, 섞임 0/12) | 0/45 | 85 |
| 실제 | 17(정답 있음) | 0 | 0/17 | 21/21 |

Laya는 세로쓰기를 한 번도 세로로 답하지 않았고 대부분 가로로 답했습니다. 대신 107장 중 106장을 `review`로 보내, 확신하지 못한다는 신호는 맞게 냈습니다. 호출당 합성 3.3초, 실제 4.9초.

## 한계

- 이미지·소리 판정은 보정되지 않았습니다. 이 측정에서도 `auto`가 틀린 경우가 있었습니다. 결과를 자동 결정에 쓰려면 소유자의 데이터로 Laya `fit`/`calibrate`를 먼저 해야 하며, 이번 작업 범위 밖입니다.
- 세로쓰기 판별은 사실상 되지 않습니다. 글 방향 판별에는 OCR 쪽 측정 결과를 쓰는 편이 낫습니다.
- 받아쓰기 모델은 영어 전용(`distil-small.en`)입니다. 한국어 말소리는 받아쓰기부터 맞지 않을 것으로 보이나 측정하지 않았습니다.
- 각 호출이 새 프로세스에서 판정기를 읽습니다(이미지 약 10초, 소리 약 15초). 여러 장을 연속 판정하는 일괄 진입점은 만들지 않았습니다.
- vegaml은 16 스레드로 돌면서 "한 스레드가 4.9배 빨랐다"는 안내를 냅니다. 스레드 수는 조정하지 않았습니다.
- 표본이 작습니다(이미지 4장·소리 4개, 질문 각 2개). 정확도를 일반화할 수 없습니다.

## 가장 어려웠던 것

판정기가 준비되었는데도 첫 CLI 호출이 `laya_unavailable`로 끝났습니다. vegaml이 스레드 안내 문장을 표준 출력에 찍어, 하네스가 자식 프로세스의 표준 출력을 JSON으로 읽지 못했습니다. 판정과 준비 단계 동안 표준 출력을 표준 오류로 돌리고, 같은 안내를 찍는 가짜 Laya로 시험을 추가했습니다. 또 vegaml은 시각 부분과 받아쓰기 모델을 첫 이미지·소리 판정 때 읽으므로(`decide_image`, `Transcriber`), `preload(["vega"])`만 하면 그 모델들을 받을 기회 없이 오프라인 실행으로 넘어갑니다. 준비 단계에서 빈 이미지와 무음으로 한 번씩 판정하게 했고, 그 뒤 오프라인 CLI 호출이 성공했습니다.

# 로컬 AI 하네스

처음이라면 [설치 안내](docs/setup.md)에서 사용할 실행 경로를 골라 시작하세요.

본인의 Orca 봇 채팅에 파일과 목표를 주면 로컬 도구가 처리하고 근거를 돌려줍니다. 규칙이나 파서로 답을 구할 수 있으면 거기서 끝내고, 해석이나 생성이 필요한 작업은 로컬 Ollama 모델에 맡깁니다.

## 채팅에서 사용하기

[홈 스킬 설치](docs/usage.md#orca-봇-홈-채팅) 후 본인의 Orca 봇에서 새 채팅을 열고 파일이나 폴더를 첨부하고 요청하세요. 예를 들어 주문표와 입금표를 주고 “주문별 차액과 연결되지 않은 입금을 찾아줘”라고 하면 차액과 원본 행을 함께 받습니다.

| 입력 | 할 수 있는 작업 |
|---|---|
| CSV·XLSX | 주문·입금 대조, 고객 중복 확인, 금액 보고서 작성 |
| 로그·소스 폴더·설정 파일 | 요청의 종료 사유 확인, 코드 검색, 설정 변경 영향 조사 |
| 팀 규칙·요청문, 전사문·음성 | 담당 팀 배정, 회의록 작성 |
| 텍스트·문서·이미지 | 번역, 문서 요약·편집, 이미지 질의응답, 명세로 Python 코드 생성 |

[소라 아트마켓 합성 샘플과 요청문](examples/sora-art-market/요청문.md) · [기능별 검증 결과](docs/sora-art-market-verification.md)

## 터미널에서 시작하기

저장소 루트에서 Python 3.11로 실행합니다. 아래 합성 평가에는 추가 설치가 필요 없습니다.

```sh
python harness.py eval
python harness.py --help
```

로그 한 건을 확인하려면 `python harness.py run --request-id ID --log FILE`을 실행하세요. 결과는 JSON으로 반환합니다. 종료 코드 `0`은 완료, `2`는 검토 필요, `1`은 오류입니다. 실행 기록과 입력 원문은 기본적으로 `.runs/`에 저장됩니다.

저장소에서 연 OpenCode는 [권한 기본값](docs/usage.md#opencode-권한-기본값)으로 저장소 밖 접근·편집·임의 셸을 거부합니다(앱 수준 경계, OS 경계 아님). Copilot CLI와 Grok Build는 [저장소 훅](docs/usage.md#copilot-cligrok-buildantigravity-권한)으로 같은 기본값을 적용합니다(폴더 신뢰 필요). Antigravity는 권한을 통제할 수 없습니다.

[업무별 실행 예시와 선택 기능 설정](docs/usage.md) · [문서 작업의 핸드오프와 회신 형식](docs/dispatch-plan.md#문서-작업-인계와-회신)

[새로 추가한 Ollama 로컬 모델과 번역 비교](docs/local-models.md)

## Python에서 호출하기

저장소를 Python 모듈 검색 경로에 두고 `local_ai_harness.api`에서 `analyze_log`, `run_workload`, `dispatch`, `judge_media`를 가져옵니다. [Python API 사용법](docs/python-api.md)에서 실행 예와 결과 형식을 확인할 수 있습니다.

## 코드 읽기

루트의 [`harness.py`](harness.py)에서 시작하세요. 명령 등록은 [`cli.py`](local_ai_harness/cli.py), 로그 판정은 [`log_analysis.py`](local_ai_harness/log_analysis.py)에 있습니다. 작업 배정과 재개는 [`dispatch/`](local_ai_harness/dispatch/), 입력 처리와 업무 규칙은 [`tasks/`](local_ai_harness/tasks/), 모델 연결과 외부 검수는 [`providers/`](local_ai_harness/providers/)에서 확인할 수 있습니다. 예제와 실험은 [`examples/`](examples/)에 있습니다.

[테스트](tests/)는 저장소 루트에서 `python -m unittest discover -s tests`로 실행합니다.
추후에 다양한 기능들을 편하게 제공하는 UI도 넣을 예정.
이 프로젝트는 [MIT 라이선스](LICENSE)를 따릅니다.

c

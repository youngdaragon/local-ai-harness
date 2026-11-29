# 로컬 AI 하네스

cuteclaw가 전달한 요청 ID로 로그의 종료 기록을 찾아 최종 결과와 근거 줄을 JSON으로 반환합니다. 입력은 UTF-8이며 기본 형식은 `키=값`, JSON Lines는 `--format jsonl`로 선택합니다.

## 시작

저장소 루트에서 Python 3.11로 실행합니다. 기본 실행과 합성 평가는 표준 라이브러리만 사용합니다.

```powershell
New-Item -ItemType Directory -Force .runs | Out-Null
'req=demo-1 event=request_end outcome=failed error=RATE_LIMITED' | Set-Content -Encoding ascii .runs/demo.log
python harness.py run --request-id demo-1 --log .runs/demo.log
python harness.py eval
```

예제는 `RATE_LIMITED`와 근거 줄 `[1]`을 반환합니다. `eval`은 [합성 입력과 답안](fixtures/)을 대조합니다. `run`의 종료 코드 `0`은 판정 완료, `2`는 검토 필요, `1`은 입력 또는 기록 오류입니다. 기본 기록 경로인 `.runs/`에는 입력 원문과 보고서가 저장됩니다.

## 선택 기능

- 중첩 JSONL 결과의 검수에는 로컬 Ollama를 사용할 수 있습니다. `dispatch`는 독립 워커를 실행하고 최종 검수 상태를 저장합니다. [디스패치 설계](docs/dispatch-plan.md)
- 무료 검수 어댑터 설정은 `provider`(`antigravity`, `grok`, `copilot`, `opencode` 중 하나)와 `argv`(실행 파일의 절대 경로로 시작하는 인자 배열, Windows에서는 `.exe`) 두 키로 구성합니다. `run --free-config`에는 설정 객체 하나를, `dispatch --reviewers`에는 공급자마다 설정 객체 하나를 우선순위 순으로 담은 JSON 배열을 지정합니다.
- Laya 워커 선택을 사용하려면 `python -m pip install --target .runs/laya laya==0.5.3`으로 설치하고 `python route_laya.py --preload`로 체크포인트를 준비합니다.
- Jev 라우팅은 기본으로 꺼져 있습니다. `dispatch --use-jev`를 지정하면 Laya의 저신뢰 작업에 대해 외부 OpenCode 모델에 완료 기준과 근거 요약을 보내 경로 선택을 요청합니다.

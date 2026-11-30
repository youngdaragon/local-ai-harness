# 로컬 AI 하네스

cuteclaw가 전달한 요청 ID로 로그의 종료 기록을 찾아 최종 결과와 근거 줄을 JSON으로 반환합니다. 입력은 UTF-8이며 기본 형식은 `키=값`, JSON Lines는 `--format jsonl`로 선택합니다.

로컬 Ollama로 다국어 번역, 이미지 질의응답, Python 코드 생성, 문서 요약·문장 편집도 실행할 수 있습니다.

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
- 모델을 호출하려면 `python -m pip install --target .runs/laya laya==0.5.3` 후 `python route_laya.py --preload`로 영어 체크포인트를 준비합니다. 공유 설치의 경우 `HARNESS_LAYA_ROOT`를 `laya/`와 `laya-cache/`가 있는 디렉터리로 지정합니다. 실행 중에는 오프라인으로 읽습니다.
- 생성·검수·명시적으로 사용한 외부 어댑터는 Laya의 `Router.predict`를 호출한 후 기존 전송기를 실행합니다. 후보와 신뢰도 0.65 이상이 일치하면 `laya`, 유효한 보류 또는 저신뢰 결과에 기존 평가 모델을 사용하면 `evaluated_fallback`입니다. Laya를 불러오지 못하면 호출을 중단합니다. `.runs/gateway/`에 호출별 JSONL로 역할·모델·결정·백엔드 시작/반환을 기록합니다. 반환 후 업무별 결과 검사가 이어집니다. `HARNESS_GATEWAY_TRACES`로 경로를 바꿀 수 있습니다.
- Jev 라우팅은 기본으로 꺼져 있습니다. `dispatch --use-jev`를 지정하면 Laya의 저신뢰 작업에 대해 외부 OpenCode 모델에 완료 기준과 근거 요약을 보내 경로 선택을 요청합니다.

## 일상 업무 CLI

파일을 받아 JSON을 표준 출력으로 반환합니다. 텍스트 입력은 UTF-8입니다. 종료 코드 0은 결과, 2는 근거 부족·판단 보류, 1은 입력·도구 오류입니다. 각 결과의 `model_calls`는 Ollama 생성 시도 횟수입니다.

| 명령 예 | 입력과 결과 |
|---|---|
| `python harness.py reconcile --orders orders.csv --payments payments.csv` | 두 CSV의 `id,won`으로 입금을 합산해 차액(입금−주문)을 표시합니다. 미배정 행은 `memo`의 주문번호와 선택적 `--note 정정메모.txt`를 사용합니다. |
| `python harness.py impact --root . --config settings.json --key cache.ttl --new 45` | 점으로 구분한 JSON 키와 새 JSON 값의 형식을 확인하고 영향을 받는 파일·행을 찾습니다. |
| `python harness.py dedup --input customers.csv` | `id,name`으로 이름을 정규화합니다. 같은 ID의 충돌은 `--note`로 상호 변경 메모를 지정할 수 있습니다. |
| `python harness.py search --root src --term "max_items" --glob "*.py"` | 고정 문자열이 있는 행과 내용을 반환합니다. 검색·영향 검토에서 직접 일치가 없으면 반복 가능한 `--related 검색어`로 후보 근거를 찾을 수 있습니다. |
| `python harness.py assign --rules teams.json --text "배송 주소 변경"` | JSON 규칙 예시는 `{"물류팀":["배송 주소"],"구매팀":["발주"]}`입니다. 일치하는 팀을 모두 반환하고 새 표현은 근거 인용을 요구합니다. |
| `python harness.py report --input amounts.csv --period 2026-11 --reason 정산` | `won` 열의 건수·합계·사유를 담은 Markdown을 JSON의 `result`에 반환합니다. 사유 판단은 `--note`와 반복 가능한 `--reason-code`로 요청합니다. |
| `python harness.py minutes --audio meeting.wav --language ko` | 16 kHz 모노 PCM16 WAV(최대 10분)를 전사하고 결정·행동·담당·기한을 추출합니다. `--transcribe-only`는 전사만, `--transcript notes.txt`는 기존 전사문을 사용합니다. |

검색·영향 검토에는 PATH의 ripgrep, 음성에는 whisper.cpp의 `whisper-cli`(또는 `WHISPER_CLI` 경로)와 `WHISPER_MODEL`이 가리키는 GGML 가중치가 필요합니다. CSV 금액은 단일 통화 원 단위 정수입니다. 판단이 남으면 짧은 근거만 로컬 `qwen3.5:4b`에 2,048 컨텍스트로 전달합니다. 배정 결과는 팀 목록이며 모델이 개입하면 원문 인용을 `evidence`에 담습니다. 배정·사유 선택에서는 인용문과 선택된 규칙의 어휘가 연결되어야 합니다. `--reason-code "cancel=승인 취소"`처럼 사용자 용어를 지정할 수 있습니다. 원자료 부족·입력 한도 초과는 보류합니다. 모델이 인용한 전사문에도 음성 인식 오류가 있을 수 있습니다.

### cuteclaw 홈 채팅에서 주문·입금 대조

로컬 main의 [홈 스킬](skills/order-payment-reconciliation/SKILL.md)을 한 번 설치한 후 새 cuteclaw 채팅을 엽니다. PowerShell에서 실행합니다.

```powershell
$skillDir = Join-Path $env:USERPROFILE '.orca/bots/cuteclaw/skills/order-payment-reconciliation'
New-Item -ItemType Directory -Force $skillDir | Out-Null
Copy-Item -LiteralPath 'C:/DEV/local-ai-harness/skills/order-payment-reconciliation/SKILL.md' -Destination $skillDir
```

CSV·XLSX를 첨부하고 어떤 파일 또는 시트가 주문과 입금인지 알려 주세요. 예를 들어 “첫 파일 Orders 시트에 청구한 금액과 두 번째 파일에서 받은 금액이 어디서 어긋나는지 알려줘”라고 요청할 수 있습니다. 봇은 `reconcile --details`로 두 입력을 병렬 검증한 후 주문별 차액, 배정 근거, 미배정 금액과 오류를 한 답에 담습니다.

### Excel 통합문서 입력

`reconcile`, `dedup`, `report`는 `.xlsx`를 로컬에서 읽으며 원본 파일을 수정하지 않습니다. XLSX를 사용하는 경우에만 `openpyxl`을 설치합니다.

```powershell
python -m pip install "openpyxl>=3.1,<4"
python harness.py reconcile --orders ledger.xlsx --orders-sheet "주문" --payments ledger.xlsx --payments-sheet "입금"
python harness.py dedup --input customers.xlsx --sheet "고객"
python harness.py report --input amounts.xlsx --period 2026-11 --reason 정산
```

워크시트가 하나면 시트 옵션을 생략할 수 있습니다. 여러 워크시트가 있으면 정확한 이름을 지정합니다. 주문과 입금은 같은 파일에 둘 수 있고, CSV와 XLSX를 섞어서 지정할 수도 있습니다.

첫 행에 위 표와 동일한 열 이름을 사용합니다. 빈 행은 건너뛰고, 머리글이 빈 열에는 값도 비어 있어야 합니다. `id`, `name`, `memo`는 텍스트 셀을 사용하세요. 예를 들어 `0012`는 숫자에 표시 형식을 적용하는 대신 텍스트로 저장해야 합니다. `won`은 화면의 표시 형식과 관계없이 저장된 원 단위 정수(숫자 셀은 15자리까지) 또는 정수 텍스트를 읽습니다. 값이 있는 행에 금액이 비어 있거나, 사용하는 셀이 수식·셀 오류·병합을 포함하면 입력 오류를 반환합니다. 빈 입금 ID는 CSV와 동일하게 `memo`에서 찾습니다. 통합문서는 압축 상태 1 MiB, 압축 해제 기준 16 MiB까지이며, 읽을 시트의 행과 열을 곱한 크기는 최대 100,000셀입니다.

## 도서관 단일 함수 생성 예제

`Library.apply()`는 예약, 반납, 전역 이벤트 중복·충돌 처리를 담당합니다. `Library.snapshot()`과 `Library(snapshot)`은 JSON으로 교환할 수 있는 독립 복사본을 사용합니다. 대출만 기존 로컬 codegen에서 `borrow(record, member)`를 한 번 생성해 연결합니다.

Python 3.11, 로컬 Ollama의 `ornith-1.5:9b`, Laya와 Docker를 준비합니다. 기본 예제는 저장소의 대출·예약 시나리오 두 건을 사용합니다. 기존 실험을 재현할 때만 `--suite`로 종전 동결 자료를 지정합니다. 후보는 네트워크가 차단된 읽기 전용 Docker에서 채점합니다. 모든 테스트를 통과한 경우에만 `active.json`을 교체합니다. 런타임의 모델 검수 호출 수는 0회입니다.

```powershell
docker pull python@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34
python -m examples.library generate
python -m examples.library negative-control
```

`generate`는 승인 시 `0`, 후보가 거절되면 `2`, 입력 오류 시 `1`을 반환합니다. `negative-control`의 `0`은 일부 테스트가 실제 동작 차이를 검출해 후보를 거절했다는 뜻입니다. 실행할 때마다 새 보고서가 `.runs/library-single-function/` 아래에 생깁니다. 보고서는 첫 시도의 케이스별 원점수, 토큰 수, 호출 수와 소요 시간을 기록합니다.

활성 후보가 있을 때 다음처럼 대출을 적용할 수 있습니다. 반환된 `snapshot`을 다음 입력의 `snapshot` 필드로 전달하면 새 컨테이너에서 상태를 이어갑니다. 서로 독립된 실행은 하위 명령 앞에 `--runs`로 별도 디렉터리를 지정합니다.

```powershell
'{"events":[["evt-1","reserve","book-1","member-1"],["evt-2","borrow","book-1","member-1"]]}' | Set-Content -Encoding ascii .runs/library-input.json
python -m examples.library apply --input .runs/library-input.json
```

## 번역, 이미지 분석, Python 생성, 문서 편집

Ollama를 실행하고 작업과 검수 모델을 설치합니다. 번역과 문서는 `gemma4:latest`와 `gemma4:26b-a4b-it-qat`, 이미지는 `bonsai-2:27b`와 `gemma4:12b`, Python은 `ornith-1.5:9b`와 `gemma4:26b-a4b-it-qat`를 사용합니다. 설치된 태그가 평가에 사용한 다이제스트와 일치해야 합니다.

```powershell
python harness.py dispatch --job .runs/translation.json --task translate --input notice.txt --source-language Korean --target-language English
python harness.py dispatch --job .runs/vision.json --task vision --input screenshot.png --prompt "Read the ticket ID and give its box as [left, top, right, bottom] normalized to 0-1000 across the original image."
python harness.py dispatch --job .runs/python.json --task codegen --input spec.txt
python harness.py dispatch --job .runs/document.json --task document --input minutes.md --prompt "Summarize the key decisions."
```

텍스트 입력과 문서에서 추출한 텍스트는 UTF-8 2 KiB, 이미지는 PNG 또는 JPEG 512 KiB까지 받습니다. 이미지의 픽셀 좌표가 필요하면 원본 가로·세로 크기와 좌표 순서를 질문에 명시합니다.

문서는 TXT와 Markdown을 바로 읽습니다. 텍스트 PDF와 본문·단순 표가 담긴 DOCX는 `python -m pip install "pypdf>=6,<7" "python-docx>=1.2,<2"`로 로컬 파서를 설치한 뒤 사용합니다. PDF/DOCX 파일은 최대 1 MiB이며 PDF는 16쪽까지 읽습니다. PDF의 스캔·그래픽·링크 주석·빈 페이지나 DOCX의 각주·병합 표처럼 일부 내용을 빠뜨릴 수 있는 구조를 감지하면 오류를 반환합니다.

작업 파일에 입력과 검수 이력을 저장하고 `worker.artifact.result`에 결과를 반환합니다. 종료 코드 `0`은 독립 로컬 모델 승인, `2`는 검수 보류, `1`은 요청 또는 저장 오류입니다. 로컬 검수가 일시적으로 실패한 작업은 `dispatch --job .runs/python.json --resume --retry-unavailable`로 검수를 한 번 다시 시도할 수 있습니다. 코드 생성은 Python 3.11에서 문법을 확인하고 소스 문자열을 반환합니다. 네 업무의 생성과 검수는 로컬 Ollama에서 이뤄집니다.

# 상세 사용법

## 선택 기능

- 중첩 JSONL 결과의 검수에는 로컬 Ollama를 사용할 수 있습니다. `dispatch`는 독립 워커를 실행하고 최종 검수 상태를 저장합니다. [디스패치 설계](dispatch-plan.md)
- 문서 작업은 원문에서 필수 날짜와 금액을 대조하고 작업 ID, 승인 상태, 근거 행과 미확인 항목을 회신합니다. [문서 작업 인계와 회신](dispatch-plan.md#문서-작업-인계와-회신)
- 무료 검수 어댑터 설정은 `provider`(`antigravity`, `grok`, `copilot`, `opencode` 중 하나)와 `argv`(실행 파일의 절대 경로로 시작하는 인자 배열, Windows에서는 `.exe`) 두 키로 구성합니다. `run --free-config`에는 설정 객체 하나를, `dispatch --reviewers`에는 공급자마다 설정 객체 하나를 우선순위 순으로 담은 JSON 배열을 지정합니다. 하네스는 동봉 OpenCode 어댑터만 실행합니다. `provider`가 `opencode`이고 `argv`가 `[python 경로, 저장소의 review_opencode.py, opencode 실행 파일]`(마지막에 `--console` 선택)일 때만 하네스 자신의 Python으로 동봉 파일을 실행하며, 첫 항목의 Python은 쓰지 않습니다. 그 밖의 설정(복사본·링크 경로, 다른 인자, Copilot·Grok·Antigravity 어댑터)은 어댑터를 시작하기 전에 종료 코드 1과 `status: blocked`, `reason: reviewer_tools_unbounded`, `adapter_started: false`를 반환합니다.
- `dispatch`의 워커 후보 배정과 명시적으로 설정한 외부 어댑터의 사전 평가에는 Laya가 사용됩니다. `python -m pip install --upgrade --target .runs/laya "laya[vision,audio]==0.6.0"` 후 `python route_laya.py --preload`로 영어 체크포인트를 준비합니다. 공유 설치의 경우 `HARNESS_LAYA_ROOT`를 `laya/`와 `laya-cache/`가 있는 디렉터리로 지정합니다. 실행 중에는 오프라인으로 읽습니다.
- 로컬 Ollama 전송기와 OpenCode 로컬 어댑터는 태그·다이제스트를 대조하고 `remote_model`이나 `remote_host`가 표시된 모델을 거절합니다. 외부 어댑터는 Laya 사전 평가를 한 번 거칩니다. 평가에는 최대 35초를 쓰며, 사전 평가와 어댑터 실행은 전체 한도(`run` 15초, `dispatch` 50초)를 공유합니다. 후보와 신뢰도 0.65 이상이 일치하면 `laya`, 유효한 보류 또는 저신뢰 결과에서 평가 후보를 사용하면 `evaluated_fallback`으로 기록합니다.
- 게이트웨이는 `.runs/gateway/`에 호출별 JSONL을 남깁니다. `adapter_start`는 외부 어댑터 프로세스 시작 시도를, `backend_start`는 Ollama 전송 또는 내장 OpenCode 추론 명령 시작 시도를 기록합니다. 외부 어댑터의 실제 추론 수는 어댑터 자체 기록으로 확인합니다. 검증된 로컬 경로는 `policy: fixed_local`, 명시적인 OpenCode Console 경로는 `policy: free_console`으로 기록합니다. `HARNESS_GATEWAY_TRACES`로 경로를 바꿀 수 있습니다.
- 로컬 Ollama 호출의 `num_ctx`는 작업별 최소값(choose 2048, guard 4096, 로그 검증 1024, 색인 2048, 작업 실행 4096/8192)입니다. 입력 문자 수와 출력 한도에 여유 256을 더한 값이 이를 넘으면 2배씩 올립니다. 상한은 `/api/show`의 `serving_context_length`(서버가 실제로 쓰는 값)와 모델 최대 컨텍스트 중 작은 값입니다. 요청에는 `truncate:false`, `shift:false`를 넣습니다. 그래서 Ollama는 긴 프롬프트를 자르지 않고 거부하며, 하네스는 한 단계 올려 다시 부릅니다. 상한으로도 모자라면 `context_limit`로 보류합니다. 승급할 때마다 작업, 모델, 원래 값, 올린 값, 사유가 같은 폴더의 `context.jsonl`에 기록됩니다.
- `judge-media`는 이미지 또는 소리 파일 하나에 선택지 질문 하나를 Laya의 vega 판정기로 묻습니다. `python route_laya.py --preload-media`로 모델을 먼저 받습니다. `--image`나 `--audio` 중 하나, `--question`, `--option 이름=설명`(두 개 이상)을 지정합니다. 결과 `result`에는 Laya 답 그대로 `choice`, `answer_confidence`, `calibrated`, `route`, `route_reason`, `prediction_set`, `abstain`이 있고, 소리에는 받아 적은 `transcript`가 붙습니다. 이미지·소리 판정의 신뢰도는 보정되지 않았습니다(`calibrated: false`). 워커 배정의 0.65 문턱을 적용하지 않으므로 `route`가 `review`이거나 `abstain`이 참이면 사람이 확인합니다. 한 호출은 새 프로세스에서 판정기를 읽으므로 CPU에서 이미지 약 10초, 소리 약 15초가 걸리고 300초를 넘기면 `laya_timeout`입니다.

```sh
python harness.py judge-media --image page.png --question "How is the text laid out?" --option "horizontal=Lines run left to right." --option "vertical=Columns run top to bottom."
python harness.py judge-media --audio call.wav --question "Does the caller ask for immediate action?" --option "yes=Asks for immediate action." --option "no=No urgent request."
```
- Jev 라우팅은 기본으로 꺼져 있습니다. `dispatch --use-jev`를 지정하면 Laya의 저신뢰 작업에 대해 외부 OpenCode 모델에 완료 기준과 근거 요약을 보내 경로 선택을 요청합니다.

## 파일 실행과 검증

### 지정 파일을 사용하는 셸

`sandbox-shell`은 입력 파일만 읽을 수 있는 POSIX 셸을 시작합니다. `--input`을 순서대로 반복하면 스크립트에 `$1`, `$2` 등으로 전달됩니다. 셸의 하위 프로세스도 같은 정책을 상속합니다. 별도 출력 파일을 쓰는 대신 종료 상태와 표준 출력을 JSON 응답에서 확인할 수 있습니다.

```sh
python3 harness.py sandbox-shell --input ./allowed.txt --script 'cat "$1"'
```

지원 조건은 일반 사용자로 실행하는 Linux x86-64, Landlock ABI 3 이상, 사용자·PID·마운트·네트워크·IPC 네임스페이스, `libseccomp.so.2` 및 Debian 계열의 `dash`·`cat` 런타임입니다. 입력은 Linux ext 계열 또는 tmpfs의 일반 파일이어야 합니다. Ubuntu WSL2의 Linux 파일시스템에서 지정 파일 읽기와 같은 폴더의 미지정 파일에 대한 `Permission denied`를 셸과 하위 프로세스에서 각각 확인했습니다. WSL의 Windows 공유 드라이브, Windows 네이티브, 다른 OS·아키텍처, 정책을 설정할 수 없는 Linux 런타임은 셸 실행 전에 `blocked`를 반환합니다. 검증한 WSL2 외의 Linux 환경은 미실측입니다.

```sh
HARNESS_REQUIRE_FILE_SANDBOX=1 python3 -B -m unittest tests.integration.test_sandbox_shell tests.integration.test_sandbox_boundary_attacks -v
```

AI 하위 워커가 지정 파일을 처리해야 하는 경우 공식 업무 스킬은 다음 진입점을 사용합니다.

```sh
python harness.py sandbox-worker --runtime orca --input ./allowed.txt
python harness.py sandbox-worker --runtime opencode --input ./allowed.txt
```

현재 Orca와 OpenCode에는 하네스의 파일 정책을 상속하는 AI 워커 실행 경로가 없습니다. 두 요청 모두 입력을 열거나 워커를 실행하기 전에 종료 코드 1과 `status: blocked`, `reason: ai_worker_sandbox_unsupported`, `worker_started: false`를 반환합니다. `sandbox-shell`의 검증 범위는 셸과 일반 자식 프로세스입니다. 별도로 시작한 Orca·OpenCode 세션의 파일 권한은 해당 런타임이 관리합니다.

### OpenCode 권한 기본값

저장소의 `opencode.json`은 OpenCode 2 권한을 기본 거부로 두고 `read`, `glob`, `skill`, `question`, `python harness.py …` 셸 명령만 허용합니다. 따라서 저장소 밖 경로 접근, 파일 편집·작성, 다른 셸 명령, `grep`, 웹 요청, 하위 에이전트, 워크트리 생성 같은 나머지 도구는 거부되거나 목록에 나타나지 않습니다. 저장소 안에서도 `.env`·`.env.*`(`.env.example` 제외)와 `.runs` 폴더는 읽지 않습니다. `grep`은 검색 경로를 권한으로 제한할 수 없어 함께 막았습니다.

**이 규칙은 OpenCode 앱 수준 경계이며 OS 경계가 아닙니다.** 허용된 하네스 명령은 인자로 받은 경로를 직접 읽고 `--job` 파일이나 `.runs/`에 기록하며, 이 규칙은 그 경로를 제한하지 않습니다. 하네스 명령 외의 파일 작성은 OpenCode 밖에서 수행하세요.

저장소 밖 입력 폴더는 저장소 설정 다음에 적용되는 `OPENCODE_CONFIG_CONTENT`로 추가합니다. 마지막으로 일치한 규칙이 적용되고 `*`는 `/`를 포함한 모든 문자와 일치하므로, 폴더를 허용한 뒤 비밀 경로 거부를 다시 적습니다. PowerShell 예시입니다.

```powershell
$env:OPENCODE_CONFIG_CONTENT = '{"permissions":[
  {"action":"external_directory","resource":"C:/data/inbox/*","effect":"allow"},
  {"action":"read","resource":"C:/data/inbox/*","effect":"allow"},
  {"action":"read","resource":"*.env","effect":"deny"},
  {"action":"read","resource":"*.env.*","effect":"deny"},
  {"action":"read","resource":"*/.runs","effect":"deny"},
  {"action":"read","resource":"*/.runs/*","effect":"deny"},
  {"action":"read","resource":"*.env.example","effect":"allow"}]}'
opencode
```

설치된 OpenCode 2로 규칙을 확인하려면 아래 시험을 실행하세요. 고정된 도구 호출을 돌려주는 루프백 공급자를 사용하므로 모델을 호출하지 않습니다.

```powershell
$env:HARNESS_OPENCODE_PERMISSIONS = "1"; python -m unittest tests.integration.test_opencode_permissions -v
```

### Copilot CLI·Grok Build·Antigravity 권한

저장소에서 연 Copilot CLI와 Grok Build는 저장소 훅([`.github/hooks/harness-tool-gate.json`](../.github/hooks/harness-tool-gate.json), [`.grok/hooks/harness-tool-gate.json`](../.grok/hooks/harness-tool-gate.json))으로 모든 도구 호출을 실행 전에 [`tool_gate.py`](../local_ai_harness/tool_gate.py)에 보냅니다. 게이트는 기본 거부입니다. 저장소 안 파일 읽기·폴더 목록, 스킬, 사용자 질문, 저장소 루트에서 실행하는 `python harness.py …`만 통과시킵니다. 저장소 밖 경로, `*.env`·`*.env.*` 이름(`*.env.example` 제외), `.runs`, 편집·작성, 검색(`grep`·`glob`), 다른 셸 명령과 명령 연결·치환·리디렉션, 웹, 하위 에이전트, MCP, 알 수 없는 도구는 거부합니다. 링크는 대상 경로로 판정합니다. 게이트는 허용을 부여하지 않으므로 통과한 호출도 각 CLI의 승인 절차를 거칩니다.

| 도구 | 통제 | 근거와 조건 |
|---|---|---|
| Copilot CLI 1.0.121 | 저장소 훅 | 저장소 권한 규칙은 조직 정책으로만 설정할 수 있어 `preToolUse` 훅을 사용합니다. 훅이 실패하면 호출이 거부되지만 시간 초과(30초)는 통과되므로, 게이트는 10초 안에 판정하지 못하면 스스로 거부합니다. Python 시작이 남은 20초를 넘기면 Copilot이 호출을 통과시킵니다. 설치본의 `copilot help permissions`·`copilot help hooks` |
| Grok Build 1.0.106 | 저장소 훅 | 프로젝트 규칙은 거부가 허용보다 우선해 "저장소 밖 거부"를 표현할 수 없으므로 `PreToolUse` 훅(`failClosed`)을 사용합니다. 훅이 실패하거나 시간 초과되면 거부합니다. [Grok Build 권한](https://docs.grok.com/build/features/permissions) |
| Antigravity CLI(`agy`) 1.5.27 | **권한 통제 불가** | 저장소 단위 권한 파일이 문서에 없습니다. `.agents/hooks.json` 훅은 신뢰 조건과 실패 시 동작이 문서에 없고, 모델 없이 도구 호출을 재생할 방법이 없어 검증하지 못했습니다. 이 저장소에서 Antigravity로 파일 작업을 하지 마세요. [Antigravity CLI 권한](https://antigravity.google/docs/cli/permissions) |

**두 훅 모두 폴더를 신뢰해야 동작합니다.** 신뢰하지 않은 폴더에서 `copilot -p`(`--trust-folder` 없음)와 `grok -p`(`--trust` 없음)가 훅 없이 도구를 실행하는 것을 설치본으로 확인했습니다. 대화형 Copilot은 신뢰하지 않으면 종료되고, 대화형 Grok은 `/hooks-trust`로 신뢰하기 전까지 훅을 건너뜁니다(각 CLI 문서 기준). 이 통제는 앱 수준이며 OS 경계가 아닙니다.

게이트는 `python harness.py …` 명령이 가리키는 파일·폴더도 검사합니다. 하네스의 경로 옵션(`--log`, `--input`, `--job`, `--records` 등 `type=Path`인 모든 옵션과 생략된 `--records`의 기본값 `.runs`, `--job` 옆 `.lock` 파일)은 링크·정션을 따라간 실제 경로가 저장소 안이어야 합니다. 링크를 끝까지 따라갈 수 없는 경로는 거부합니다. `*.env` 이름은 모든 경로 옵션에서 거부하고, `.runs`는 하네스 상태를 쓰는 `--job`과 `--records`에만 허용합니다. 셸마다 다르게 읽힐 수 있는 형태도 거부합니다: 따옴표 없는 인자 중 `*`·`?`·`,`가 든 것, `--log=값`처럼 값을 붙인 옵션, 단독 `--`. 빈 따옴표, 따옴표 안의 따옴표, 역슬래시로 끝나는 따옴표 인자, Windows에서 `C:이름`이나 `\이름`처럼 드라이브와 루트 중 하나만 있는 경로, Git Bash가 바꿔 쓰는 `=`가 든 경로, 존재하지만 확인할 수 없는 경로도 거부합니다. `--job`의 잠금 파일은 링크를 따라간 작업 파일 옆에서 검사합니다. 역슬래시는 PowerShell과 bash가 다르게 읽을 수 있으므로 두 해석을 모두 검사합니다. 이 제한은 게이트를 거친 호출에만 적용됩니다. 터미널에서 직접 실행한 하네스는 저장소 밖 로그도 그대로 분석합니다. 경로를 직접 받지 않는 입력은 검사하지 않습니다. `search`·`impact`가 `--root` 아래에서 찾는 파일, `--reviewers`·`--free-config` 설정 속 실행 파일 경로, 기존 `--job` 파일에 저장된 원본 경로가 그렇습니다. Orca 에이전트의 실제 Grok 실행에서 `inspect-log --log ../outside/…`로 저장소 밖 파일이 노출된 경로를 이 검사로 막았습니다.

`run --free-config`와 `dispatch --reviewers`의 어댑터는 임시 작업 디렉터리에서 실행되어 위 훅이 적용되지 않습니다. 그래서 하네스가 모든 도구를 거부하는 OpenCode 설정을 직접 쓰는 동봉 어댑터만 허용하고, Copilot·Grok·Antigravity를 부르는 어댑터는 시작 전에 차단합니다([선택 기능](#선택-기능)). 하네스가 Copilot·Grok을 띄우는 경로는 이것뿐이므로 하네스는 폴더 신뢰 없는 `-p` 실행을 시작하지 않습니다. 단, `opencode` 실행 파일은 절대 경로와 파일 이름만 확인하므로 그 자리에 다른 프로그램을 두면 막지 못합니다.

설치된 CLI로 확인하려면 아래 시험을 실행하세요. 고정된 도구 호출을 돌려주는 루프백 공급자를 사용하므로 모델을 호출하지 않습니다.

```powershell
$env:HARNESS_TOOL_GATE_LIVE = "1"; python -m unittest tests.integration.test_tool_gate -v
```

### UI 디자인 지침 선택

`design-guidance`는 명시적으로 요청된 디자인 지침의 경로와 본문을 반환합니다. `--dry-run`은 같은 선택 로직으로 경로만 확인합니다. 두 모드 모두 모델을 호출하지 않습니다. OpenCode의 업무 진입 지침에서도 이 명령을 사용합니다.

```sh
python harness.py design-guidance --dry-run --prompt 'DESIGN.md를 적용해 검수 화면을 다듬어 줘.'
python harness.py design-guidance --dry-run --prompt '재시도 버튼이 두 번 호출되는 버그를 고쳐 줘.'
```

### 출처 검증 실행

`python harness.py eval`의 `source_evidence`는 공지 원문 및 포스터 전사에 대한 값·출처·인용을 함께 검증합니다. Sora Art Market 포스터 전사는 체크인된 이미지의 SHA-256과 대조합니다. 올바른 값에 공지와 포스터의 출처를 바꿔 붙이면 해당 응답이 거절되어야 평가가 통과합니다.

### 제공자 관측값

`run` 단계와 `dispatch` 작업의 `provider_observation`에는 모델, 오류 분류, 관측한 HTTP 상태와 재시도 시간, 입출력 토큰이 들어갑니다. `model_source`는 실행 요청에 지정한 모델을 `requested`, 제공자 응답에서 받은 모델을 `reported`로 표시합니다. 토큰 수를 받지 못하면 `null`로 기록하며 실제로 받은 0은 유지합니다. `retry_after_ms`는 지연 시간, `retry_at_ms`는 UTC Unix 밀리초, `retry_started_at`은 `dispatch` 재시도 시작 시각입니다. 작업의 승인·실패·보류 상태는 기존 결과 필드에서 확인합니다. 관측값에 제공자 응답 본문이나 인증 헤더를 저장하지 않습니다.

## 일상 업무 CLI

파일을 받아 JSON을 표준 출력으로 반환합니다. 텍스트 입력은 UTF-8입니다. 종료 코드 0은 결과, 2는 근거 부족·판단 보류, 1은 입력·도구 오류입니다. 각 결과의 `model_calls`는 Ollama 생성 시도 횟수입니다.

| 명령 예 | 입력과 결과 |
|---|---|
| `python harness.py reconcile --orders orders.csv --payments payments.csv` | 두 CSV의 `id,won`으로 입금을 합산해 차액(입금−주문)을 표시합니다. ID가 빈 입금에는 `memo`의 주문번호와 선택적 `--note 정정메모.txt`를 사용합니다. |
| `python harness.py impact --root . --config settings.json --key cache.ttl --new 45` | 최상위의 정확한 키를 먼저 확인하고, 없으면 점으로 구분한 중첩 키를 읽습니다. 점 키 표기를 검색하고, 중첩 키는 `cfg["cache"]["ttl"]`, `settings.cache.ttl` 같은 Python 참조도 찾습니다. |
| `python harness.py dedup --input customers.csv --details` | `id,name`으로 이름을 정규화합니다. 일치한 고객과 이름 충돌의 원본 레코드를 함께 회신합니다. `--note`로 관련 메모를 제공할 수 있습니다. |
| `python harness.py search --root src --term "max_items" --glob "*.py"` | 고정 문자열이 있는 행과 내용을 반환합니다. 검색·영향 검토에서 직접 일치가 없으면 반복 가능한 `--related 검색어`로 후보 근거를 찾을 수 있습니다. |
| `python harness.py assign --rules teams.json --text "배송 주소 변경"` | JSON 규칙 예시는 `{"물류팀":["배송 주소"],"구매팀":["발주"]}`입니다. 긍정 절과 일치하는 팀을 반환하고 새 표현은 근거 인용을 요구합니다. |
| `python harness.py report --input amounts.csv --period 2026-11 --reason 정산` | `YYYY-MM`으로 요청하면 소문자 `date` 열의 날짜를 `YYYY-MM-DD`로 검증하고 해당 월의 `won`만 집계합니다. 사유 판단은 `--note`와 반복 가능한 `--reason-code`로 요청합니다. |
| `python harness.py minutes --audio meeting.wav --language ko` | 16 kHz 모노 PCM16 WAV(최대 10분)를 전사하고 결정·행동·담당·기한을 추출합니다. `--transcribe-only`는 전사만, `--transcript notes.txt`는 기존 전사문을 사용합니다. |

검색·영향 검토에는 PATH의 ripgrep, 음성에는 whisper.cpp의 `whisper-cli`(또는 `WHISPER_CLI` 경로)와 `WHISPER_MODEL`이 가리키는 GGML 가중치가 필요합니다. CSV 금액은 단일 통화 원 단위 정수입니다. 판단이 남으면 근거를 로컬 `qwen3.5:4b`에 전달합니다. 회의록을 뺀 명령은 `--model gemma4:26b-a4b-it-qat`로 26b에 전달할 수 있습니다. 밤샘·한가할 때용이며 고정 RAM이 약 10GB 필요하므로 다른 큰 프로그램을 끄고 쓰세요. 컨텍스트는 2,048에서 시작하고, 원문이 길면 올립니다. 상한을 넘으면 `context_limit`으로 보류합니다. 배정 결과는 팀 목록이며 모델이 개입하면 원문 인용을 `evidence`에 담습니다. 배정·사유 선택에서는 인용문과 선택된 규칙의 어휘가 연결되어야 합니다. 정산·중복 정리·검색·영향 검토·배정·보고에서 모델이 답한 원문에 AI에게 하는 지시로 읽히는 줄이 있으면 `gemma4:12b` 지시문 검사가 표시하고, 그 답은 `injection_flag`로 보류됩니다. 검사가 끝나지 못해도 보류합니다. `--reason-code "cancel=승인 취소"`처럼 사용자 용어를 지정할 수 있습니다. 원자료 부족·입력 한도 초과는 보류합니다. 모델이 인용한 전사문에도 음성 인식 오류가 있을 수 있습니다.

`report`에서 `YYYY-MM`인 기간과 `date` 열을 함께 사용하면 해당 월에 행이 없을 때 0건을 반환합니다. 날짜 열이 없으면 이미 그 달로 선별된 표로 간주합니다. 자유 제목을 사용하면 표 전체를 집계합니다. XLSX의 `date`는 ISO 날짜 문자열과 Excel 날짜 셀을 읽습니다.

주문에 없는 명시적 입금 ID가 있으면 기본 `reconcile`은 `unknown_order_id`와 종료 코드 2를 반환합니다. `python harness.py reconcile --orders orders.csv --payments payments.csv --details`도 종료 코드 2를 반환하며, 미등록 입금은 `unassigned`로, 등록된 주문의 차액과 원본 행은 `differences`, `orders`, `payments`로 확인할 수 있습니다.

`impact`는 `--root`, `--glob`, ripgrep의 기본 제외 범위 안에서 참조를 찾습니다. `unknown_key`는 설정에 키가 없다는 뜻이고, `no_references`는 검색한 범위에 지원되는 참조를 찾지 못했다는 뜻입니다. 동적 키, 별칭으로 나뉜 접근, 파싱할 수 없는 파일은 Python 인덱싱 검색 범위 밖입니다.

### Orca 봇 홈 채팅

로그 분석부터 양식 보고서까지는 [local-workloads 홈 스킬](../skills/local-workloads/SKILL.md)을 아래와 같은 방식으로 본인의 봇 홈 아래 `skills/local-workloads/SKILL.md`에 설치합니다. 새 홈 채팅에 파일이나 폴더를 첨부하고 “이 로그에서 요청 A의 종료 사유와 첨부 코드에서 그 사유가 발생하는 조건을 찾아줘”처럼 요청하세요. 워커가 실행된 경우 출처, 부모 Task ID와 상태, 각 Dispatch ID와 결과를 확인할 수 있습니다. 위임이나 원본 확인이 막히면 확인된 근거와 차단 사유를 보고하도록 스킬에 정의되어 있습니다.

주문·입금 대조에는 기존 [정산 스킬](../skills/order-payment-reconciliation/SKILL.md)을 사용합니다. 로컬 main에서 두 스킬을 설치한 후 본인의 봇에서 새 채팅을 엽니다.

하네스를 실행할 체크아웃의 루트에서 명령을 실행하고 봇의 실제 이름을 입력하세요.

```powershell
$repo = (Get-Location).Path.Replace('\', '/')
if (-not (Test-Path -LiteralPath "$repo/harness.py" -PathType Leaf)) {
    throw '하네스 체크아웃의 루트에서 실행하세요.'
}
$botName = Read-Host 'Orca 봇 이름'
if (-not $botName -or -not (Test-Path -LiteralPath (Join-Path $env:USERPROFILE ".orca/bots/$botName/bot.json") -PathType Leaf)) {
    throw '해당 이름의 Orca 봇을 찾을 수 없습니다.'
}
foreach ($name in 'local-workloads', 'order-payment-reconciliation') {
    $skill = Get-Content -LiteralPath "$repo/skills/$name/SKILL.md" -Raw -Encoding UTF8 -ErrorAction Stop
    $skillDir = Join-Path $env:USERPROFILE ".orca/bots/$botName/skills/$name"
    New-Item -ItemType Directory -Force $skillDir | Out-Null
    [IO.File]::WriteAllText((Join-Path $skillDir 'SKILL.md'), $skill.Replace('C:/DEV/local-ai-harness', $repo))
}
```

봇의 실행 에이전트가 OpenCode 2라면 [entrypoint.md](../skills/local-workloads/entrypoint.md)도 봇 홈의 `skills/local-workloads/`에 복사하세요. 봇 홈의 `opencode.json` 또는 기존 `opencode.jsonc`에 [저장소의 예제](../opencode.json)와 같이 `skills`와 `instructions` 경로를 추가합니다. 실행 디렉터리가 봇 홈과 다르면 봇 홈 아래의 절대 경로를 사용하세요. 봇 홈에서 실행한 `opencode api skill.list`의 `data`가 처음에 비어 있으면 같은 서비스가 초기화된 뒤 한 번 더 확인하세요. [OpenCode 스킬 검색 경로](https://opencode.ai/docs/skills)

요청 ID 없이 로그 전체를 점검하려면 하네스 체크아웃 루트에서 `python harness.py inspect-log --log FILE`을 실행하세요. 봇 홈에서 실행할 때는 `harness.py`와 로그 원본의 절대 경로를 사용합니다. 입력이 JSONL이면 `--format jsonl`을 추가합니다. 256 KiB 이하의 UTF-8 원본에서 행 번호, 관측값과 누락을 단일 JSON으로 반환하며 모델 호출과 실행 기록 저장 없이 완료됩니다. 종료 코드 2이면 해석할 수 없는 행이나 누락이 있어도 관측값은 JSON에 남습니다. `PARTIAL`이나 주문 집계만으로 장애나 주문 결과의 원인을 판단할 수 없습니다. 특정 요청 판정은 기존 `run`과 로그 `dispatch`에 요청 ID를 전달합니다.

CLI나 사용자 셸에서 로그와 함께 제공된 소스 경로를 확인하려면 `--source FILE`을 추가하세요. 소스 파일의 메타데이터만 확인해 절대 경로와 상태를 반환합니다. 소스가 `present`가 아니면 읽을 수 있는 로그의 관측값을 보존하며 종료 코드 2와 `status: blocked`를 반환합니다. 로그 읽기에 실패하면 소스 상태를 남기고 종료 코드 1을 반환합니다. 실제 Orca Task 상태는 해당 채팅의 오케스트레이션에서 별도로 관리합니다.

`local-workloads`는 일반 로그 질문에 행 번호와 관측값, 누락, 원인 미확정 여부를 답하도록 지정합니다. 기계용 JSON이 필요하면 하네스 CLI의 표준 출력을 사용하세요. 봇이 명령의 표준 출력을 요청별 로컬 `.runs/` 폴더에 별도 JSON 파일로 저장해 그 경로를 제공했다면 그 파일을 사용하세요. 파일 접근 제한이 필요한 셸 작업은 `sandbox-shell`로 실행합니다. OpenCode의 일반 셸은 자체 런타임의 권한을 사용합니다.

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

Python 3.11, 로컬 Ollama의 `ornith-1.5:9b`와 Docker를 준비합니다. 기본 예제는 저장소의 대출·예약 시나리오 두 건을 사용합니다. 기존 실험을 재현할 때만 `--suite`로 종전 동결 자료를 지정합니다. 후보는 네트워크가 차단된 읽기 전용 Docker에서 채점합니다. 모든 테스트를 통과한 경우에만 `active.json`을 교체합니다. 런타임의 모델 검수 호출 수는 0회입니다.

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

작업 파일에 입력과 검수 이력을 저장하고 `worker.artifact.result`에 결과를 반환합니다. 종료 코드 `0`은 독립 로컬 모델 승인, `2`는 검수 보류, `1`은 요청 또는 저장 오류입니다. 로컬 검수가 일시적으로 실패한 작업은 `dispatch --job .runs/python.json --resume --retry-unavailable`로 검수를 한 번 다시 시도할 수 있습니다. 코드 생성의 `worker.artifact.validation`에는 Python 3.11 문법 검사 결과와 `functional_tests: not_run`이 기록됩니다. `reviews`는 요구사항에 대한 모델의 검수 이력입니다. 생성 코드의 동작 확인에는 요청에 맞춘 테스트 실행이 필요합니다. 네 업무의 생성과 검수는 로컬 Ollama에서 이뤄집니다.

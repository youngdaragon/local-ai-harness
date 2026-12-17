# 설치와 첫 실행

| 하고 싶은 일 | 시작할 곳 |
|---|---|
| 파일을 터미널에서 처리하기 | 아래의 [첫 실행](#python-311로-첫-실행) |
| Python 프로그램에서 호출하기 | 같은 Python 환경에서 `local_ai_harness.api`를 불러와 `RunResult` 받기. [Python API 예제](python-api.md#첫-호출) |
| 채팅에 파일을 붙여 요청하기 | [Orca 봇 홈 채팅](#orca-봇-홈-채팅) 또는 [OpenCode 2 채팅](#opencode-2-채팅) |
| 로그 결과에 독립 검수 추가하기 | [선택형 검수 어댑터](#로그-검수-어댑터) |

## Python 3.11로 첫 실행

[Python 3.11](https://docs.python.org/3.11/using/index.html)과 [Git](https://git-scm.com/downloads/)을 준비한 뒤 터미널에서 실행하세요. Windows에서는 `python`이 3.11을 가리키는지 확인하고, macOS/Linux에서 명령 이름이 `python3.11`이면 아래의 `python`을 그 이름으로 바꾸세요.

```sh
git clone --branch main https://github.com/youngdaragon/local-ai-harness.git
cd local-ai-harness
python --version
python harness.py eval
python harness.py reconcile --orders examples/sora-art-market/orders.csv --payments examples/sora-art-market/payments.csv --details
```

두 명령은 Python 표준 라이브러리만 사용합니다. `eval`은 합성 로그 12건을 확인합니다. 소라 CSV 예제의 JSON에는 모델 호출 0회, 주문 총액 255,000원, 미배정 입금 `O109` 30,000원이 나옵니다. 해당 입금 때문에 종료 코드는 `2`(검토 필요)입니다. [샘플 요청문](../examples/sora-art-market/요청문.md) · [CLI 업무별 사용법](usage.md#일상-업무-cli)

## 업무별 추가 설치

| 사용할 입력 또는 기능 | 설치와 확인 |
|---|---|
| 코드 검색 `search`, 설정 영향 `impact` | [ripgrep 릴리스](https://github.com/BurntSushi/ripgrep/releases)에서 실행 파일을 받아 PATH에 추가하고 `rg --version` 확인 |
| XLSX 대조·중복 확인·정산 | `python -m pip install "openpyxl>=3.1,<4"`. [시트 지정 예제](usage.md#excel-통합문서-입력) |
| 텍스트 PDF 문서 작업 | `python -m pip install "pypdf>=6,<7"`. 스캔 PDF의 OCR은 지원 범위 밖입니다. |
| DOCX 문서 작업 | `python -m pip install "python-docx>=1.2,<2"`. TXT·Markdown은 기본으로 읽습니다. [문서 입력 제한](usage.md#번역-이미지-분석-python-생성-문서-편집) |
| WAV 전사 | [whisper.cpp 실행 파일](https://github.com/ggml-org/whisper.cpp/releases)과 [GGML 가중치](https://huggingface.co/ggerganov/whisper.cpp) 설치. 예제 영어 음성에는 `ggml-base.en.bin`, 한국어에는 다국어 모델인 `ggml-base.bin` 등을 사용하세요. |
| 로컬 모델이 필요한 업무 | 아래 [Ollama](#ollama)에서 해당 업무의 태그만 준비 |
| `dispatch`의 워커 라우팅, 선택형 검수 어댑터, 이미지·소리 판정 `judge-media` | 아래 [Laya](#laya) 준비 |
| 도서관 예제의 후보 채점·실행 | [Docker](https://docs.docker.com/get-docker/) 설치 후 `docker version`의 Server 확인. [고정 이미지와 예제 명령](usage.md#도서관-단일-함수-생성-예제) |

음성 입력은 16 kHz 모노 PCM16 WAV(최대 10분)입니다. PowerShell 예제의 두 경로를 실제 설치 위치로 바꾸세요. `whisper-cli`가 PATH에 있으면 `WHISPER_CLI` 설정은 생략할 수 있습니다. 기존 전사문은 `minutes --transcript FILE`로 바로 읽습니다.

```powershell
$env:WHISPER_CLI = 'C:/tools/whisper.cpp/whisper-cli.exe'
$env:WHISPER_MODEL = 'C:/tools/whisper.cpp/models/ggml-base.en.bin'
python harness.py minutes --audio examples/sora-art-market/meeting.wav --language en --transcribe-only
```

### Ollama

[Ollama 설치](https://ollama.com/download) 후 앱이나 시스템 서비스로 실행하세요. 서버가 아직 실행 중이 아니면 별도 터미널에서 `ollama serve`를 실행합니다. 이 가이드의 하네스 명령과 로컬 검수 어댑터는 `127.0.0.1:11434`를 사용합니다. 로컬 실행에는 Ollama 계정이 필요 없습니다.

| 업무 | 내려받을 태그 |
|---|---|
| 중첩 JSONL 검수 `run` | `qwen3.5:4b` 기본, `gemma3:1b`는 `run --model`로 선택 |
| 모델을 쓰는 로그 `dispatch` | 로컬 워커 후보 `qwen3.5:4b`, `gemma3:1b` |
| 규칙만으로 판단이 남는 정형 업무·회의록 추출 | `qwen3.5:4b`. 정형 업무의 모델 판단에는 지시문 검사용 `gemma4:12b`도 필요하며, 없으면 그 답은 보류됩니다. 전사만 할 때는 whisper.cpp를 사용합니다. 회의록을 뺀 정형 업무는 `--model gemma4:26b-a4b-it-qat`로 26b를 고를 수 있습니다. 밤샘·한가할 때용이며 고정 RAM이 약 10GB 필요하므로 다른 큰 프로그램을 끄고 쓰세요. |
| 번역·문서 생성과 검수 | `gemma4:latest`, `gemma4:26b-a4b-it-qat` |
| 이미지 질의와 검수 | `bonsai-2:27b`, `gemma4:12b` |
| Python 코드 생성과 검수 | `ornith-1.5:9b`, `gemma4:26b-a4b-it-qat` |
| 도서관 예제의 코드 생성 | `ornith-1.5:9b` |
| OpenCode 어댑터의 로컬 검수 | `gemma4:12b` |

필요한 각 태그를 `ollama pull 태그`로 받습니다. 예를 들어 기본 로그 검수 모델을 받으려면 `ollama pull qwen3.5:4b`를 실행하세요. 저장소 루트에서 아래 명령을 실행하면 [모델 목록 API](https://docs.ollama.com/api/tags)의 `name`·전체 `digest`가 소스의 고정값과 일치하고 `remote_model`·`remote_host`가 비어 있는 모델을 `True`로 표시합니다. 필요한 태그가 `False`이면 `ollama list`로 설치 여부를 확인하세요. 설치된 태그의 다이제스트가 바뀌었거나 원격 모델이면 하네스가 모델 호출을 거절합니다. 일치하는 로컬 모델을 확보할 때까지 규칙 기반 업무를 사용할 수 있습니다. [고정 다이제스트와 검증 함수](../local_ai_harness/providers/transports.py)

```sh
python -c "from local_ai_harness.providers.transports import MODELS, TASK_MODELS, approved_local_tag, local_json; tags = local_json('GET', 11434, '/api/tags'); print(*(f'{tag}: {approved_local_tag(tags, tag, digest)}' for tag, digest in (MODELS | TASK_MODELS).items()), sep=chr(10))"
```

#### GPU 대기열

하네스의 Ollama 호출은 프로세스가 달라도 GPU 모델을 한 번에 하나만 올립니다. 요청을 보내는 프로세스가 사용자별 상태 폴더(Windows `%LOCALAPPDATA%\local-ai-harness\gpu`, `HARNESS_GPU_QUEUE`로 바꿀 때는 절대 경로)의 파일 잠금을 요청이 끝날 때까지 잡습니다. VRAM에 다른 모델이 있으면 내리고 `/api/ps`에서 내려간 것을 확인한 뒤 `keep_alive` 2분으로 요청합니다. `/api/ps`가 시간 안에 답하지 않으면(큰 모델을 내리는 중일 때) 내림 기한 30초 안에서 다시 묻습니다. 확인하지 못하면 `gpu_unload_failed` 또는 `gpu_state_unavailable`로 멈춥니다. 작은 모델(`gemma3:1b`, `qwen3-embedding:0.6b`)은 `num_gpu=0`으로 CPU에서 돌려 대기열을 거치지 않습니다. 배치는 [`gpu_queue.PLACEMENT`](../local_ai_harness/providers/gpu_queue.py) 한 곳에서 정합니다.

기다린 시간과 상태는 결과의 `gpu_queue`(`device`, `wait_ms`, `unloaded`)와 상태 폴더의 `events.jsonl`에 남습니다. 대기 제한(`HARNESS_GPU_WAIT_SECONDS`, 기본 300초)을 넘기면 모델을 부르지 않고 `gpu_queue_timeout`으로 실패하며, 로그 검수는 다른 검수 모델로 넘기지 않고 검토 필요로 남깁니다. 지금 누가 GPU를 쓰고 누가 기다리는지는 `python -c "from local_ai_harness.providers.gpu_queue import status; print(status())"`로 봅니다. 스킬의 `run-with-gpu.ps1` 작업 단위 대기에도 제한(`HARNESS_GPU_TASK_WAIT_SECONDS`, 기본 1800초)이 있습니다. 하네스 밖에서 같은 Ollama를 쓰는 프로그램은 이 대기열을 거치지 않습니다.

#### 모델 적재 메모리 측정

`gpu_queue.memory`에는 요청 하나의 시스템 메모리 기록이 붙습니다. Ollama는 적재가 끝난 모델만 `/api/ps`에 보여 주므로, `/api/ps`를 지켜보는 방식으로는 적재 중 메모리 변화를 잡지 못합니다. 그래서 요청을 보내는 프로세스가 Windows 카운터(`GlobalMemoryStatusEx`, 페이지 파일은 `NtQuerySystemInformation`)를 요청 전, 요청 중 0.5초마다, 요청 후에 읽습니다. 측정만 하며 요청을 보류하거나 거부하지 않고, 모델도 내리지 않습니다. 읽기가 실패하면 `status: "failed"`와 `stage`(`before`·`during`·`after`), `error`를 남기고 요청은 그대로 진행합니다. Windows가 아니면 `status: "skipped"`, `reason: "not_windows"`입니다. Ollama에는 요청을 따로 보내지 않습니다. 응답 뒤에는 진행 중인 읽기 하나(최대 1.5초)와 마지막 읽기 한 번만 기다립니다. 모델 요청을 보낸 뒤 워커가 실패 사유를 돌려준 요청(HTTP 오류, 연결 실패 등)도 `gpu_queue`와 그 `memory`를 결과에 남깁니다. 호출자의 제한 시간이 지나 워커가 끝나면 기록은 없습니다. 이 기록은 결과에만 있고 `events.jsonl`에는 없습니다. [측정 코드](../local_ai_harness/providers/memory_watch.py)

| 묶음 | 값(바이트) |
|---|---|
| `before` | `avail_phys` 남은 물리 RAM, `avail_commit` 커밋 한도까지 남은 양(`ullAvailPageFile`), `commit_limit`, `pagefile_used` 페이지 파일 사용량, `pagefile_size` 페이지 파일 할당 크기(시스템 관리 페이지 파일은 메모리가 모자라면 커집니다) |
| `estimate` | `need_bytes` = 모델 파일 크기(`/api/tags`의 `size`) + `kv_bytes`, `shortfall_bytes` = `need_bytes` − 요청 전 `avail_phys`(음수면 0) |
| `during` | 요청이 도는 동안 0.5초마다 읽은 값의 `min_avail_phys`, `min_avail_commit`, `max_pagefile_used`, `max_pagefile_size`, `samples`(0.5초보다 짧은 요청은 0이고 값은 `null`) |
| `after` | 요청 후 `avail_phys`·`avail_commit`·`pagefile_used`·`pagefile_size`, `used_phys` = 요청 전 `avail_phys` − 요청 중 최저값, `need_minus_used` = `need_bytes` − `used_phys` |

예상 필요량은 모델 전체를 호스트 메모리에 올린다고 보는 상한입니다. VRAM에 얼마를 둘지는 Ollama가 적재하면서 정하기 때문입니다. KV 캐시는 층마다 2바이트 × KV 헤드 수 × (키 길이 + 값 길이)를 토큰 수만큼 셉니다. 슬라이딩 창 층은 창 크기(1,024토큰)까지만 셉니다. 값은 `/api/show`의 `model_info`에서 가져와 `KV_LAYOUT`에 적어 둔 `gemma4:26b-a4b-it-qat`·`gemma4:12b`만 셉니다. 다른 모델(하이브리드 qwen35, KV 공유 층이 있는 `gemma4:latest`)은 `kv_bytes: null`로 남기고 모델 파일 크기만 씁니다. 26b는 num_ctx 8192에서 378 MB, 16384에서 546 MB로 추정되고, Ollama 로그는 460 MB와 620 MB였습니다. 계산 버퍼만큼 약 80 MB 낮게 나옵니다.

### Laya

워커 라우팅, 로그 검수 어댑터, 이미지·소리 판정(`judge-media`)을 쓸 때만 [Laya 0.6.0](https://pypi.org/project/laya/0.6.0/)과 체크포인트를 준비하세요. 0.5.3을 이미 설치했다면 `--upgrade`가 있어야 대상 폴더의 기존 패키지를 바꿉니다. 설치는 저장소의 `.runs/laya`(또는 `HARNESS_LAYA_ROOT`)에만 하고 전역 Python에는 설치하지 않습니다. `vision`·`audio` 추가 패키지는 이미지(Pillow·torchvision)와 소리 파일(soundfile)을 읽는 데 필요합니다. Windows의 PyPI torch는 CPU판이므로 별도 색인이 필요 없습니다. 첫 다운로드 이후 하네스에서 오프라인 CPU로 사용합니다. 저장소를 여러 개 쓰면 `laya/`와 `laya-cache/`를 담은 공유 경로를 `HARNESS_LAYA_ROOT`로 지정할 수 있습니다. [라우팅과 검수 동작](usage.md#선택-기능)

```sh
python -m pip install --upgrade --target .runs/laya "laya[vision,audio]==0.6.0"
python route_laya.py --preload
python route_laya.py --preload-media
```

`--preload`는 워커 라우팅용 영어 체크포인트(약 0.8 GB)를 받습니다. `--preload-media`는 이미지·소리 판정에만 필요한 vega 판정기(`nandakishorm/vega-U`), 그 읽기 모델(`Qwen/Qwen3.5-0.8B`), 받아쓰기 모델(`distil-whisper/distil-small.en`)을 합쳐 약 2.1 GB 받습니다. 판정 경로를 한 번씩 실행해 처음 쓸 때 받는 모델까지 내려받습니다. 패키지 설치는 약 1 GB입니다. 측정값은 [Laya 0.6.0 보고서](laya-0.6-media.md)에 있습니다.

## Orca 봇 홈 채팅

이 경로는 저장소의 두 홈 스킬을 사용합니다. [Orca 설치](https://orca.dev/docs/install) 후 봇을 실행할 Windows 호스트에서 지원 에이전트 하나를 설치하고 로그인하세요. 사이드바의 **Bots**에서 본인의 봇을 선택하거나 로컬 봇을 만드세요. Orca 계정 로그인은 Slack·GitHub·Linear 연결을 사용할 때 필요합니다. [Orca 봇 만들기](https://orca.dev/docs/bots)

봇 호스트에서 저장소를 열고 [홈 스킬 설치 예제](usage.md#orca-봇-홈-채팅)로 필요한 `SKILL.md`를 `%USERPROFILE%\.orca\bots\<봇 이름>\skills\<스킬 이름>\SKILL.md`에 복사하세요. 주문·입금 대조는 `order-payment-reconciliation`, 그 외 업무는 `local-workloads`를 사용합니다. 예제 명령은 루트에서 실행한 체크아웃의 절대 경로를 설치 스킬에 기록합니다. GPU를 쓰는 업무라면 그 체크아웃에 `.runs` 폴더를 만들어 두세요. 설치 후 사이드바에서 본인의 봇 홈을 열고 새 채팅을 시작해 요청에 쓸 파일만 첨부하세요. [소라 샘플 요청문](../examples/sora-art-market/요청문.md)

## OpenCode 2 채팅

OpenCode는 저장소를 열어 대화하거나 아래 어댑터를 실행하는 별도 도구입니다. Windows용 독립 CLI 바이너리 또는 사용할 플랫폼의 설치 방법을 고르고 `opencode --version`으로 `2.x`를 확인하세요. 저장소 루트에서 `opencode`를 열면 `opencode.json`의 스킬 경로를 사용합니다. `/new`로 새 대화를 시작하고 대상 파일과 질문을 보내세요. 봇 홈에서 OpenCode 2를 쓸 때는 [홈 스킬 설치 절차](usage.md#orca-봇-홈-채팅)를 따르세요. 채팅에 쓸 모델은 `/connect` 또는 `opencode auth login`으로 연결하고 `/models`로 선택합니다. 로컬 Ollama 연결도 공급자 설정에서 추가합니다. [OpenCode 설치](https://opencode.ai/docs/) · [공급자 설정](https://opencode.ai/docs/providers/#ollama) · [인증](https://opencode.ai/docs/cli/providers/) · [채팅 명령](https://opencode.ai/docs/cli/tui/)

## 로그 검수 어댑터

외부 검수는 로그 전용 옵션입니다. `run --free-config FILE`은 중첩 JSONL의 로컬 검수가 해결하지 못했을 때 객체 하나를 사용합니다. 로그 `dispatch --reviewers FILE`은 공급자별 객체를 우선순위 순서로 담은 배열을 사용합니다. 번역·이미지·Python·문서의 `dispatch`는 로컬 Ollama에서 생성과 검수를 수행합니다. [검수 옵션과 실행 기록](usage.md#선택-기능)

| 공급자 | 공식 설치와 인증 | 공개 main의 연결 방식 |
|---|---|---|
| OpenCode 2 (`opencode`) | [설치](https://opencode.ai/docs/) · [채팅 인증](https://opencode.ai/docs/cli/providers/) | 동봉 어댑터는 로그 `dispatch` 응답 형식을 사용합니다. 기본은 인증 없는 로컬 Ollama `gemma4:12b`이고, `--console`을 추가하면 외부 무료 모델 `opencode/deepseek-v4.1-flash-free`만 사용합니다. 실행마다 임시 XDG 디렉터리와 전용 설정을 쓰므로 평소 채팅 로그인은 가져오지 않습니다. 인증·쿼터 부족 시 검수가 보류될 수 있습니다. [Console 모델 목록](https://opencode.ai/docs/console/models/#free-models) |
| Google Antigravity CLI (`antigravity`) | [CLI 설치](https://antigravity.google/docs/getting-started?tab=cli#download-and-install) · `agy`에서 Google 계정 로그인. [비대화형 실행](https://antigravity.google/docs/cli/headless/) | 실행 전 차단(`reviewer_tools_unbounded`) |
| Grok Build CLI (`grok`) | [설치와 로그인](https://docs.grok.com/build/overview#install) · `grok`에서 브라우저 인증, 원격에서는 `grok login --device-auth`. 자동화에는 `XAI_API_KEY` 방식도 있습니다. | 실행 전 차단(`reviewer_tools_unbounded`) |
| GitHub Copilot CLI (`copilot`) | [설치](https://docs.github.com/en/copilot/how-tos/copilot-cli/set-up-copilot-cli/install-copilot-cli) · `copilot`에서 `/login`. [자동화와 계정 인증](https://docs.github.com/en/copilot/how-tos/copilot-cli/set-up-copilot-cli/authenticate-copilot-cli) | 실행 전 차단(`reviewer_tools_unbounded`) |

위 CLI의 설치와 로그인은 해당 도구를 단독으로 사용할 때의 절차입니다. 저장소에서 직접 연 CLI의 도구 권한은 [권한 기본값](usage.md#copilot-cligrok-buildantigravity-권한)을 확인하세요. 세 CLI를 부르는 검수 어댑터는 하네스가 도구 권한을 보장할 수 없어 시작 전에 차단합니다. 하네스는 [허용 조건](usage.md#선택-기능)에 맞는 동봉 OpenCode 어댑터만 실행합니다. 어댑터는 임시 작업 디렉터리와 제한된 환경에서 실행되며, 사용자 홈과 인증 환경 변수는 전달되지 않습니다. [run 판정 형식](../local_ai_harness/log_analysis.py#L282) · [dispatch 판정 형식](../local_ai_harness/dispatch/runner.py#L193) · [어댑터 환경](../local_ai_harness/providers/transports.py#L37)

동봉 OpenCode 어댑터로 로컬 로그 검수를 설정하려면 아래 경로를 실제 절대 경로로 바꾸고 `reviewers.json`으로 저장하세요. Windows에서는 `python.exe`와 독립 `opencode.exe` 경로를 지정합니다. 하네스는 첫 항목 대신 자신의 Python으로 저장소의 `review_opencode.py`를 실행합니다. Ollama 로그 모델, `gemma4:12b`, Laya를 준비한 뒤 합성 로그로 실행하세요.

```json
[
  {"provider": "opencode", "argv": ["C:/Python311/python.exe", "C:/src/local-ai-harness/review_opencode.py", "C:/tools/opencode.exe"]}
]
```

```sh
python harness.py dispatch --job .runs/setup-review.json --log fixtures/nested-example.jsonl --format jsonl --request-id demo-1 --reviewers reviewers.json
```

OpenCode Console로 로그 검수 자료를 보내려면 위 `argv`에서 `opencode.exe` 경로 뒤에 `"--console"`을 마지막 항목으로 추가하세요. 같은 예제를 다시 실행할 때는 다른 `--job` 파일을 지정하고 작업 JSON의 `reviews`와 `reason`에서 승인 또는 보류 사유를 확인하세요. 검수 한도 안에 어댑터 판정을 받지 못하면 로컬 워커가 로그를 판정했어도 종료 코드 `2`로 보류될 수 있습니다. [동봉 OpenCode 어댑터](../local_ai_harness/providers/review_opencode.py)

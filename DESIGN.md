# 로컬 AI 하네스 UI 디자인

사용자가 프론트엔드 디자인 지침을 요청하거나 이 `DESIGN.md` 적용을 명시한 작업에서만 이 문서를 열고 적용한다. 일반 코딩, 백엔드 변경, 단순 프론트엔드 버그 수정, 모델 선택이나 파일 확장자는 적용 조건에 해당하지 않는다.

| 요청 예시 | 적용 |
|---|---|
| “프론트엔드 디자인 지침을 정해 로그 검수 화면을 설계해 줘.” | 이 문서를 읽고 공통 규칙을 적용한다. |
| “`DESIGN.md`를 적용해 검수 결과 화면을 다듬어 줘.” | 이 문서를 읽고 요청 범위에 적용한다. |
| “로그 파서의 빈 줄 처리를 수정해 줘.” / “`Results.tsx`에서 재시도 버튼이 두 번 호출되는 버그를 고쳐 줘.” | 일반 작업으로 처리한다. |

## 공통 UI 규칙

기존 화면의 제품 토큰과 컴포넌트를 재사용하고, 신규 화면에 기준이 없으면 아래 기본값을 쓴다. 같은 제품에서 실행기나 모델을 바꿔도 토큰, 화면 구조, 상태 표현을 유지한다.

| 항목 | 신규 화면 기본값과 사용처 |
|---|---|
| 색 | 배경 `#F5F7FA`, 패널 `#FFFFFF`, 본문 `#17212F`, 보조 텍스트 `#526174`, 구분선 `#D7DEE8`, 입력 테두리 `#68788D`. 기본 버튼은 `#1D4ED8` 위 흰색, 링크와 2px 키보드 포커스 링에도 같은 파랑을 사용한다. 기본 버튼의 포커스 링에는 2px 오프셋을 둔다. |
| 상태 | 완료 `#166534` / `#DCFCE7`, 검토 필요 `#854D0E` / `#FEF3C7`, 오류 `#991B1B` / `#FEE2E2`를 각각 글자색과 배경색으로 쓴다. 상태 이름을 텍스트로 표시한다. |
| 서체 | 본문은 `"Noto Sans KR", "Malgun Gothic", system-ui, sans-serif` 15/24px, 페이지 제목은 24/32px 굵기 700, 패널 제목은 18/26px 굵기 600, 보조 라벨은 13/20px. 명령·로그·ID는 `ui-monospace, Consolas, monospace` 13/20px. 표의 금액과 건수에는 `font-variant-numeric: tabular-nums`를 적용한다. |
| 간격과 형태 | 간격은 4·8·12·16·24·32px. 라벨과 값은 8px, 입력 그룹 사이는 16px, 패널 안쪽과 패널 사이는 24px. 패널과 버튼의 모서리는 8px, 버튼 높이는 최소 40px로 맞춘다. |
| 배치 | 작업명, 입력과 실행, 결과 요약, 근거 순으로 배치한다. 화면 폭 768px 미만에서는 한 열에 쌓고 바깥 여백과 패널 안쪽을 16px로 줄인다. 긴 표와 원문 코드만 각 영역에서 가로 스크롤할 수 있게 한다. |

예를 들어 로그 검수 화면에서는 상단에 요청 ID와 주 실행 버튼 하나를 두고, 결과의 신뢰 여부를 상태 문구로 먼저 표시한다. 결과 아래에 판정 근거를 원본 행 번호와 함께 보여 준다. 비어 있음·실행 중·완료·검토 필요·오류 상태를 확인하고, 360px 폭과 키보드 탐색에서 결과 및 근거에 접근할 수 있는지 검수한다.

## 모델과 실행 경로별 적용

아래 브랜드는 VoltAgent 목록의 공개 디자인 분석에서 가져온 참고 사례다. 브랜드의 시각적 특징은 해당 화면에 맞는 구성 원칙으로만 활용하고, 실제 색·서체·간격은 위 공통 규칙을 쓴다. Codex와 Claude Code에서의 UI 작업은 저장소 편집 세션을 전제로 한다. 하네스 내 선택형 검수 어댑터는 로그 판정에 사용한다. [VoltAgent 공개 목록](https://github.com/VoltAgent/awesome-design-md) · [하네스 검수 어댑터](docs/setup.md#로그-검수-어댑터) · [Ollama 업무별 모델 태그](docs/setup.md#ollama)

| 실행 경로와 모델 구분 | 참고 브랜드와 실제 적용 |
|---|---|
| **Codex**는 코딩 실행 경로다. 모델은 해당 세션에서 선택된다. | **OpenAI**는 참고 브랜드다. 연구 문서처럼 제목과 본문 위계를 작게 유지한다. 결과 화면의 24/32px 제목 아래 핵심 판정과 다음 행동을 먼저 두고, 부가 정보는 24px 간격을 두고 배치한다. [OpenAI 공개 가이드](https://github.com/VoltAgent/awesome-design-md/blob/main/design-md/openai/DESIGN.md) |
| **Claude Code**는 실행기, **Claude**는 모델 계열이다. | **Claude 제품**의 공개 소개에서 제목과 설명의 편집형 위계를 참고한다. 검토 화면에서 판정 제목은 공통 18/26px 서체로, 이유는 15/24px로 배치하고 두 요소는 8px 띄운다. [Claude 공개 가이드 소개](https://getdesign.md/claude/design-md) |
| **OpenCode**는 실행기다. 채팅 모델은 별도로 선택하며, 동봉 로그 검수의 기본 모델은 로컬 `gemma4:12b`다. | **OpenCode**의 터미널형 안내를 참고한다. 명령·로그·ID에 공통 13/20px 고정폭 서체를 쓰고, 각 실행의 입력·결과·원본 줄 번호를 구분선으로 나눈다. [OpenCode 공개 가이드 소개](https://getdesign.md/opencode.ai/design-md) |
| **Antigravity**는 CLI 실행 경로다. 저장소의 검수 어댑터 계약은 추론 모델을 지정하지 않는다. | **Gemini**는 Google 제품의 참고 브랜드다. 입력 영역을 하나로 모으는 구성을 활용해 파일 선택과 요청문을 한 패널에, 실행 버튼을 그 아래 16px 간격에 둔다. [Gemini 공개 가이드](https://github.com/VoltAgent/awesome-design-md/blob/main/design-md/gemini/DESIGN.md) |
| **Grok Build**는 CLI 실행 경로, **Grok**은 모델 계열이다. 하네스는 어댑터를 통해 호출한다. | **xAI**는 참고 브랜드다. 색의 사용을 줄이는 구성을 적용해 결과를 중립 패널에 표시하고, 실행 버튼과 상태에만 공통 강조색과 상태색을 쓴다. [xAI 공개 가이드 소개](https://getdesign.md/x.ai/design-md) |
| **GitHub Copilot CLI**는 실행 경로다. 하네스의 검수 어댑터 계약은 모델을 지정하지 않으며, 실제 호출은 사용자 어댑터의 인자와 설정에 따른다. | **GitHub**는 참고 브랜드다. 얇은 구분선으로 표의 행을 나누고, 요청 ID와 수치의 열을 정렬한다. 상태 표시에는 공통 색과 텍스트를 함께 쓴다. [GitHub 공개 가이드](https://github.com/VoltAgent/awesome-design-md/blob/main/design-md/github/DESIGN.md) |
| **Ollama**는 로컬 런타임이다. 하네스는 업무에 따라 `qwen3.5:4b`, `gemma3:1b`, `gemma4:latest`, `gemma4:26b-a4b-it-qat`, `gemma4:12b`, `bonsai-2:27b`, `ornith-1.5:9b`를 쓴다. | **Ollama 제품**의 문서 중심 구성을 참고한다. 모델 태그나 실행 명령은 짧은 고정폭 블록 하나로 표시한다. 로컬 모델에 UI 초안이나 검수를 요청할 때는 작업에 필요한 공통 토큰과 상태 문구를 입력에 함께 넣고, 결과를 같은 수치와 문구로 대조한다. [Ollama 공개 가이드 소개](https://getdesign.md/ollama/design-md) · [업무별 태그](docs/setup.md#ollama) |

## 실행기에서 문서 열기

저장소 편집 세션에서는 위 적용 조건을 충족한 요청에 루트의 `DESIGN.md` 경로를 제공한다. 아래는 각 도구의 기본 지침 경로와 이 저장소에서의 연결이다.

- **Codex**는 기본적으로 `AGENTS.md` 또는 `AGENTS.override.md`를 탐색하고, **Claude Code**는 `CLAUDE.md`와 프로젝트 규칙을 불러온다. 이 저장소에서는 요청에 `DESIGN.md`를 지정하면 된다. [Codex 지침 탐색](https://developers.openai.com/codex/guides/agents-md) · [Claude Code 프로젝트 지침](https://code.claude.com/docs/en/memory)
- **OpenCode**의 저장소 설정은 `instructions`로 아래 진입 문서를 지정한다. 진입 문서에는 명시 요청에만 적용되는 참조가 있다. 기존 `local-workloads`와 `order-payment-reconciliation` 스킬은 각각 파일 기반 업무와 주문·입금 대조에 사용한다. [OpenCode 지침 탐색](https://opencode.ai/docs/instructions) · [하네스 진입 문서](skills/local-workloads/entrypoint.md)
- **Antigravity CLI**는 `AGENTS.md`, `GEMINI.md`, `.agents/rules/`를, **Grok Build CLI**는 `AGENTS.md` 계열과 `.grok/rules/` 등을 탐색한다. **Copilot CLI**는 `.github/copilot-instructions.md`와 `AGENTS.md` 등의 지침을 탐색한다. 세 도구 모두 저장소 편집 세션에서 요청에 `DESIGN.md`를 지정하면 된다. 하네스의 로그 검수 어댑터는 임시 작업 디렉터리에서 검수 JSON을 전달한다. [Antigravity 규칙](https://antigravity.google/docs/rules/?tab=ide) · [Grok Build 규칙](https://docs.grok.com/build/features/project-rules) · [Copilot CLI 지침](https://docs.github.com/en/copilot/how-tos/copilot-cli/customize-copilot/add-custom-instructions) · [하네스 어댑터](docs/setup.md#로그-검수-어댑터)
- **Ollama**의 하네스 호출은 `/api/generate`의 프롬프트 또는 `/api/chat`의 메시지를 전달한다. 디자인을 명시 요청한 별도 UI 작업에서 Ollama를 쓸 때는 필요한 규칙을 요청 본문에 포함한다. [Ollama 생성 API](https://docs.ollama.com/api/generate) · [Ollama 채팅 API](https://docs.ollama.com/api/chat)

import unittest

from local_ai_harness.design_guidance import select_design_guidance
from tests.support import ROOT


class DesignGuidanceSelector(unittest.TestCase):
    def test_selects_for_explicit_design_guidance_requests(self):
        for prompt in (
            "프론트엔드 디자인 지침을 정해 로그 검수 화면을 설계해 줘.",
            "`DESIGN.md`를 적용해 검수 결과 화면을 다듬어 줘.",
            "Please provide frontend design guidance for the log review page.",
            "Apply `DESIGN.md` to the retry button styling.",
            "Please follow DESIGN.md.",
            "DESIGN.md에 맞춰 화면을 고쳐줘",
            "UI 디자인 지침에 따라 수정해 줘",
            "Apply our DESIGN.md to the page",
        ):
            with self.subTest(prompt=prompt):
                self.assertEqual(select_design_guidance(prompt), ROOT / "DESIGN.md")

    def test_skips_routine_fixes_and_non_requests(self):
        for prompt in (
            "로그 파서의 빈 줄 처리를 수정해 줘.",
            "`Results.tsx`에서 재시도 버튼이 두 번 호출되는 버그를 고쳐 줘.",
            "Fix the Markdown parser when it reads DESIGN.md.",
            "Fix the retry button, but do not apply DESIGN.md.",
            "DESIGN.md를 적용하지 말고 버튼 버그를 고쳐 줘.",
            "Apply DESIGN.md.bak to the results page.",
            "DESIGN.md를 적용해서는 안 돼. 버튼 버그만 고쳐",
            "You should not apply DESIGN.md.",
            "DESIGN.md를 적용해선 안 돼.",
            "DESIGN.md를 적용해서도 안 돼.",
            "프론트엔드 디자인 지침이 필요 없어",
            "Do not ever apply DESIGN.md.",
        ):
            with self.subTest(prompt=prompt):
                self.assertIsNone(select_design_guidance(prompt))

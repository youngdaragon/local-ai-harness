import unittest
from unittest.mock import patch

from local_ai_harness.tasks import codegen
from local_ai_harness.providers.transports import InputError


class PythonCodegen(unittest.TestCase):
    def test_instructions_preserve_utf8_specification(self):
        spec = "함수 인사()를 정의하세요.\n  문자열 '안녕'을 반환하세요.\n"
        self.assertEqual(codegen.instructions({"task": "codegen", "text": spec}), spec)

    def test_normalizes_source_and_standalone_markdown_fence(self):
        source = 'def 인사():\n    return "안녕"\n'
        for content in (source, f"\n```Python\r\n{source}```  \n", f"```\n{source}```"):
            with self.subTest(content=content):
                self.assertEqual(codegen.normalize_source(content), source)

    def test_rejects_invalid_source_and_extraneous_markdown(self):
        for content in ("", "  \n", "```python\n\n```", "return 42", "    x = 42",
                        "def answer(:\n    return 42", "x = 1\x00",
                        "Example:\n```python\nx = 1\n```", "```py\nx = 1\n```\n```py\ny = 2\n```"):
            with self.subTest(content=content):
                self.assertIsNone(codegen.normalize_source(content))

    def test_validation_does_not_execute_top_level_source(self):
        source = "raise RuntimeError('syntax validation must not execute source')\n"
        self.assertEqual(codegen.normalize_source(source), source)

    def test_rejects_python_syntax_newer_than_311(self):
        self.assertIsNone(codegen.normalize_source("type Alias = int"))
        self.assertIsNone(codegen.normalize_source('f"{"new in 3.12"}"'))

    def test_requires_a_python_311_interpreter(self):
        with patch("local_ai_harness.tasks.codegen.version_info", (3, 14)):
            with self.assertRaisesRegex(InputError, "python_3_11_required"):
                codegen.normalize_source("type Alias = int")

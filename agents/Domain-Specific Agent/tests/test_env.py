import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from domain_specific_agent import GeminiClient, GeminiError
from domain_specific_agent.settings import DEFAULT_ENV, read_settings

class TestEnv(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.env_file = Path(self.tmp.name) / ".env"

    def write(self, content):
        self.env_file.write_text(content, encoding="utf-8-sig")

    def test_reads_env_file_and_quotes(self):
        self.write('# example\nGEMINI_API_KEY="fake-key"\nGEMINI_MODEL=gemini-test # comment\n')
        with patch.dict(os.environ, {}, clear=True):
            client = GeminiClient(env_path=self.env_file)
        self.assertEqual(client.api_key, "fake-key")
        self.assertEqual(client.model, "gemini-test")

    def test_override_precedence(self):
        self.write("GEMINI_API_KEY=file-key\nGEMINI_MODEL=gemini-file")
        with patch.dict(os.environ, {"GEMINI_API_KEY":"process-key","GEMINI_MODEL":"gemini-process"}, clear=True):
            client = GeminiClient(env_path=self.env_file)
            explicit = GeminiClient("gemini-explicit", "explicit-key", env_path=self.env_file)
        self.assertEqual((client.api_key,client.model), ("process-key","gemini-process"))
        self.assertEqual((explicit.api_key,explicit.model), ("explicit-key","gemini-explicit"))

    def test_no_mutation_and_no_unknown_settings(self):
        self.write("GEMINI_API_KEY=fake-key\nUNRELATED=other\n")
        with patch.dict(os.environ, {}, clear=True):
            result=read_settings(self.env_file)
            self.assertNotIn("GEMINI_API_KEY",os.environ)
            self.assertNotIn("UNRELATED",result)

    def test_missing_key_or_placeholder(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(GeminiError,"Open .env"):
                GeminiClient(env_path=self.env_file)
            self.write("GEMINI_API_KEY=your_api_key_here")
            with self.assertRaisesRegex(GeminiError,"Open .env"):
                GeminiClient(env_path=self.env_file)

    def test_invalid_quote_does_not_expose_key(self):
        self.write('GEMINI_API_KEY="secret-without-end')
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(GeminiError) as error:
                GeminiClient(env_path=self.env_file)
        self.assertNotIn("secret-without-end",str(error.exception))

    def test_default_is_package_root_not_current_working_dir(self):
        self.assertEqual(DEFAULT_ENV.name,".env")
        self.assertTrue(DEFAULT_ENV.is_absolute())
        self.assertEqual(DEFAULT_ENV.parent,Path(__file__).resolve().parent.parent)

if __name__=="__main__":
    unittest.main()


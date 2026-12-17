import ast
import unittest

from src.kaggle_client import _choose_kernel, _make_code, _urls


class KaggleClientTests(unittest.TestCase):
    def test_url(self):
        source = "https://example.kaggle.net/session/path?token=TEST_ONLY"
        self.assertEqual(_urls(source), "https://example.kaggle.net/session/path/api/sessions?token=TEST_ONLY")
        self.assertEqual(_urls(source, "abc-123"), "wss://example.kaggle.net/session/path/api/kernels/abc-123/channels?token=TEST_ONLY")

    def test_kernel_selection(self):
        self.assertEqual(_choose_kernel([{"path": "__notebook_source__.ipynb", "kernel": {"id": "abc"}}]), "abc")
        with self.assertRaises(RuntimeError):
            _choose_kernel([])

    def test_input_is_literal_not_executable(self):
        question = "أين؟'); print('not code') #\n"
        tree = ast.parse(_make_code(question))
        call = next(node for node in ast.walk(tree) if isinstance(node, ast.Call) and getattr(node.func, 'id', None) == 'murad_remote_predict')
        self.assertEqual(ast.literal_eval(call.args[0]), question)
        self.assertEqual(len(tree.body), 2)

    def test_no_insecure_url(self):
        with self.assertRaises(ValueError):
            _urls("http://example.kaggle.net/?token=secret")


if __name__ == "__main__":
    unittest.main()

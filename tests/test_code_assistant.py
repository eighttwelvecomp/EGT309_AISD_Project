import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from src.code_assistant import AssistantError, CodeAssistant, _NoRedirect


class AssistantTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.config = Path(self.temp.name) / 'assistant.yaml'
        self.config.write_text('endpoint: https://provider.example/v1/chat/completions\nmodel: test-model\n')
        self.client = CodeAssistant(self.config, api_key='test-key')

    def response(self, content):
        return io.BytesIO(json.dumps({'choices': [{'message': {'content': content}}]}).encode())

    def test_chat_request_and_history(self):
        with patch.object(self.client._opener, 'open', return_value=self.response('Explanation')) as send:
            self.assertEqual(self.client.chat('Explain CV'), 'Explanation')
            req = send.call_args.args[0]
            payload = json.loads(req.data)
            self.assertEqual(payload['model'], 'test-model')
            self.assertEqual(payload['messages'][-1]['content'], 'Explain CV')
            self.assertEqual(req.get_header('Authorization'), 'Bearer test-key')
            self.assertNotIn('test-key', req.data.decode())
        self.assertEqual(len(self.client.history), 2)
        self.client.clear()
        self.assertEqual(self.client.history, [])

    def test_completion_does_not_execute_or_change_history(self):
        with patch.object(self.client._opener, 'open', return_value=self.response('```python\n    return 1\n```')):
            self.assertEqual(self.client.complete('def example():'), '    return 1')
        self.assertEqual(self.client.history, [])

    def test_error_is_safe_and_does_not_pollute_history(self):
        error = urllib.error.HTTPError(self.client.endpoint, 401, 'test-key', {}, None)
        with patch.object(self.client._opener, 'open', side_effect=error):
            with self.assertRaises(AssistantError) as caught:
                self.client.chat('hello')
        self.assertNotIn('test-key', str(caught.exception))
        self.assertIn('401', str(caught.exception))
        self.assertEqual(self.client.history, [])

    def test_timeout(self):
        with patch.object(self.client._opener, 'open', side_effect=TimeoutError):
            with self.assertRaises(AssistantError):
                self.client.chat('hello')

    def test_invalid_responses(self):
        for body in [b'not json', b'{}', b'{"choices": []}', b'{"choices":[{"message":{"content":null}}]}']:
            with self.subTest(body=body), patch.object(self.client._opener, 'open', return_value=io.BytesIO(body)):
                with self.assertRaises(AssistantError):
                    self.client.chat('hello')

    def test_history_is_bounded(self):
        with patch.object(self.client, '_ask', return_value='reply'):
            for i in range(7):
                self.client.chat(str(i))
        self.assertEqual(len(self.client.history), 8)
        self.assertEqual(self.client.history[0]['content'], '3')

    def test_invalid_input_sends_nothing(self):
        with patch.object(self.client, '_ask') as send:
            for text in ['', ' ', 'x' * 24001]:
                with self.assertRaises(AssistantError):
                    self.client.chat(text)
            send.assert_not_called()

    def test_endpoint_and_config_validation(self):
        for endpoint in ['http://remote.example/chat', 'https://user:secret@remote.example/chat', '']:
            self.config.write_text(f'endpoint: "{endpoint}"\nmodel: test\n')
            with self.assertRaises(AssistantError):
                CodeAssistant(self.config, api_key='test-key')
        with self.assertRaises(AssistantError):
            CodeAssistant(Path(self.temp.name) / 'absent.yaml')

    def test_redirect_blocked(self):
        self.assertIsNone(_NoRedirect().redirect_request(None, None, 302, '', {}, 'https://other.example'))

    def test_widget_controls(self):
        from src.code_assistant import show_assistant
        with patch('IPython.display.display'), patch.object(self.client, '_ask', return_value='Test reply'):
            tabs = show_assistant(self.client)
            chat = tabs.children[0]
            chat.children[0].value = 'Explain CV'
            chat.children[1].children[0].click()
            self.assertEqual(len(self.client.history), 2)
            self.assertFalse(chat.children[1].children[0].disabled)
            chat.children[1].children[1].click()
            self.assertEqual(self.client.history, [])
            tabs.close()


if __name__ == '__main__':
    unittest.main()

import json
import unittest
from unittest.mock import patch

import coach
from coach import CoachConsultation, OLLAMA_CONTEXT_WINDOW


class _FakeResponse:
  def __enter__(self):
    return self

  def __exit__(self, *_args):
    return False

  def __iter__(self):
    yield b'{"message":{"content":"ok"}}\n'

  def read(self):
    return b'{"message":{"content":"ok"}}'


class TestOllamaContext(unittest.TestCase):
  def test_streaming_and_non_streaming_requests_set_context(self):
    consultation = CoachConsultation(
        backend="ollama", model_name="gemma4:31b"
    )
    messages = [{"role": "user", "content": "Generate a coaching report."}]

    for streaming in (False, True):
      with self.subTest(streaming=streaming):
        payloads = []

        def fake_urlopen(request, timeout):
          payloads.append(json.loads(request.data.decode("utf-8")))
          return _FakeResponse()

        with patch.object(coach, "urlopen", side_effect=fake_urlopen):
          if streaming:
            result = "".join(consultation._stream_ollama(messages))
          else:
            result = consultation._request_ollama_chat(messages)

        self.assertEqual(result, "ok")
        self.assertEqual(
            payloads[0]["options"]["num_ctx"], OLLAMA_CONTEXT_WINDOW
        )

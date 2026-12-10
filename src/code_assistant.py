import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import yaml

PROJECT_CONTEXT = """Help with our Python predictive-maintenance project.
Explain code, errors and ML concepts clearly. Suggest code without running it.
Use only the supplied text; do not invent results or ask for API keys.
"""

class AssistantError(RuntimeError):
    """A configuration or API problem safe to display in the notebook."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # Never forward credentials to a redirected host.


class CodeAssistant:
    def __init__(self, config_path="assistant_config.yaml", api_key=None):
        path = Path(config_path)
        if not path.exists():
            raise AssistantError("Copy assistant_config.example.yaml to assistant_config.yaml and set endpoint/model first.")
        try:
            self.cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            raise AssistantError("Could not read assistant_config.yaml. Check its YAML format.") from None
        if not isinstance(self.cfg, dict):
            raise AssistantError("Assistant configuration must be a YAML mapping.")
        self.endpoint = str(self.cfg.get("endpoint", "")).strip()
        self.model = str(self.cfg.get("model", "")).strip()
        parsed = urllib.parse.urlsplit(self.endpoint)
        local = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        if (not parsed.hostname or parsed.username or parsed.password or parsed.query
                or parsed.fragment or not (parsed.scheme == "https" or (local and parsed.scheme == "http"))):
            raise AssistantError("Use a full HTTPS endpoint (HTTP is allowed only for localhost). Do not put credentials in the URL.")
        if not self.model or self.model.startswith("YOUR_"):
            raise AssistantError("Set model to a model ID supported by your API provider.")
        self.api_key = api_key or os.getenv("AISD_ASSISTANT_API_KEY", "")
        if not self.api_key and not local:
            raise AssistantError("Enter your API key in the notebook password prompt or set AISD_ASSISTANT_API_KEY.")
        self.token_parameter = self.cfg.get("token_parameter", "max_tokens")
        if self.token_parameter not in {"max_tokens", "max_completion_tokens"}:
            raise AssistantError("token_parameter must be max_tokens or max_completion_tokens.")
        self.history = []
        self._opener = urllib.request.build_opener(_NoRedirect)

    @staticmethod
    def _check_text(text):
        if not isinstance(text, str) or not text.strip():
            raise AssistantError("Enter a question or code first.")
        if len(text) > 24000:
            raise AssistantError("Please shorten this input to 24,000 characters or fewer.")
        return text.strip()

    def _ask(self, messages, token_limit):
        payload = {"model": self.model, "messages": messages,
                   self.token_parameter: token_limit}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        request = urllib.request.Request(self.endpoint, data=json.dumps(payload).encode(),
                                         headers=headers, method="POST")
        try:
            with self._opener.open(request, timeout=60) as response:
                result = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            hints = {400: "Check model, endpoint and token_parameter compatibility.",
                     401: "Check your API key.", 403: "Check model/account permissions.",
                     404: "Check the full endpoint URL and model ID.",
                     429: "Check API quota/billing or wait before trying again."}
            raise AssistantError(f"API returned HTTP {exc.code}. " + hints.get(exc.code, "Try again later or check your provider.")) from None
        except (urllib.error.URLError, TimeoutError, OSError):
            raise AssistantError("Cannot reach the API or the request timed out. Check your connection and endpoint.") from None
        except (ValueError, UnicodeError):
            raise AssistantError("API returned invalid JSON. Check that this is a chat-completions endpoint.") from None
        try:
            text = result["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise AssistantError("Unexpected response: expected choices[0].message.content.") from None
        if not isinstance(text, str) or not text.strip():
            raise AssistantError("The API returned no text. Check model support or increase the response token limit.")
        return text.strip()

    def chat(self, question):
        """Keep up to four successful exchanges in memory; failures do not enter history."""
        question = self._check_text(question)
        messages = [{"role": "system", "content": PROJECT_CONTEXT}] + self.history + [
            {"role": "user", "content": question}]
        reply = self._ask(messages, int(self.cfg.get("chat_max_tokens", 1500)))
        self.history = (self.history + [{"role": "user", "content": question},
                                       {"role": "assistant", "content": reply}])[-8:]
        return reply

    def complete(self, code_before, code_after=""):
        """Suggest code at a cursor. Does not execute, insert, or save it."""
        before = self._check_text(code_before)
        self._check_text(before + "\n" + code_after)
        prompt = ("Return ONLY Python code to insert at the cursor, without markdown fences. "
                  "Do not repeat surrounding code.\nBEFORE CURSOR:\n" + before +
                  "\nAFTER CURSOR:\n" + code_after)
        text = self._ask([{"role": "system", "content": PROJECT_CONTEXT},
                          {"role": "user", "content": prompt}],
                         int(self.cfg.get("complete_max_tokens", 600)))
        lines = text.splitlines()
        if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1])
        return text

    def clear(self):
        """Clear local conversation history (does not delete provider-side records)."""
        self.history.clear()


def show_assistant(assistant):
    """Display chatbot and explicit autocomplete controls in JupyterLab."""
    import ipywidgets as w
    from IPython.display import display

    question = w.Textarea(placeholder="Ask about code, an error, CV, precision or recall...",
                          layout=w.Layout(width="100%", height="100px"))
    before = w.Textarea(placeholder="Python code before cursor", layout=w.Layout(width="100%", height="140px"))
    after = w.Textarea(placeholder="Code after cursor (optional)", layout=w.Layout(width="100%", height="80px"))
    ask, complete, clear = w.Button(description="Send question"), w.Button(description="Suggest code"), w.Button(description="Clear chat")
    chat_output, code_output = w.Output(), w.Output()

    def run(button, output, action):
        ask.disabled = complete.disabled = True
        try:
            with output:
                print(action())  # Plain text avoids rendering provider HTML.
                print()
        except AssistantError as exc:
            with output:
                print(str(exc))
        finally:
            ask.disabled = complete.disabled = False

    def send(_):
        def action():
            reply = assistant.chat(question.value)
            text = "You: " + question.value + "\n\nAssistant: " + reply
            question.value = ""
            return text
        run(ask, chat_output, action)

    def suggest(_):
        code_output.clear_output()
        run(complete, code_output, lambda: assistant.complete(before.value, after.value))

    def reset(_):
        assistant.clear()
        chat_output.clear_output()

    ask.on_click(send)
    complete.on_click(suggest)
    clear.on_click(reset)
    tabs = w.Tab(children=[w.VBox([question, w.HBox([ask, clear]), chat_output]),
                           w.VBox([before, after, complete, code_output])])
    tabs.set_title(0, "Coding chat")
    tabs.set_title(1, "Code suggestion")
    display(tabs)
    return tabs
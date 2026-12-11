# AISD coding assistant

This so for the model part what should i input model: "YOUR_MODEL_ID"feature adds a coding chatbot and explicit code-completion suggestions to JupyterLab. It is a development aid, separate from maintenance prediction. It does not execute suggestions, modify project files, train models, or change scores.

## Setup

1. Copy `assistant_config.example.yaml` to `assistant_config.yaml` in the project root. Fill in your provider's full **chat-completions endpoint URL** and supported **model ID**. Use an OpenAI-compatible API with text responses in `choices[0].message.content`. Provider-specific APIs with a different response format are not supported.
2. Obtain an API key from that provider. API access may require separate billing or credits; a ChatGPT subscription alone does not provide API credits. Never paste keys into code cells, chat questions, screenshots or GitHub.
3. For Docker, run `docker compose up --build eda` from the project root. Open `http://localhost:8888/lab`, then `code_assistant.ipynb`. The existing project volume makes your local config available; it is excluded from the image build and Git. No extra Dockerfile is required.
4. For local Jupyter, install the project requirements (or `pip install pyyaml ipywidgets` in your existing environment), then open the notebook with JupyterLab.
5. Run the notebook cells in order. Enter the key in the hidden password prompt. Use **Coding chat** or **Code suggestion**. Code suggestions are displayed for review and manual copying, not automatically inserted into the editor.

Optional: set `AISD_ASSISTANT_API_KEY` in the notebook process environment instead of using the prompt. A host environment variable is not automatically forwarded into Docker. For a compatible service on localhost, a key is optional. Inside Docker, localhost refers to the container; use a reachable HTTPS provider or configure container networking appropriately.

## What is sent

Only your explicit questions/code, a short built-in project description, and up to four previous successful chat exchanges are sent to the configured provider. Files, the dataset and notebook contents are not automatically read or uploaded. Only send content you intend to share. Restart the kernel to remove the in-memory key; Clear chat removes local history, not provider-side records. Clear notebook outputs before sharing if you displayed private content.

The built-in description is background, not live access to your project. Paste a relevant snippet when asking about an implementation. Answers can be wrong: check code and explanations before using them. Do not use generated responses as evidence for model performance.

## Demonstration for class

- Ask: "Explain five-fold cross-validation for our 80,000 training rows."
- Ask: "What is the difference between precision and recall in maintenance classification?"
- Paste a small pipeline snippet and ask what each step does.
- In Code suggestion, enter `def calculate_recall(tp, fn):` followed by an indented comment asking to handle a zero denominator. Review the suggested body.
- Explain that the assistant uses an external language-model API; your maintenance classifiers are separate sklearn models. This is a project-specific API integration, not a language model trained by your team.

## Troubleshooting

- Missing configuration: create `assistant_config.yaml` next to `config.yaml`.
- HTTP 401/403: check key/account permissions. HTTP 429: quota, billing or rate limit.
- HTTP 400/404: check endpoint/model; change `token_parameter` to `max_completion_tokens` if required by your model. This adapter intentionally omits temperature for broader compatibility.
- Empty response: increase the token limit or choose a supported text chat model.
- Widgets missing: install `ipywidgets` in the notebook kernel environment; for Docker rebuild the image.

## Verification

Run `python -m unittest discover -s tests -p 'test_code_assistant.py' -v`.
Tests use simulated API responses and do not consume credits. No real provider request was performed in the supplied build because no endpoint/model/key was provided. Complete one live chat and one code suggestion with your own account before demonstrating.

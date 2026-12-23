# Architecture (inventory baseline)

Baseline: 3bf87f07455fccdb1665f381867d36249d2ebced

- `conversation.py`: orchestrates alternating model turns, as described in README.
- `ollama_client.py`: client for local or remote Ollama HTTP server.
- `openai_client.py`: optional OpenAI API client.
- `requirements.txt`: Python dependency list.

## Portability
The local Ollama path provides a potential route to work without an OpenAI account, provided Ollama and compatible models are available. This is a design capability, not a verified outage test.

## Verification gaps
Inspect exact client interfaces, dependency versions, error handling and security boundaries before modifying the architecture. Avoid sending private prompts or credentials to remote models.

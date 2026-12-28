# LLM provider compatibility

Thinking is disabled per server family with a mapping from the configured `llm_thinking_control` value to the provider-specific request field: no field for `unsupported`, `reasoning_effort: none`, `reasoning_effort: minimal`, OpenRouter's nested `reasoning.effort: none`, or `chat_template_kwargs.enable_thinking: false`. These fields are merged into `extra_body` for calls that disable thinking.

When `llm_token_limit_field` is `max_tokens`, the token limit is sent through `extra_body` and `max_completion_tokens` is left unset. ChatOpenAI otherwise rewrites its token-limit argument to `max_completion_tokens`, which some OpenAI-compatible servers reject. `llm_rewrite_model` is retained as an optional setting for compatibility with existing `.env` files even though the current application does not use that setting.

The `probe_llm.py` script probes Gemini-specific thinking fields under a nested `extra_body` key because Google documents them there: the outer key is the OpenAI SDK argument and the inner key is the JSON field. Bearer authorization is only added when `OLLAMA_API_KEY` is set, which is needed when talking to `https://ollama.com` directly.

"""Replacement for fmsr_agent/utils/model_inference.py (rebuttal runs, ARR #4361).

The failure-mode (FMSR) tools build LangChain chains on ChatWatsonx (Llama-3.3-70B), which
needs a watsonx key. With LLM_BACKEND=tokenrouter, langchain_watsonx_llm() returns a minimal
LangChain chat model that sends the same chat messages to TokenRouter through tr_chat()
(appended to reactxen.utils.model_inference by entrypoint_rebuttal.sh), so FMSR calls are
logged with the other calls. Without LLM_BACKEND=tokenrouter, the original code runs.
"""

import os

from dotenv import load_dotenv

load_dotenv()


def _original_langchain_watsonx_llm(model_id, decoding_method, max_new_tokens, min_new_tokens, stop):
    from langchain_ibm import ChatWatsonx
    parameters = {"max_tokens": max_new_tokens, "stop": stop, "temperature": 0.0}
    return ChatWatsonx(model_id=model_id, url=os.environ["WATSONX_URL"],
                       project_id=os.environ["WATSONX_PROJECT_ID"], params=parameters,
                       api_key=os.environ["WATSONX_APIKEY"])


def langchain_watsonx_llm(model_id="meta-llama/llama-3-3-70b-instruct", decoding_method=None,
                          max_new_tokens=10000, min_new_tokens=0, stop=None):
    if os.getenv("LLM_BACKEND", "").lower() != "tokenrouter":
        return _original_langchain_watsonx_llm(model_id, decoding_method, max_new_tokens,
                                               min_new_tokens, stop)

    from typing import Any, List, Optional
    from langchain_core.language_models.chat_models import SimpleChatModel
    from langchain_core.messages import BaseMessage

    role_of = {"human": "user", "ai": "assistant", "system": "system"}

    class TokenRouterChat(SimpleChatModel):
        max_tokens: int = max_new_tokens
        default_stop: Optional[List[str]] = stop

        @property
        def _llm_type(self) -> str:
            return "tokenrouter-chat"

        def _call(self, messages: List[BaseMessage], stop: Optional[List[str]] = None,
                  run_manager: Any = None, **kwargs: Any) -> str:
            from reactxen.utils.model_inference import tr_chat
            msgs = [{"role": role_of.get(m.type, "user"), "content": str(m.content)} for m in messages]
            out = tr_chat(msgs, temperature=0.0, max_tokens=self.max_tokens,
                          stop=stop or self.default_stop)
            return out.get("generated_text", "")

    return TokenRouterChat()

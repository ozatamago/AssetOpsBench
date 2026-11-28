# =====================================================================================
# Rebuttal override (ARR #4361). Active only when LLM_BACKEND=tokenrouter.
# Routes every watsonx_llm call to an OpenAI-compatible TokenRouter model and replaces
# watsonx token counting, which needs a watsonx key. With LLM_BACKEND unset, the original
# functions above run unchanged.
#   TOKENROUTER_API_KEY   key (from .env.local; never printed)
#   TOKENROUTER_MODEL     default deepseek/deepseek-v4.1-flash-1017-free
#   TOKENROUTER_THINKING  "0" (default) sends thinking={"type":"disabled"}
#   LLM_CALL_LOG          JSONL file; one line per call with API-reported token usage
#   CURRENT_QID           set by the runners so each call can be tied to a scenario
# =====================================================================================
if os.getenv("LLM_BACKEND", "").lower() == "tokenrouter":
    import json as _json
    import time as _time
    import inspect as _inspect
    import urllib.request as _urlreq
    import urllib.error as _urlerr

    _TR_URL = os.getenv("TOKENROUTER_URL", "https://api.tokenrouter.com/v1/chat/completions")
    _TR_MODEL = os.getenv("TOKENROUTER_MODEL", "deepseek/deepseek-v4.1-flash-1017-free")
    _TR_KEY = os.getenv("TOKENROUTER_API_KEY", "")
    _TR_THINKING = os.getenv("TOKENROUTER_THINKING", "0") == "1"
    _CALL_LOG = os.getenv("LLM_CALL_LOG", "")
    _COMPLETION_SYSTEM = (
        "You are a raw text-completion engine. The user message is a document that ends mid-way. "
        "Output ONLY the text that should come next, continuing exactly from the last character. "
        "Do not repeat the document, do not add commentary, and follow the document's format.")

    def _tr_caller():
        for fr in _inspect.stack()[2:8]:
            fn = fr.filename
            if not fn.endswith("model_inference.py"):
                return f"{os.path.basename(fn)}:{fr.function}"
        return "unknown"

    # Rate limits (HTTP 429) on the free model must not turn into failed calls, because a failed
    # critic or executor call changes the run's outcome. Retry patiently (default: up to ~1 hour
    # per call) and log every retry so the run's waiting time can be audited.
    _TR_MAX_WAIT = float(os.getenv("TOKENROUTER_MAX_WAIT_S", "3600"))

    def _tr_log_retry(reason):
        if _CALL_LOG:
            try:
                with open(_CALL_LOG + ".retries", "a", encoding="utf-8") as f:
                    f.write(_json.dumps({"ts": _time.time(), "qid": os.getenv("CURRENT_QID", ""),
                                         "reason": reason[:200]}) + "\n")
            except Exception:
                pass

    def _tr_post(body):
        data = _json.dumps(body).encode()
        last, waited, a = None, 0.0, 0
        while True:
            req = _urlreq.Request(_TR_URL, data=data, method="POST", headers={
                "Authorization": f"Bearer {_TR_KEY}", "Content-Type": "application/json"})
            try:
                with _urlreq.urlopen(req, timeout=600) as r:
                    return _json.loads(r.read())
            except _urlerr.HTTPError as e:
                last = f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}"
                if e.code not in (408, 409, 425, 429, 500, 502, 503, 504):
                    break
            except Exception as e:
                last = repr(e)
            _tr_log_retry(last)
            delay = min(120, 5 * 2 ** min(a, 5))
            if waited + delay > _TR_MAX_WAIT:
                break
            _time.sleep(delay)
            waited += delay
            a += 1
        raise RuntimeError(f"TokenRouter call failed after {waited:.0f}s of retries: {last}")

    def watsonx_llm(prompt, model_id=8, decoding_method="greedy", temperature=0.0,
                    max_tokens=8192, n=1, stop=None, seed=None, is_system_prompt=False,
                    reasoning_effort=None, **kwargs):
        # watsonx_llm is a text-completion call (the prompt is continued, e.g. after "Action 2:").
        # Chat models answer instead of continuing, which breaks the ReAct format, so a system
        # message asks for a raw continuation. TOKENROUTER_COMPLETION_MODE=0 turns this off.
        msgs = [{"role": "user", "content": prompt}]
        if os.getenv("TOKENROUTER_COMPLETION_MODE", "1") == "1":
            msgs.insert(0, {"role": "system", "content": _COMPLETION_SYSTEM})
        return tr_chat(msgs, temperature=temperature, max_tokens=max_tokens, stop=stop, seed=seed)

    # Per-scenario cap and budget stop (rebuttal runs). A scenario whose input tokens reach
    # TOKENROUTER_SCENARIO_CAP stops calling the API; later calls return the watsonx-style error
    # object at no cost. When the host writes STOP_FILE (budget reached), every call does the same.
    # Both events are logged to <LLM_CALL_LOG>.events so those scenarios can be marked.
    _SCEN_CAP = int(os.getenv("TOKENROUTER_SCENARIO_CAP", "0") or 0)
    _STOP_FILE = os.getenv("TOKENROUTER_STOP_FILE", "/home/track1_result/STOP_BUDGET")
    _QID_TOK = {}
    _EVENTS_SEEN = set()

    def _tr_event(kind):
        qid = os.getenv("CURRENT_QID", "")
        if (kind, qid) in _EVENTS_SEEN or not _CALL_LOG:
            return
        _EVENTS_SEEN.add((kind, qid))
        try:
            with open(_CALL_LOG + ".events", "a", encoding="utf-8") as f:
                f.write(_json.dumps({"ts": _time.time(), "qid": qid, "event": kind,
                                     "tokens_so_far": _QID_TOK.get(qid, 0)}) + "\n")
        except Exception:
            pass

    def _tr_refused(kind):
        _tr_event(kind)
        return {"generated_text": "", "promptTokens": 0, "input_token_count": 0,
                "completionTokens": 0, "generated_token_count": 0, "reasoning_token_count": 0,
                "thinking_text": "", "finish_reason": "error", "error_type": kind,
                "error": f"call refused: {kind}", "controller_action": "ABORT_STEP"}

    def tr_chat(messages, temperature=0.0, max_tokens=8192, stop=None, seed=None):
        """Chat call shared by watsonx_llm and the FMSR LangChain model (fmsr_model_inference.py)."""
        qid = os.getenv("CURRENT_QID", "")
        if os.path.exists(_STOP_FILE):
            return _tr_refused("budget_stop")
        if _SCEN_CAP and _QID_TOK.get(qid, 0) >= _SCEN_CAP:
            return _tr_refused("scenario_cap")
        if isinstance(stop, str):
            stop = [stop]
        body = {"model": _TR_MODEL, "temperature": temperature, "max_tokens": max_tokens,
                "messages": messages}
        if stop:
            body["stop"] = [s for s in stop if s][:4]
        if seed is not None:
            body["seed"] = seed
        if not _TR_THINKING:
            body["thinking"] = {"type": "disabled"}
        t0 = _time.time()
        try:
            resp = _tr_post(body)
        except Exception as e:
            # Same shape as the 97606e8 watsonx error object, so the agents react the same way.
            print(f"Error occurred: {e}")
            return {"generated_text": "", "promptTokens": 0, "input_token_count": 0,
                    "completionTokens": 0, "generated_token_count": 0,
                    "reasoning_token_count": 0, "thinking_text": "", "finish_reason": "error",
                    "error_type": "other", "error": str(e), "controller_action": "ABORT_STEP"}
        ch = resp["choices"][0]
        text = (ch.get("message") or {}).get("content") or ""
        usage = resp.get("usage") or {}
        fin = ch.get("finish_reason")
        out = {"generated_text": text, "finish_reason": fin,
               "input_token_count": int(usage.get("prompt_tokens") or 0),
               "generated_token_count": int(usage.get("completion_tokens") or 0),
               "stop_reason": "max_tokens" if fin == "length" else "eos_token"}
        _QID_TOK[qid] = _QID_TOK.get(qid, 0) + out["input_token_count"]
        if _CALL_LOG:
            try:
                with open(_CALL_LOG, "a", encoding="utf-8") as f:
                    f.write(_json.dumps({
                        "ts": t0, "seconds": round(_time.time() - t0, 2),
                        "run_tag": os.getenv("RUN_TAG", ""), "qid": os.getenv("CURRENT_QID", ""),
                        "caller": _tr_caller(), "model": resp.get("model", _TR_MODEL),
                        "requested_model": _TR_MODEL,
                        "prompt_tokens": out["input_token_count"],
                        "completion_tokens": out["generated_token_count"],
                        "finish_reason": fin}) + "\n")
            except Exception:
                pass
        return out

    def watsonx_llm_chat(prompt, model_id=8, decoding_method="greedy", temperature=0.0,
                         max_tokens=500, n=1, stop=None, seed=None, **kwargs):
        if isinstance(prompt, list):
            prompt = "\n\n".join(m.get("content", "") if isinstance(m, dict) else str(m) for m in prompt)
        return watsonx_llm(prompt, model_id=model_id, temperature=temperature,
                           max_tokens=max_tokens, stop=stop, seed=seed)

    def count_tokens(input_text, model_id=None, upper_limit=10000000, skip_token_counting=False):
        # Approximation (about 4 characters per token). Used only for context-length checks;
        # reported token usage comes from the API (input_token_count / generated_token_count).
        if skip_token_counting:
            return 1
        if isinstance(input_text, list):
            input_text = "\n".join(map(str, input_text))
        return max(1, len(str(input_text)) // 4)

    def watsonx_count_tokens(text, model_id="mistralai/mistral-large", upper_limit=1000000):
        return count_tokens(text)

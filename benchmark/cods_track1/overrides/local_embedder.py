"""Local text embedder for the rebuttal runs (ARR #4361), used when EMBED_BACKEND=local.

Replaces the watsonx embedding model (ibm/slate-30m-english-rtrvr-v2), which needs a
watsonx key, with the open IBM model ibm-granite/granite-embedding-30m-english.
The store (traj_task_summaries.summary_vec) is re-embedded with the same model, so
queries and stored vectors share one space.

Pooling: CLS token, L2-normalized (the model card's recommended usage).
The vector is zero-padded to DB_EMBEDDING_DIM (1536), as the watsonx path did.
"""

import os

_MODEL_ID = os.getenv("LOCAL_EMBED_MODEL", "ibm-granite/granite-embedding-30m-english")
_STATE = {}


def _load():
    if "model" not in _STATE:
        import torch
        from transformers import AutoModel, AutoTokenizer
        torch.set_num_threads(int(os.getenv("LOCAL_EMBED_THREADS", "4")))
        _STATE["tok"] = AutoTokenizer.from_pretrained(_MODEL_ID)
        _STATE["model"] = AutoModel.from_pretrained(_MODEL_ID).eval()
        _STATE["torch"] = torch
    return _STATE["tok"], _STATE["model"], _STATE["torch"]


def embed(text, model_id=None):
    tok, model, torch = _load()
    db_dim = int(os.getenv("DB_EMBEDDING_DIM", "1536"))
    with torch.no_grad():
        batch = tok([str(text)], padding=True, truncation=True, max_length=512, return_tensors="pt")
        out = model(**batch)
        vec = out.last_hidden_state[:, 0]
        vec = torch.nn.functional.normalize(vec, dim=-1)[0].tolist()
    if len(vec) >= db_dim:
        return vec[:db_dim]
    return vec + [0.0] * (db_dim - len(vec))


def get_embedder():
    return embed


def model_id():
    return _MODEL_ID

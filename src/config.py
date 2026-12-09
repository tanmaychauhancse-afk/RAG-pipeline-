import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(".env"))

LLM_MODEL = os.getenv("LLM_MODEL")
E5_MODEL = os.getenv("E5_MODEL", "intfloat/e5-base-v2")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "mixedbread-ai/mxbai-rerank-xsmall-v1")
LANCE_DB = os.getenv("LANCE_DB", "./lancedb_data")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "200"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "60"))
RETRIEVAL_TOP = int(os.getenv("RETRIEVAL_TOP", "15"))
RETRIEVAL_TOP_FINAL = int(os.getenv("RETRIEVAL_TOP_FINAL", "6"))
RETRIEVAL_TOP_THRESHOLD = float(os.getenv("RETRIEVAL_TOP_THRESHOLD", "0.60"))
RETRIEVAL_MEDIAN_THRESHOLD = float(os.getenv("RETRIEVAL_MEDIAN_THRESHOLD", "0.35"))

LLM_CTX = int(os.getenv("LLM_CTX", "4096"))
LLM_THREADS = int(os.getenv("LLM_THREADS", "4"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "600"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))
LLM_FOLLOWUP_TEMPERATURE = float(os.getenv("LLM_FOLLOWUP_TEMPERATURE", "0.15"))
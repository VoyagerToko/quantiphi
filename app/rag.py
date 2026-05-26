from __future__ import annotations

from pathlib import Path
import os
import subprocess
import json
from typing import List, Dict, Any

import numpy as np
from sentence_transformers import SentenceTransformer

try:
    import hnswlib
except Exception:
    hnswlib = None

from app.config import PROJECT_ROOT


class RAGManager:
    """Simple RAG manager: builds embeddings from a dataframe and queries Ollama for answers.

    Notes:
    - Embeddings use `sentence-transformers` (all-MiniLM-L6-v2 by default).
    - Ollama is invoked via the `ollama` CLI; configure model via OLLAMA_MODEL env var.
    """

    def __init__(self, frame, embed_model: str = "all-MiniLM-L6-v2", ollama_cli: str | None = None, ollama_model: str | None = None, index_name: str | None = None):
        self.frame = frame
        self.embed_model_name = embed_model
        self.ollama_cli = ollama_cli or os.environ.get("OLLAMA_CLI", "ollama")
        self.ollama_model = ollama_model or os.environ.get("OLLAMA_MODEL", "mistral-7b")
        self.embedder = SentenceTransformer(self.embed_model_name)
        self.docs: List[Dict[str, Any]] = []
        self.embeddings: np.ndarray | None = None

        self.vdir = PROJECT_ROOT / ".vectors"
        self.vdir.mkdir(parents=True, exist_ok=True)
        self.index_name = index_name or "employee_index"
        self.index_path = self.vdir / f"{self.index_name}.bin"
        self.texts_path = self.vdir / f"{self.index_name}_texts.npy"
        self.metas_path = self.vdir / f"{self.index_name}_metas.json"

        self.hnsw_index = None
        self._build_or_load_index()

    def _row_to_text(self, row) -> str:
        parts: List[str] = []
        # Prioritize a few common columns if present
        preferred = ["Employee Name", "Employee ID", "Job Title", "Department", "Performance Score", "Notes"]
        for col in preferred:
            if col in row and not pd_isna(row[col]):
                parts.append(f"{col}: {row[col]}")

        # Fallback: include up to 10 other non-null columns
        added = set(preferred)
        for k, v in row.items():
            if k in added:
                continue
            if not pd_isna(v):
                parts.append(f"{k}: {v}")
            if len(parts) > 12:
                break

        return "\n".join(parts)

    def _build_or_load_index(self) -> None:
        # Build document texts from dataframe rows and either load or create a persistent ANN index
        try:
            rows = list(self.frame.to_dict(orient="records"))
        except Exception:
            rows = list(self.frame)

        texts: List[str] = []
        metas: List[Dict[str, Any]] = []
        for i, row in enumerate(rows):
            text = self._row_to_text(row)
            texts.append(text)
            metas.append({"index": i})

        if self.index_path.exists() and self.texts_path.exists() and self.metas_path.exists() and hnswlib is not None:
            # Load existing persistent index
            try:
                dim = self.embedder.get_sentence_embedding_dimension()
                p = hnswlib.Index(space='cosine', dim=dim)
                p.load_index(str(self.index_path))
                self.hnsw_index = p
                self.docs = []
                loaded_texts = np.load(self.texts_path, allow_pickle=True)
                with open(self.metas_path, 'r', encoding='utf-8') as fh:
                    loaded_metas = json.load(fh)
                for t, m in zip(loaded_texts.tolist(), loaded_metas):
                    self.docs.append({"text": t, "meta": m})
                return
            except Exception:
                # fall through to rebuild
                pass

        if texts:
            # compute embeddings
            embs = self.embedder.encode(texts, convert_to_numpy=True)
            self.embeddings = embs
            self.docs = [{"text": t, "meta": m} for t, m in zip(texts, metas)]

            if hnswlib is not None:
                dim = embs.shape[1]
                p = hnswlib.Index(space='cosine', dim=dim)
                p.init_index(max_elements=len(embs), ef_construction=200, M=16)
                ids = np.arange(len(embs))
                p.add_items(embs, ids)
                p.set_ef(50)
                try:
                    p.save_index(str(self.index_path))
                    np.save(self.texts_path, np.array(texts, dtype=object))
                    with open(self.metas_path, 'w', encoding='utf-8') as fh:
                        json.dump(metas, fh)
                    self.hnsw_index = p
                except Exception:
                    # ignore save errors but keep index in memory
                    self.hnsw_index = p
            else:
                # no ANN available; rely on in-memory embeddings
                self.hnsw_index = None
        else:
            self.embeddings = np.zeros((0, self.embedder.get_sentence_embedding_dimension()))
            self.docs = []
            self.hnsw_index = None

    def _most_similar(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        if (self.hnsw_index is None) and (self.embeddings is None or len(self.docs) == 0):
            return []
        q_emb = self.embedder.encode([query], convert_to_numpy=True)[0]

        if self.hnsw_index is not None:
            labels, distances = self.hnsw_index.knn_query(q_emb, k=top_k)
            results = []
            for lbl, dist in zip(labels[0].tolist(), distances[0].tolist()):
                # for cosine space, hnswlib returns distance where smaller is better; approximate score
                score = 1.0 - float(dist)
                results.append({"score": float(score), "text": self.docs[int(lbl)]["text"], "meta": self.docs[int(lbl)]["meta"]})
            return results

        # fallback: brute-force similarity using stored embeddings
        q_emb = q_emb
        sims = (self.embeddings @ q_emb) / ((np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(q_emb) + 1e-10))
        idx = np.argsort(-sims)[:top_k]
        results = []
        for i in idx:
            results.append({"score": float(sims[i]), "text": self.docs[i]["text"], "meta": self.docs[i]["meta"]})
        return results

    def query_and_answer(self, question: str, top_k: int = 3) -> Dict[str, Any]:
        hits = self._most_similar(question, top_k=top_k)
        context = "\n---\n".join([h["text"] for h in hits if h["text"]])

        prompt = (
            "You are an analyst. Use the context to answer the question concisely and show reasoning.\n"
            f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
        )

        # Try to call the Ollama CLI if available
        try:
            cmd = [self.ollama_cli, "run", self.ollama_model, "--prompt", prompt]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if proc.returncode == 0:
                answer = proc.stdout.strip() or proc.stderr.strip()
            else:
                answer = proc.stdout.strip() + "\n" + proc.stderr.strip()
        except FileNotFoundError:
            answer = "OLLAMA CLI not found. Install ollama or set OLLAMA_CLI to the path. Prompt prepared below:\n" + prompt
        except Exception as exc:
            answer = f"Error running Ollama: {exc}. Prompt prepared below:\n{prompt}"

        return {"answer": answer, "sources": hits, "prompt": prompt}


def pd_isna(x):
    try:
        import pandas as _pd

        return _pd.isna(x)
    except Exception:
        return x is None

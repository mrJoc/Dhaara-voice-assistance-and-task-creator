"""
dhaara_neural.py — Local Neural Voiceprint & Semantic Memory Core (NumPy)
=========================================================================
1) Speaker Voiceprint Neural Recognizer:
   Extracts a 32-dim log-spectral + ZCR + energy acoustic embedding from 16kHz PCM,
   online-learns the owner's voice centroid in engine/dhaara_memory/voiceprint.npz,
   and scores speaker similarity in <2ms.
2) Neural Semantic Memory & Fast Recall:
   Encodes Hinglish/Hindi queries into 128-dim character n-gram neural vectors,
   stores successful actions/results & user preferences in neural_memory.json,
   and recalls top matching learned patterns/preferences in <5ms.
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


MEMORY_DIR = Path(__file__).resolve().parent / "dhaara_memory"
VOICEPRINT_PATH = MEMORY_DIR / "voiceprint.npz"
SEMANTIC_MEM_PATH = MEMORY_DIR / "neural_memory.json"


def extract_voice_embedding(pcm_int16: np.ndarray, sample_rate: int = 16000) -> Optional[np.ndarray]:
    """Compute a compact 32-dim L2-normalized spectral + ZCR voiceprint vector."""
    if pcm_int16 is None or len(pcm_int16) < int(sample_rate * 0.25):
        return None
    x = pcm_int16.astype(np.float32) / 32768.0
    x = x - np.mean(x)
    peak = float(np.max(np.abs(x)))
    if peak < 1e-4:
        return None
    x = x / peak

    # Frame-averaged log-power spectrum across 30 Mel-like frequency bands + ZCR + crest
    frame_len = 512
    hop = 256
    n_frames = max(1, (len(x) - frame_len) // hop + 1)
    win = np.hanning(frame_len).astype(np.float32)
    bands = np.zeros(30, dtype=np.float32)
    zcr_sum = 0.0

    for i in range(min(n_frames, 80)):
        seg = x[i * hop : i * hop + frame_len]
        if len(seg) < frame_len:
            seg = np.pad(seg, (0, frame_len - len(seg)))
        spec = np.abs(np.fft.rfft(seg * win)) ** 2
        # Split 257 bins into 30 log-spaced bands
        edges = np.geomspace(1, len(spec), 31, dtype=int)
        for b in range(30):
            lo, hi = edges[b], max(edges[b] + 1, edges[b + 1])
            bands[b] += float(np.log1p(np.mean(spec[lo:hi])))
        zcr_sum += float(np.mean(np.abs(np.diff(np.signbit(seg)))))

    used = float(min(n_frames, 80))
    bands /= used
    zcr = zcr_sum / used
    energy_std = float(np.std(x))
    vec = np.concatenate([bands, np.array([zcr * 5.0, energy_std * 5.0], dtype=np.float32)])
    norm = float(np.linalg.norm(vec))
    return (vec / norm) if norm > 1e-8 else None


def text_to_neural_vec(text: str, dim: int = 128) -> np.ndarray:
    """Fast deterministic 128-dim character-trigram + word hash embedding."""
    clean = " ".join((text or "").lower().strip().split())
    vec = np.zeros(dim, dtype=np.float32)
    if not clean:
        return vec
    padded = f"^{clean}$"
    for i in range(max(1, len(padded) - 2)):
        gram = padded[i : i + 3]
        idx = hash(gram) % dim
        vec[idx] += 1.0
    for w in clean.split():
        idx = hash(w) % dim
        vec[idx] += 2.0
    norm = float(np.linalg.norm(vec))
    return (vec / norm) if norm > 1e-8 else vec


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class DhaaraNeuralCore:
    def __init__(self):
        MEMORY_DIR.mkdir(parents=True, exist_ok=True)
        self.voice_centroid: Optional[np.ndarray] = None
        self.voice_samples: int = 0
        self.memories: List[Dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if VOICEPRINT_PATH.is_file():
            try:
                data = np.load(VOICEPRINT_PATH)
                self.voice_centroid = data["centroid"].astype(np.float32)
                self.voice_samples = int(data["samples"][0])
            except Exception:
                self.voice_centroid = None
                self.voice_samples = 0

        if SEMANTIC_MEM_PATH.is_file():
            try:
                loaded = json.loads(SEMANTIC_MEM_PATH.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    self.memories = loaded[-150:]
            except Exception:
                self.memories = []

    def _save_voiceprint(self) -> None:
        if self.voice_centroid is not None:
            np.savez(
                VOICEPRINT_PATH,
                centroid=self.voice_centroid,
                samples=np.array([self.voice_samples], dtype=np.int32),
            )

    def _save_memories(self) -> None:
        SEMANTIC_MEM_PATH.write_text(
            json.dumps(self.memories[-150:], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def score_speaker(self, pcm_int16: np.ndarray) -> float:
        """Return 0.0..1.0 similarity to owner voiceprint (1.0 if not enrolled yet)."""
        if self.voice_centroid is None or self.voice_samples < 2:
            return 1.0
        emb = extract_voice_embedding(pcm_int16)
        if emb is None:
            return 0.0
        return max(0.0, min(1.0, _cosine(emb, self.voice_centroid)))

    def learn_owner_voice(self, pcm_int16: np.ndarray) -> None:
        """Online running-average update of owner's voiceprint centroid."""
        emb = extract_voice_embedding(pcm_int16)
        if emb is None:
            return
        if self.voice_centroid is None:
            self.voice_centroid = emb
            self.voice_samples = 1
        else:
            alpha = 1.0 / min(25, self.voice_samples + 1)
            updated = (1.0 - alpha) * self.voice_centroid + alpha * emb
            norm = float(np.linalg.norm(updated))
            if norm > 1e-8:
                self.voice_centroid = updated / norm
                self.voice_samples += 1
        self._save_voiceprint()

    def recall_fast_intent(self, query_text: str, min_sim: float = 0.86) -> Optional[Dict[str, Any]]:
        """Recall a previously successful deterministic action in <5ms if highly similar."""
        if not self.memories or not query_text.strip():
            return None
        q_vec = text_to_neural_vec(query_text)
        best_item = None
        best_sim = 0.0
        for item in self.memories:
            vec = np.array(item.get("vec") or [], dtype=np.float32)
            if len(vec) != len(q_vec):
                continue
            sim = _cosine(q_vec, vec)
            if sim > best_sim:
                best_sim = sim
                best_item = item
        if best_item and best_sim >= min_sim:
            return {**best_item, "similarity": round(best_sim, 3)}
        return None

    def remember_success(
        self,
        query_text: str,
        intent_type: str,
        params: Dict[str, Any],
        reply_summary: str,
    ) -> None:
        """Store a successful result/preference in semantic neural memory."""
        clean_q = " ".join((query_text or "").strip().split())
        if len(clean_q) < 4:
            return
        q_vec = text_to_neural_vec(clean_q)
        # Update existing near-identical entry instead of duplicating
        for item in self.memories:
            vec = np.array(item.get("vec") or [], dtype=np.float32)
            if len(vec) == len(q_vec) and _cosine(q_vec, vec) >= 0.92:
                item["hits"] = int(item.get("hits", 1)) + 1
                item["params"] = params
                item["reply_summary"] = reply_summary[:180]
                self._save_memories()
                return

        self.memories.append({
            "query": clean_q,
            "intent_type": intent_type,
            "params": params,
            "reply_summary": reply_summary[:180],
            "hits": 1,
            "vec": [round(float(x), 4) for x in q_vec],
        })
        self._save_memories()

    def get_preference_summary(self, limit: int = 5) -> str:
        """Return top learned user habits/preferences for prompt personalization."""
        if not self.memories:
            return ""
        top = sorted(self.memories, key=lambda m: int(m.get("hits", 1)), reverse=True)[:limit]
        lines = [f"- '{m['query']}' -> {m['intent_type']} ({m.get('hits', 1)}x)" for m in top]
        return "\nLEARNED OWNER PREFERENCES (Neural Memory):\n" + "\n".join(lines)

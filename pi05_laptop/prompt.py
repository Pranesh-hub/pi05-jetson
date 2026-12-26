"""Text side: instruction + robot state -> valid token ids, and the word embeddings kept in RAM.

The prompt text is the one LeRobot's processor_pi05.py makes. Only real tokens are returned (no padding to 200).
The state must already be normalised the way the checkpoint expects.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

MAX_TEXT = 200


class Prompt:
    BINS = np.linspace(-1, 1, 257)[:-1]

    def __init__(self, tokenizer_dir):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(str(Path(tokenizer_dir) / "tokenizer.json"))
        self.tok.no_padding()
        self.tok.no_truncation()
        self._task, self._head, self._words, self._num, self._tail = None, None, 0, {}, None

    def text(self, task: str, state: np.ndarray) -> str:
        s = np.digitize(np.asarray(state, np.float32), bins=np.linspace(-1, 1, 257)[:-1]) - 1
        task = task.strip().replace("_", " ").replace("\n", " ")
        return f"Task: {task}, State: {' '.join(map(str, s))};\nAction: "

    def slow_words(self, task: str) -> int:
        """How many tokens "<bos>Task: ..." has, up to the end of the task text"""
        return len(self.tok.encode("Task: " + task.strip().replace("_", " ").replace("\n", " ")).ids)

    def fast_ids(self, task: str, state: np.ndarray) -> list[int]:
        """The same ids as slow_ids, put together from cached pieces: the instruction (until it changes) and each number a state can contain."""
        if task != self._task:
            z = np.zeros(1, np.float32)
            full = self.tok.encode(self.text(task, z)).ids                                # "... State: 128;\nAction: "
            n = len(self.tok.encode(self.text(task, z).split("128;")[0].rstrip()).ids)
            self._head, self._words, self._task = full[:n], self.slow_words(task), task
            self._tail = self.tok.encode("x;\nAction: ").ids[2:]
        out = list(self._head)
        for s in np.digitize(np.asarray(state, np.float32), bins=self.BINS) - 1:
            s = int(s)
            if s not in self._num:
                self._num[s] = self.tok.encode(f"x {s}").ids[2:]
            out += self._num[s]
        return (out + self._tail)[:MAX_TEXT]

    def ids(self, task, state):
        return self.fast_ids(task, state)

    def words(self, task):
        return self._words if task == self._task else self.slow_words(task)

    def slow_ids(self, task: str, state: np.ndarray) -> list[int]:
        ids = self.tok.encode(self.text(task, state)).ids
        if ids[0] != 2:
            raise RuntimeError("the tokenizer did not add <bos>")
        return ids[:MAX_TEXT]


class Embeddings:
    """Rows of the 1 GB word-embedding table, read from disk when first needed and then kept. The table itself is never loaded."""

    def __init__(self, st, name, dtype=torch.float32):
        self.st, self.name, self.dtype, self.row = st, name, dtype, {}
        self.reads = 0

    def __call__(self, ids) -> torch.Tensor:
        new = [i for i in dict.fromkeys(ids) if i not in self.row]
        if new:
            self.reads += len(new)
            for i, r in zip(new, self.st.rows(self.name, new, self.dtype)):
                self.row[i] = r.clone()
        return torch.stack([self.row[i] for i in ids])

    def warm(self, prompt: Prompt, dims: int = 8) -> None:
        """Every number a state can contain, so that a new state never touches the disk."""
        for a in range(-1, 256, dims):
            t = " ".join(str(min(255, a + j)) for j in range(dims))
            self(prompt.tok.encode(f"Task: a, State: {t};\nAction: ").ids)

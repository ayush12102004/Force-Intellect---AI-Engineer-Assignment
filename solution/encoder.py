"""Mean-pooled sentence embeddings on CPU. Only index may download weights."""
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer


class Encoder:
    def __init__(self, download=False):
        self.name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        self.revision = os.getenv("EMBEDDING_REVISION", "c9745ed1d9f207416be6d2e6f8de32d1f16199bf")

        def asset(filename):
            if Path(self.name).is_dir():
                return str(Path(self.name) / filename)
            return hf_hub_download(self.name, filename, revision=self.revision,
                                   local_files_only=not download, token=False)

        self.tokenizer = Tokenizer.from_file(asset("tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(asset("onnx/model.onnx"), options,
                                            providers=["CPUExecutionProvider"])

    def encode(self, texts):
        vectors = []
        token_count = 0
        for start in range(0, len(texts), 32):
            enc = self.tokenizer.encode_batch(texts[start:start + 32])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            inputs = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
            hidden = self.session.run(None, {v.name: inputs[v.name] for v in self.session.get_inputs()})[0]
            token_count += int(mask.sum())
            pooled = (hidden * mask[:, :, None].astype(np.float32)).sum(axis=1)
            vectors.append(pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9))
        return np.vstack(vectors), token_count

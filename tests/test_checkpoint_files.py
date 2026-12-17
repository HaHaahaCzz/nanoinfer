"""Exercise the C++ checkpoint loader with tiny local files, no downloaded model needed."""

import json
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

def weights():
    rng = np.random.default_rng(42)
    yield "model.embed_tokens.weight", rng.uniform(-1, 1, (9, 7))
    yield "model.norm.weight", rng.uniform(0.5, 1.5, 7)
    yield "lm_head.weight", rng.uniform(-0.25, 0.25, (9, 7))
    # Zero projections make the residual block an identity for this loader test.
    for name, shape in [
        ("input_layernorm", (7,)), ("self_attn.q_proj", (16, 7)),
        ("self_attn.k_proj", (8, 7)), ("self_attn.v_proj", (8, 7)),
        ("self_attn.o_proj", (7, 16)), ("self_attn.q_norm", (4,)),
        ("self_attn.k_norm", (4,)), ("post_attention_layernorm", (7,)),
        ("mlp.gate_proj", (11, 7)), ("mlp.up_proj", (11, 7)), ("mlp.down_proj", (7, 11)),
    ]:
        yield f"model.layers.0.{name}.weight", np.ones(shape) if len(shape) == 1 else np.zeros(shape)


def checkpoint(tensors):
    header = {}
    data = bytearray()
    for name, array in tensors.items():
        # FP32 inside the layer. BF16 embedding and FP16 head use exactly representable values.
        dtype = "F32"
        encoded = array.astype("<f4")
        if name == "model.embed_tokens.weight":
            dtype = "BF16"
            encoded = (encoded.view("<u4") >> 16).astype("<u2")
        if name == "lm_head.weight":
            dtype = "F16"
            encoded = array.astype("<f2")
        header[name] = dict(dtype=dtype, shape=array.shape,
                            data_offsets=[len(data), len(data) + encoded.nbytes])
        data.extend(encoded.tobytes())
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    return struct.pack("<Q", len(text)) + text + data


def test(exe, directory):
    config = dict(model_type="qwen3", hidden_act="silu", hidden_size=7, vocab_size=9,
                  num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                  head_dim=4, intermediate_size=11, rms_norm_eps=0.01, rope_theta=100.0,
                  tie_word_embeddings=False)
    tensors = dict(weights())
    embedding = tensors["model.embed_tokens.weight"]
    embedding[:] = np.round(embedding * 128) / 128
    head = tensors["lm_head.weight"]
    head[:] = head.astype(np.float16)
    path = directory / "model.safetensors"
    cfg = directory / "config.json"
    ids = [8, 0, 3, 8]
    x = embedding[ids]
    hidden = x * tensors["model.norm.weight"] / np.sqrt((x*x).mean(-1, keepdims=True) + 0.01)

    def run(valid, message=""):
        cfg.write_text(json.dumps(config), encoding="utf-8")
        output = directory / "logits.bin"
        result = subprocess.run([str(exe), "--dump-qwen3", str(directory), str(output), *map(str, ids)],
                                capture_output=True)
        if not valid:
            if result.returncode != 1 or message.encode() not in result.stderr:
                raise AssertionError((message, result.returncode, result.stderr))
            return
        if result.returncode:
            raise RuntimeError(result.stderr)
        logits = np.fromfile(output, dtype="<f4").reshape(len(ids) + 1, 9)
        output.unlink()
        expected = hidden @ (embedding if config["tie_word_embeddings"] else head).T
        np.testing.assert_allclose(logits[:-1], expected, atol=5e-6)
        np.testing.assert_allclose(logits[-1], expected[-1], atol=5e-6)

    path.write_bytes(checkpoint(tensors))
    run(True)
    config["tie_word_embeddings"] = True
    run(False, "differs")
    del tensors["lm_head.weight"]
    data = checkpoint(tensors)
    path.write_bytes(data)
    run(True)
    config["num_key_value_heads"] = 3
    run(False, "attention configuration")
    config["num_key_value_heads"] = 2
    path.write_bytes(data[:-1])
    run(False, "byte range")
    path.write_bytes(data + b"x")
    run(False, "Unindexed")
    path.write_bytes(struct.pack("<Q", 2**63))
    run(False, "header length")
    duplicate = b'{"x":{}, "x":{}}'
    path.write_bytes(struct.pack("<Q", len(duplicate)) + duplicate)
    run(False, "Duplicate JSON key")
    del tensors["model.layers.0.mlp.down_proj.weight"]
    path.write_bytes(checkpoint(tensors))
    run(False, "Missing checkpoint weight")
    print("Checkpoint tests passed: mixed precision, tied/untied, invalid config and malformed files")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        test(Path(sys.argv[1]).resolve(), Path(tmp))

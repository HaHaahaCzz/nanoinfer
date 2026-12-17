"""Verify CUDA generation with a local Qwen3-0.6B FP32 Transformers reference."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
from test_checkpoint_files import checkpoint, weights


def check_padded_head(exe, directory, tokenizer):
    # Force an unreachable padding row to win over an immediate <|endoftext|>.
    # The real prompt test above only exercises the other stop marker.
    vocab = len(tokenizer) + 1
    stop = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    config = dict(model_type="qwen3", hidden_act="silu", hidden_size=7, vocab_size=vocab,
                  num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                  head_dim=4, intermediate_size=11, rms_norm_eps=0.01, rope_theta=100.0,
                  tie_word_embeddings=False, max_position_embeddings=8)
    tensors = {key: np.zeros_like(value) for key, value in weights()}
    tensors["model.embed_tokens.weight"] = np.ones((vocab, 7), dtype=np.float32)
    tensors["model.norm.weight"][:] = 1
    head = np.zeros((vocab, 7), dtype=np.float32)
    head[stop] = 1
    head[-1] = 2
    tensors["lm_head.weight"] = head
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in ("tokenizer_config.json", "tokenizer.json"):
            shutil.copyfile(directory / name, root / name)
        (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
        (root / "model.safetensors").write_bytes(checkpoint(tensors))
        cmd = [exe, "--qwen3-generate", root, "Hi", "--raw", "--json", "--max-new-tokens", "2"]
        out = json.loads(subprocess.check_output(cmd, encoding="utf-8"))
        assert out["stop_id"] == stop and out["finish_reason"] == "eos", out
        assert out["ids"] == [] and out["text"] == "", out
    print("Padded LM head and immediate end-of-text passed")


@torch.inference_mode()
def verify(exe, directory):
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    config = Qwen3Config.from_pretrained(directory, local_files_only=True)
    config._attn_implementation = "eager"
    stops = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|endoftext|>")}

    def run(prompt, budget, *args):
        cmd = [exe, "--qwen3-generate", directory, prompt, "--json", "--max-new-tokens",
               str(budget), *args]
        output = json.loads(subprocess.check_output(cmd, encoding="utf-8"))
        text = prompt
        if "--raw" not in args:
            text = tokenizer.apply_chat_template(
                [dict(role="user", content=prompt)], tokenize=False, add_generation_prompt=True,
                enable_thinking="--thinking" in args)
        ids = tokenizer.encode(text, add_special_tokens=False)
        assert ids == output["input_ids"], output
        new = output["ids"]
        assert not stops.intersection(new)
        assert output["text"] == tokenizer.decode(new, clean_up_tokenization_spaces=False)
        if output["finish_reason"] == "eos":
            assert len(new) < budget and output["stop_id"] in stops
        else:
            assert output["finish_reason"] == "length" and output["stop_id"] is None
            assert len(new) == budget
        return output

    cases = []

    def collect_greedy(prompt, budget, reason, *args):
        output = run(prompt, budget, *args)
        ids = output["input_ids"]
        sampled = output["ids"].copy()
        if output["stop_id"] is not None:
            sampled.append(output["stop_id"])
        # Causal attention makes each row equivalent to scoring the corresponding
        # prefix. Verify all greedy choices, including EOS, in one reference pass.
        inputs = torch.tensor([ids + sampled[:-1]])
        # Check all positions and the separate last-row projection on the same prefix.
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "logits.bin"
            subprocess.run([exe, "--dump-qwen3", directory, path, *map(str, inputs[0].tolist())],
                           stdout=subprocess.PIPE, check=True)
            scores = np.fromfile(path, dtype="<f4").reshape(inputs.shape[1] + 1, -1)
        cases.append((inputs, scores, ids, sampled, prompt, reason, output))

    collect_greedy("The capital of France is", 6, "length", "--raw")
    collect_greedy("中国的首都是哪里？", 32, "eos")
    assert run("Hello", 0)["text"] == ""
    params = ["--raw", "--temperature", "0.8", "--top-k", "20", "--top-p", "0.9", "--seed", "42"]
    first = run("Once upon a time", 8, *params)
    assert first == run("Once upon a time", 8, *params)
    print(f"Seeded replay matched: {first['text']!r}", flush=True)
    for flags, error in [
        (["--max-new-tokens", "-1"], "Negative"),
        (["--max-new-tokens", str(config.max_position_embeddings)], "context length"),
        (["--temperature", "nan"], "temperature"),
        (["--top-p", "0"], "top_p"),
        (["--top-k", "-1"], "top_k"),
        (["--seed", "-2"], "Invalid value"),
    ]:
        result = subprocess.run([exe, "--qwen3-generate", directory, "Hello", *flags],
                                text=True, capture_output=True)
        assert result.returncode == 1 and error in result.stderr, (flags, result.stderr)
    print("Zero budget and invalid generation requests passed")
    check_padded_head(exe, directory, tokenizer)

    # Keep the CPU reference and CUDA checkpoint out of memory at the same time.
    model = Qwen3ForCausalLM(config).float().eval()
    model.tie_weights()
    # Read bounded chunks rather than mapping the full file on Windows.
    types = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
    with (directory / "model.safetensors").open("rb") as stream:
        header_size = int.from_bytes(stream.read(8), "little")
        header = json.loads(stream.read(header_size))
        for name, parameter in model.named_parameters():
            meta = header[name]
            assert list(parameter.shape) == meta["shape"], name
            dtype = types[meta["dtype"]]
            begin, end = meta["data_offsets"]
            stream.seek(8 + header_size + begin)
            for chunk in parameter.view(-1).split(1 << 20):
                data = bytearray(chunk.numel() * dtype.itemsize)
                if stream.readinto(data) != len(data):
                    raise EOFError(name)
                chunk.copy_(torch.frombuffer(data, dtype=dtype))
            assert stream.tell() == 8 + header_size + end, name
    for inputs, scores, ids, sampled, prompt, reason, output in cases:
        reference = model(input_ids=inputs, use_cache=False).logits[0]
        np.testing.assert_allclose(scores[:-1], reference.numpy(), atol=1e-3, rtol=1e-4, equal_nan=False)
        np.testing.assert_allclose(scores[-1], reference[-1].numpy(), atol=1e-3, rtol=1e-4, equal_nan=False)
        logits = reference[len(ids)-1:, :len(tokenizer)]
        expected = logits.argmax(-1).tolist()
        assert expected == sampled, (prompt, expected, sampled)
        assert output["finish_reason"] == reason, output
        print(f"{prompt!r}: matched {len(sampled)} greedy steps, {reason}, "
              f"stop={output['stop_id']}, text={output['text']!r}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("exe", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    verify(args.exe.resolve(), args.directory.resolve())

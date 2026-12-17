"""Compare native Qwen3 UTF-8 tokenization and chat prompts to local Transformers."""
import argparse
import json
import random
import subprocess
from pathlib import Path

from transformers import AutoTokenizer


def cases(reference):
    samples = [
        "", "The capital of France is", "中国的首都是", "1 + 2 =", "你好，世界！🚀",
        "we'll I'M He'S you'd they're don't I've", "𝑥² + 17.003 = π", "e\u0301 cafe\u0301 ü 가 가",
        "👨‍👩‍👧‍👦🏳️‍🌈🫠", "नमस्ते 日本語 عربى", "a\x00b", " < <|im_ ", "\r\n\n   \t",
        "def f(x):\r\n    return x**2  # 平方\n", "std::vector<int> x{1, 2};\n",
        "a" * 4096, " " * 4097, "ababc" * 317, "a<|im_end|><think>\n</think>b",
        "".join(reference.get_added_vocab()),
    ]
    rng = random.Random(42)
    alphabet = list("abCd   !?<>-'_1234中文。\r\t\n🚀قüß") + [
        "海洋", "\u0301", "\u2003", "Ġ", "🤔", "'LL", "’s", "<think>", "<|im_end|>",
    ]
    samples.extend("".join(rng.choices(alphabet, k=rng.randint(1, 110))) for _ in range(200))
    for text in samples:
        yield {"text": text}
    for index in range(256):
        yield {"ids": [index]}  # includes incomplete UTF-8 byte sequences
    yield {"ids": list(range(256))}
    yield {"ids": list(reference.get_added_vocab().values())}
    user = dict(role="user", content="1 + 2 等于几？")
    system = dict(role="system", content="回答时只写数字。")
    for messages in [
        [user], [system, user],
        [system, user, dict(role="assistant", content="<think>\n1+2\n</think>\n\n3"),
         dict(role="user", content="再加 3 呢？")],
        [user, dict(role="assistant", content="3"), dict(role="user", content="Why?")],
    ]:
        for thinking in (False, True):
            yield {"messages": messages, "enable_thinking": thinking}


def compare_cuda(exe, directory, ref):
    def run(mode, *args):
        return subprocess.check_output([exe, mode, directory, *args], encoding="utf-8").splitlines()

    for mode, text in [("--qwen3-text", "The capital of France is"),
                       ("--qwen3-chat", "中国的首都是哪里？")]:
        prompt = text
        if mode == "--qwen3-chat":
            prompt = ref.apply_chat_template([dict(role="user", content=text)], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
        ids = ref.encode(prompt, add_special_tokens=False)
        actual = run(mode, text)
        expected = run("--qwen3", *map(str, ids))
        assert json.loads(actual[0].removeprefix("input_ids=")) == ids
        assert actual[1] == expected[0] and len(actual) == len(expected) + 1 == 7
        for row, baseline in zip(actual[2:], expected[1:]):
            token, score, label = row.split(" ", 2)
            assert f"{token} {score}" == baseline
            assert json.loads(label) == ref.decode([int(token)], clean_up_tokenization_spaces=False)
        print(f"{mode}: matching IDs, CUDA top-5 scores and labels for {text!r}")


def verify(exe, directory, cuda):
    ref = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    requests = list(cases(ref))
    command = [exe, "--qwen3-tokenizer", directory]
    batch = "".join(json.dumps(item) + "\n" for item in requests)
    output = subprocess.run(command, input=batch, text=True, encoding="utf-8",
                            stdout=subprocess.PIPE, check=True).stdout.splitlines()
    assert len(output) == len(requests)
    for item, line in zip(requests, output):
        result = json.loads(line)
        if "messages" in item:
            prompt = ref.apply_chat_template(item["messages"], tokenize=False,
                                             add_generation_prompt=True,
                                             enable_thinking=item["enable_thinking"])
            assert result["prompt"] == prompt, (item, result["prompt"], prompt)
            ids = ref.encode(prompt, add_special_tokens=False)
        elif "ids" in item:
            ids = item["ids"]
        else:
            ids = ref.encode(item["text"], add_special_tokens=False)
        assert result["ids"] == ids, (item, result["ids"], ids)
        assert result["eos_id"] == ref.eos_token_id and result["size"] == len(ref)
        for key, skip in [("decoded", False), ("skipped", True)]:
            expected = ref.decode(ids, skip_special_tokens=skip, clean_up_tokenization_spaces=False)
            assert result[key] == expected, (item, result[key], expected)

    for bad in ({"ids": [-1]}, {"ids": [len(ref)]}, {"messages": []},
                {"messages": [{"role": "tool", "content": "test"}, {"role": "user", "content": "?"}]}):
        result = subprocess.run(command, input=json.dumps(bad), text=True, capture_output=True)
        assert result.returncode == 1 and result.stderr, bad
    print(f"Matched Transformers for {len(requests)} cases, including 8 chat prompts. "
          f"Rejected 4 invalid requests. Vocab={len(ref)}, EOS={ref.eos_token_id}")
    if cuda:
        compare_cuda(exe, directory, ref)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("exe", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cuda", action="store_true", help="Also compare text and ID checkpoint paths")
    args = parser.parse_args()
    verify(args.exe.resolve(), args.directory.resolve(), args.cuda)

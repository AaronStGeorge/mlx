"""Export a Llama 3.1 GGUF for hrx_llama.py. Requires gguf, numpy and tokenizers.

Matrices use GGUF row order [output, input]. Q and K keep adjacent RoPE
pairs within each head. rope_freqs.weight holds one divisor per pair.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import gguf
import numpy as np
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers


def export_tokenizer(fields, path):
    if fields["tokenizer.ggml.pre"].contents() != "llama-bpe":
        raise ValueError("expected the Llama 3 byte-level BPE tokenizer")
    tokens = fields["tokenizer.ggml.tokens"].contents()
    types = fields["tokenizer.ggml.token_type"].contents()
    vocab = {token: index for index, token in enumerate(tokens)}
    merges = [
        tuple(pair.split(" ")) for pair in fields["tokenizer.ggml.merges"].contents()
    ]
    tokenizer = Tokenizer(models.BPE(vocab, merges, ignore_merges=True))
    # Llama 3 splits text before converting UTF-8 bytes to BPE symbols.
    pattern = Regex(
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"
        r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(pattern, behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(
        [
            token
            for token, kind in zip(tokens, types, strict=True)
            if kind == gguf.TokenType.CONTROL
        ]
    )
    tokenizer.save(str(path))


def export_tensor(tensor, directory):
    if Path(tensor.name).name != tensor.name:
        raise ValueError(f"invalid GGUF tensor name {tensor.name!r}")
    shape = tuple(int(n) for n in reversed(tensor.shape))
    output = np.lib.format.open_memmap(
        directory / f"{tensor.name}.npy", mode="w+", dtype=np.float32, shape=shape
    ).reshape(-1, shape[-1])
    # Work in whole rows so the embedding table needs only a small decode buffer.
    rows = tensor.data.reshape(-1, tensor.data.shape[-1])
    for start in range(0, len(rows), 512):
        batch = slice(start, start + 512)
        output[batch] = gguf.dequantize(rows[batch], tensor.tensor_type)


def convert(model, destination):
    if destination.exists():
        raise FileExistsError(f"choose a new output directory: {destination}")
    reader = gguf.GGUFReader(model)
    if reader.fields["general.architecture"].contents() != "llama":
        raise ValueError("expected a Llama GGUF")
    if reader.byte_order == "S":
        raise ValueError("GGUF and host must have the same byte order")
    metadata = {
        name: field.contents()
        for name, field in reader.fields.items()
        if name == "general.architecture"
        or name.startswith("llama.")
        or (name.startswith("tokenizer.ggml.") and name.endswith("_token_id"))
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        directory = Path(tmp)
        export_tokenizer(reader.fields, directory / "tokenizer.json")
        (directory / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        for tensor in reader.tensors:
            export_tensor(tensor, directory)
        directory.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="local Llama 3.1 GGUF")
    parser.add_argument(
        "destination", type=Path, help="new directory for the float32 checkpoint"
    )
    args = parser.parse_args()
    convert(args.model, args.destination)

"""Greedy, one-token-at-a-time Llama 3.1 inference with MLX.

Convert a GGUF with hrx_llama_weights.py, then run with NumPy and tokenizers.

    python hrx_llama.py WEIGHTS_DIR --prompt "The capital of France is"

Use --device cpu for the MLX CPU reference. --logits-out saves one float32
vocabulary row per generated token, starting with the last prompt position.
"""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer


class Llama:
    def __init__(self, directory, metadata):
        def weight(name):
            return mx.load(directory / f"{name}.weight.npy", stream=mx.cpu)

        self.embedding = weight("token_embd")
        self.output_norm = weight("output_norm")
        self.output = weight("output")
        self.eps = metadata["llama.attention.layer_norm_rms_epsilon"]
        heads = metadata["llama.attention.head_count"]
        self.head_dim = metadata["llama.embedding_length"] // heads
        self.rope_dim = metadata["llama.rope.dimension_count"]

        # MLX takes the divisor of the position angle. GGUF stores the
        # Llama 3.1 scaling factor for each pair of rotary dimensions.
        exponents = np.arange(0, self.rope_dim, 2, dtype=np.float32) / self.rope_dim
        scales = np.load(directory / "rope_freqs.weight.npy")
        self.freqs = mx.array(metadata["llama.rope.freq_base"] ** exponents * scales)
        names = (
            "attn_norm",
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_output",
            "ffn_norm",
            "ffn_gate",
            "ffn_up",
            "ffn_down",
        )
        self.layers = [
            {name: weight(f"blk.{i}.{name}") for name in names}
            for i in range(metadata["llama.block_count"])
        ]

    def rotate(self, x, position):
        # GGUF Q and K projection rows already place rotary pairs side by side.
        return mx.fast.rope(
            x.reshape(1, -1, 1, self.head_dim),
            self.rope_dim,
            traditional=True,
            base=None,
            scale=1.0,
            offset=position,
            freqs=self.freqs,
        )

    def forward(self, token, cache):
        position = cache[0][0].shape[2] if cache else 0
        x = self.embedding[token : token + 1]
        updated = []
        for i, w in enumerate(self.layers):
            h = mx.fast.rms_norm(x, w["attn_norm"], self.eps)
            q = self.rotate(h @ w["attn_q"].T, position)
            k = self.rotate(h @ w["attn_k"].T, position)
            v = (h @ w["attn_v"].T).reshape(1, -1, 1, self.head_dim)
            if cache:
                k = mx.concatenate([cache[i][0], k], axis=2)
                v = mx.concatenate([cache[i][1], v], axis=2)
            updated.append((k, v))
            h = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.head_dim**-0.5)
            x = mx.add(x, h.reshape(1, -1) @ w["attn_output"].T)

            h = mx.fast.rms_norm(x, w["ffn_norm"], self.eps)
            gate = h @ w["ffn_gate"].T
            up = h @ w["ffn_up"].T
            h = (gate * mx.sigmoid(gate)) * up
            x = mx.add(x, h @ w["ffn_down"].T)
        return x, updated

    def logits(self, x):
        return mx.fast.rms_norm(x, self.output_norm, self.eps) @ self.output.T


def generate(model, prompt_ids, max_tokens, stop_ids, logits_out):
    cache = []
    for token in prompt_ids[:-1]:
        x, cache = model.forward(token, cache)
        mx.eval(x)

    generated = []
    top_logits = []
    saved = []
    token = prompt_ids[-1]
    for _ in range(max_tokens):
        x, cache = model.forward(token, cache)
        scores = np.asarray(model.logits(x))[0]
        if not np.isfinite(scores).all():
            raise ValueError("Model returned non-finite logits")
        # Stable sorting breaks a tie in favor of the lowest token ID.
        best = np.argsort(-scores, kind="stable")[:5]
        token = int(best[0])
        generated.append(token)
        top_logits.append([{"id": int(i), "logit": float(scores[i])} for i in best])
        if logits_out:
            saved.append(scores)
        if token in stop_ids:
            break
    if logits_out:
        with logits_out.open("wb") as file:
            np.save(file, np.stack(saved))
    return generated, top_logits


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "weights", type=Path, help="Directory from hrx_llama_weights.py"
    )
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--logits-out", type=Path, metavar="FILE")
    args = parser.parse_args()
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    device = mx.gpu if args.device == "gpu" else mx.cpu
    if not mx.is_available(device):
        parser.error(f"MLX device {args.device!r} is unavailable")

    metadata = json.loads((args.weights / "metadata.json").read_text())
    tokenizer = Tokenizer.from_file(str(args.weights / "tokenizer.json"))
    prompt_ids = tokenizer.encode(args.prompt, add_special_tokens=False).ids
    bos = metadata["tokenizer.ggml.bos_token_id"]
    if not prompt_ids or prompt_ids[0] != bos:
        prompt_ids.insert(0, bos)
    if len(prompt_ids) + args.max_tokens - 1 > metadata["llama.context_length"]:
        parser.error("Prompt and requested decode exceed the model context length")
    stop_ids = {
        metadata["tokenizer.ggml.eos_token_id"],
        tokenizer.token_to_id("<|end_of_text|>"),
        tokenizer.token_to_id("<|eom_id|>"),
        tokenizer.token_to_id("<|eot_id|>"),
    }
    with mx.stream(device):
        model = Llama(args.weights, metadata)
        generated, top_logits = generate(
            model, prompt_ids, args.max_tokens, stop_ids, args.logits_out
        )
    print(
        json.dumps(
            {
                "device": args.device,
                "prompt": args.prompt,
                "prompt_ids": prompt_ids,
                "generated_ids": generated,
                "completion": tokenizer.decode(generated),
                "top_logits": top_logits,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

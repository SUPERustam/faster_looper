"""Verify the exact checkpoint, tokenizer, and executable model files before loading."""

from pathlib import Path
import hashlib
import torch

LARGE_REVISION = "1ed04250da1a9936042725d302e81c8fa2ab5abd"
LARGE_CONFIG = "f29483da162da618ea731debdbf6ddb059e26ed4"
LARGE_WEIGHT = "2fdf9805a3510b7dc82959a2db4872ef767a5bdc55520c6a1b54fc3e463c1bba"
MODEL_REVISION = "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"
WEIGHT_SHA256 = "58872a72616c736595b8b7662079c5b12c5a162ec16eae94f21c348dfa9885af"
CODE_BLOBS = {
    "config.json": "3c30cf9918b3a881cc2d020f490deb01b75556a8",
    "configuration_ouro.py": "ed783160ba1a64292bb0b060bb0e2e920afbe3b2",
    "merges.txt": "69503b13f727ba3812b6803e97442a6de05ef5eb",
    "modeling_ouro.py": "daf1cc7b84d22cf67dd903528240590a407e2d84",
    "special_tokens_map.json": "b4ba320a61e7ea7943bd8d0a11666e53820af952",
    "tokenizer.json": "5046b313b3e16fa14cd3662ef70c105b08c92092",
    "tokenizer_config.json": "b5a0c01a64da3076bcbb3ea0251f57cf0c7af7d4",
    "vocab.json": "6a22c055228041f2f7b055686644c157cb5d21fc",
}


def load_model(path, device="cuda", dtype=torch.bfloat16):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = Path(path).resolve()
    body = (path / "config.json").read_bytes()
    cfg = hashlib.sha1(f"blob {len(body)}\0".encode() + body).hexdigest()
    layers = 48 if cfg == LARGE_CONFIG else 24
    blobs = CODE_BLOBS.copy()
    if layers == 48:
        blobs["config.json"] = LARGE_CONFIG
    weight_hash = LARGE_WEIGHT if layers == 48 else WEIGHT_SHA256
    for name, expected in blobs.items():
        body = (path / name).read_bytes()
        digest = hashlib.sha1(f"blob {len(body)}\0".encode() + body).hexdigest()
        if digest != expected:
            raise ValueError(f"Unexpected checkpoint file revision: {path / name}")
    weights = path / "model.safetensors"
    with weights.open("rb") as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != weight_hash:
        raise ValueError(f"Unexpected weights: {weights}")

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            trust_remote_code=True,
            dtype=dtype,
            attn_implementation="sdpa",
        )
        .eval()
        .to(device)
    )
    model.early_exit_threshold = None
    model.early_exit_step = None
    if (
        model.model.total_ut_steps,
        len(model.model.layers),
        model.config.hidden_size,
        model.config.intermediate_size,
    ) != (4, layers, 2048, 5632):
        raise ValueError("Unexpected Ouro architecture")
    return model, tokenizer


def forward(model, ids, cache=None, readout_depth=4):
    return model(
        input_ids=ids,
        past_key_values=cache,
        use_cache=True,
        logits_to_keep=1,
        exit_at_step=readout_depth - 1,
        use_weighted_exit=False,
    )

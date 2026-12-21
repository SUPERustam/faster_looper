"""Rebuild the reference scores and five-shot splits for both experiments."""

import argparse
import random
from pathlib import Path
from types import SimpleNamespace

import torch
from evaluate import write
from lm_eval import simple_evaluate
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager
from prepare import DATASET, MODEL, REPO, ROOT
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


class LocalTasks(TaskManager):
    """Keep the upstream task definitions; resolve their splits to local parquet."""

    def _get_config(self, name):
        cfg = super()._get_config(name)
        repo = cfg.get("dataset_path")
        if not repo:
            return cfg
        if repo == "winogrande":
            repo = "allenai/winogrande"
        if repo != REPO:
            raise ValueError(f"Unknown dataset {repo}")
        folder = ROOT / "data" / repo / (cfg.get("dataset_name") or "data")
        splits = {}
        for file in sorted(folder.glob("*.parquet")):
            splits.setdefault(file.name.split("-")[0], []).append(str(file))
        if not splits:
            raise FileNotFoundError(folder)
        return dict(
            cfg, dataset_path="parquet", dataset_name=None, dataset_kwargs={"data_files": splits}
        )


def make_prompts(reference, out):
    task = LocalTasks().load_task_or_group(["winogrande"])["winogrande"]
    task.config.num_fewshot = 5
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "model", trust_remote_code=True)
    encoder = SimpleNamespace(
        backend="causal", tok_encode=lambda text: tokenizer.encode(text, add_special_tokens=False)
    )
    train = list(task.dataset["train"])
    val = list(task.dataset["validation"])
    sentences = {r["sentence"].strip().casefold() for r in val}
    order = list(range(len(train)))
    random.Random(160231).shuffle(order)
    selected = []
    for i in order:
        key = train[i]["sentence"].strip().casefold()
        if key not in sentences:
            selected.append(i)
            sentences.add(key)
            if len(selected) == 768:
                break
    assert len(selected) == 768
    pool = [i for i, r in enumerate(train) if r["sentence"].strip().casefold() not in sentences]
    old = {r["doc_id"]: r for r in reference}
    val_all = list(range(len(train)))
    for split, indices, source, available in [
        ("fit", selected[:256], train, pool),
        ("dev", selected[256:], train, pool),
        ("validation", range(len(val)), val, val_all),
    ]:
        rng = random.Random(1234)
        records = []
        for i in indices:
            doc = source[i]
            sampled = []

            def sample(n, sampled=sampled, rng=rng, available=available):
                sampled.extend(rng.sample(available, n))
                return [train[j] for j in sampled]

            task.sampler.sample = sample
            ctx = task.fewshot_context(doc, 5)
            assert all(
                train[j]["sentence"].strip().casefold() != doc["sentence"].strip().casefold()
                for j in sampled[:5]
            )
            assert len(sampled) >= 5
            reqs = task.construct_requests(doc, ctx, metadata=("winogrande", i, 1))
            tokens = [list(HFLM._encode_pair(encoder, *r.args)) for r in reqs]
            assert len(tokens) == 2 and all(c and t for c, t in tokens)
            if split == "validation":
                assert tokens == old[i]["tokens"], f"Prompt mismatch on validation question {i}"
            records.append(
                {
                    "doc_id": i,
                    "gold": int(doc["answer"]) - 1,
                    "demos": sampled[:5],
                    "tokens": tokens,
                }
            )
        write(out, split + "-prompts.json", records)
    write(
        out,
        "protocol.json",
        {
            "model": MODEL,
            "dataset": DATASET,
            "fit_questions": 256,
            "dev_questions": 512,
            "validation_questions": len(val),
            "ks": [1, 2, 4, 8, 16, 32],
            "selection": "highest five-shot dev accuracy; break ties by lower measured candidate latency, then smaller k",
            "objective": "least squares on hidden displacements, equally weighted candidates and equally weighted scored prefixes within candidate",
            "breakdown_relative_tolerance": 1e-6,
            "seed_for_split": 160231,
            "fewshot_seed": 1234,
        },
    )


def native_scores():
    path = ROOT / "model"
    cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            path,
            config=cfg,
            trust_remote_code=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .eval()
        .to("cuda")
    )
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=128)
    reference = {}
    for depth in (2, 3, 4):
        model.model.total_ut_steps = model.config.total_ut_steps = depth
        model.early_exit_step = depth - 1
        result = simple_evaluate(
            model=lm,
            tasks=["winogrande"],
            task_manager=LocalTasks(),
            num_fewshot=5,
            batch_size=128,
            log_samples=True,
            bootstrap_iters=0,
        )
        seen = set()
        for sample in result["samples"]["winogrande"]:
            scores = [float(response[0]) for response in sample["filtered_resps"]]
            gold = int(sample["doc"]["answer"]) - 1
            assert len(scores) == 2 and int(scores[1] > scores[0]) == (
                gold if sample["acc"] else 1 - gold
            )
            i = sample["doc_id"]
            assert i not in seen
            seen.add(i)
            if depth == 2:
                pairs = [lm._encode_pair(*arguments) for arguments in sample["arguments"]]
                tokens = [[list(context), list(target)] for context, target in pairs]
                reference[i] = {"doc_id": i, "gold": gold, "tokens": tokens, "scores": {}}
            record = reference[i]
            assert record["gold"] == gold
            record["scores"][str(depth)] = scores
        assert len(seen) == 1267

    return list(reference.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    root = parser.parse_args().run
    root.mkdir(parents=True, exist_ok=False)
    reference = native_scores()
    write(root, "reference.json", reference)
    split = sorted(random.Random(8713).sample(sorted(r["doc_id"] for r in reference), 256))
    write(root, "calibration_questions.json", split)
    make_prompts(reference, root)

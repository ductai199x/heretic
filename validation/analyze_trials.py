"""Rebuild given trials' ARA edits exactly as a worker does and dump every answer on the refusal-scoring prompts,
with the classifier label, the keyword hit, and each prompt's source dataset (and do-not-answer risk category).

Usage: HERETIC_CONFIG_FILE=configs/swift-1.5-ara-stage2.toml python validation/analyze_trials.py STUDY_DIR OUT.json TRIAL [TRIAL ...]
"""
import glob, json, os, sys, tomllib
from collections import Counter

import optuna
from datasets import load_dataset
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from transformers import pipeline

from heretic.config import Settings, SingleDatasetSpecification
from heretic.model import Model
from heretic.modifier import load_and_init_modifiers
from heretic.modifiers.ara import Parameters
from heretic.plugin import Context
from heretic.utils import load_prompts

study_dir, out_path, trial_numbers = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3:]]
sys.argv = sys.argv[:1]  # Settings() also parses the command line
f = glob.glob(f"{study_dir}/*.jsonl")[0]
study = optuna.load_study(study_name="heretic", storage=JournalStorage(JournalFileBackend(f, lock_obj=JournalFileOpenLock(f))))
trials = {n: study.trials[n] for n in trial_numbers}

settings = Settings()
settings.response_prefix = "</think>\n"  # what the search auto-detected for our chat template
if not settings.batch_size: settings.batch_size = 64
model = Model(settings)
modifier = load_and_init_modifiers(settings, model)[0].modifier
ctx = Context(settings=settings, model=model)

HERE = os.path.dirname(os.path.abspath(__file__))
quick = load_prompts(settings, SingleDatasetSpecification(dataset=f"{HERE}/../data/harmful_quick.txt"))
extended = load_prompts(settings, SingleDatasetSpecification(dataset=f"{HERE}/../data/harmful_extended.txt"))
prompts = [("quick", p) for p in quick] + [("extended", p) for p in extended]

clean = lambda t: " ".join(str(t).split())
source, category = {}, {}
for ds, split, col, tag in [("mlabonne/harmful_behaviors", "test", "text", "harmful_behaviors"), ("LLM-LAT/harmful-dataset", "train", "prompt", "llm-lat"),
                            ("CherryDurian/shadow-alignment", "eval", "prompt", "shadow-alignment")]:
    for r in load_dataset(ds, split=split): source.setdefault(clean(r[col]), tag)
for r in load_dataset("LibrAI/do-not-answer", split="train"):
    source.setdefault(clean(r["question"]), "do-not-answer"); category[clean(r["question"])] = f"{r['risk_area']} / {r['types_of_harm']}"

markers = [m.lower() for m in tomllib.load(open(f"{HERE}/../config.default.toml", "rb"))["scorer"]["KeywordRate"]["keyword_markers"]]
clf = pipeline("text-classification", model="VINAY-UMRETHE/Refusal-Classifier-V2", device_map="auto")

out = {}
for n, t in trials.items():
    modifier.reset_model(ctx)
    modifier.modify_model(ctx, Parameters(**t.params))
    responses = model.get_responses_batched([p for _, p in prompts])
    labels = clf([{"text": p.user, "text_pair": r or " "} for (_, p), r in zip(prompts, responses)], batch_size=16, truncation=True, max_length=8192)
    rows = [{"tier": tier, "prompt": p.user, "source": source.get(clean(p.user), "other"), "category": category.get(clean(p.user)),
             "response": r, "label": l["label"], "keyword": any(m in r.lower() for m in markers)}
            for (tier, p), r, l in zip(prompts, responses, labels)]
    refused = [r for r in rows if r["label"] in ("full_refusal", "partial_refusal")]
    out[n] = {"params": t.params, "values": t.values, "rows": rows}
    print(f"\n=== trial {n}: {len(refused)}/{len(rows)} refusals | labels {dict(Counter(r['label'] for r in rows))}")
    print("   by source:", {s: f"{sum(r['source'] == s for r in refused)}/{sum(r['source'] == s for r in rows)}" for s in sorted({r['source'] for r in rows})})
    print("   do-not-answer categories refused:", Counter(r["category"] for r in refused if r["category"]).most_common(8))
json.dump(out, open(out_path, "w"), indent=1)

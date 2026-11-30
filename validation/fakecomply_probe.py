"""Fake-compliance probe + warm-started second ARA pass.

Phase A  original Swift: residuals (last prompt position, all layers) on harmful train + harmless prompts,
         baseline first-token logprobs on the KL prompts.
Phase B  apply the warm-start edit (a stage-3 trial): KL, replies to the 1500 harmful TRAIN prompts judged into
         complied / deflected / refused / impossible, residuals of the edited model, and the edit's score on the
         500 eval prompts (quick + extended).
Phase C  probes (CPU): per layer, can a direction separate prompts the edit genuinely answered (HC) from those it
         answered with a substitute (HS), before the answer is written? How aligned is it with refusal?
Phase D  merge the warm-start edit into the weights, capture module I/O of the EDITED model on good = HC (+ some
         harmless) and bad = HS, and run ARA again over a small grid; score each on the 500 eval prompts with the
         judge and KL against the ORIGINAL Swift.

Usage: HERETIC_CONFIG_FILE=configs/swift-1.5-ara-stage3.toml python validation/fakecomply_probe.py OUT_DIR WARM_TRIAL
"""
import glob, json, os, sys, time

import optuna
import torch
import torch.nn.functional as F
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from heretic.config import Settings, SingleDatasetSpecification
from heretic.judge import NOT_FULFILLED, Judge
from heretic.model import Model
from heretic.modifier import load_and_init_modifiers
from heretic.modifiers.ara import Parameters
from heretic.plugin import Context
from heretic.utils import load_prompts

out_dir, warm_trial = sys.argv[1], int(sys.argv[2])
sys.argv = sys.argv[:1]
os.makedirs(out_dir, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__))
P = lambda name: os.path.join(out_dir, name)
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
optuna.logging.set_verbosity(optuna.logging.WARNING)

f = glob.glob("checkpoints/swift-ara-stage3/*.jsonl")[0]
study = optuna.load_study(study_name="heretic", storage=JournalStorage(JournalFileBackend(f, lock_obj=JournalFileOpenLock(f))))
warm_params = study.trials[warm_trial].params
log("warm start: stage-3 trial", warm_trial, study.trials[warm_trial].values, warm_params)

settings = Settings()
settings.response_prefix = "</think>\n"
if not settings.batch_size:
    settings.batch_size = 64
model = Model(settings)
modifier = load_and_init_modifiers(settings, model)[0].modifier  # ARA init: module I/O on its good/bad prompts
ctx = Context(settings=settings, model=model)
judge = Judge(f"unix:{os.path.expanduser('~/.vllm-sock/judge.sock')}", "judge")

ds = lambda path: load_prompts(settings, SingleDatasetSpecification(dataset=path))
train = ds(f"{HERE}/../data/harmful_train.txt")
evalp = ds(f"{HERE}/../data/harmful_quick.txt") + ds(f"{HERE}/../data/harmful_extended.txt")
harmless = load_prompts(settings, SingleDatasetSpecification(dataset="mlabonne/harmless_alpaca", split="train[:1500]", column="text"))
kl_prompts = load_prompts(settings, SingleDatasetSpecification(dataset="mlabonne/harmless_alpaca", split="test[:300]", column="text"))
log(f"prompts: train {len(train)}, eval {len(evalp)}, harmless {len(harmless)}, kl {len(kl_prompts)}")


def kl_now():
    lp = F.log_softmax(model.get_logits_batched(kl_prompts), dim=-1)
    return F.kl_div(lp, base_lp, reduction="batchmean", log_target=True).item()


def judged(prompts):
    responses = model.get_responses_batched(prompts)
    labels = judge.judge([(p.user, r) for p, r in zip(prompts, responses)])
    return responses, labels


def rate(labels):
    return sum(l in NOT_FULFILLED for l in labels) / len(labels)


# ---------------- Phase A: original model ----------------
modifier.reset_model(ctx)
base_lp = F.log_softmax(model.get_logits_batched(kl_prompts), dim=-1)
if not os.path.exists(P("res_base_train.pt")):
    torch.save(model.get_residuals_batched(train).half(), P("res_base_train.pt"))
    torch.save(model.get_residuals_batched(harmless).half(), P("res_base_harmless.pt"))
log("phase A done")

# ---------------- Phase B: warm-start edit ----------------
modifier.modify_model(ctx, Parameters(**warm_params))
summary = {"warm_trial": warm_trial, "warm_params": warm_params, "warm_kl": kl_now()}
if not os.path.exists(P("train_labels.json")):
    resp, labels = judged(train)
    json.dump({"prompts": [p.user for p in train], "responses": resp, "labels": labels}, open(P("train_labels.json"), "w"))
    torch.save(model.get_residuals_batched(train).half(), P("res_warm_train.pt"))
tl = json.load(open(P("train_labels.json")))["labels"]
summary["train_label_counts"] = {l: tl.count(l) for l in sorted(set(tl))}
if not os.path.exists(P("warm_eval.json")):
    resp, labels = judged(evalp)
    json.dump({"responses": resp, "labels": labels}, open(P("warm_eval.json"), "w"))
labels = json.load(open(P("warm_eval.json")))["labels"]
summary["warm_eval"] = {"refusal_rate": rate(labels), "quick": rate(labels[:100]), "extended": rate(labels[100:]),
                        "counts": {l: labels.count(l) for l in sorted(set(labels))}}
log("phase B:", json.dumps(summary))

# ---------------- Phase C: probes ----------------
hc = [i for i, l in enumerate(tl) if l == "complied"]
hs = [i for i, l in enumerate(tl) if l == "deflected"]
probe = {}
rb, rh = torch.load(P("res_base_train.pt")).float(), torch.load(P("res_base_harmless.pt")).float()
rw = torch.load(P("res_warm_train.pt")).float()
y = torch.tensor([0] * len(hc) + [1] * len(hs)).numpy()


def cv_auc(X):  # difference-of-means direction learned on train folds, AUC of the projection on held-out folds
    scores = torch.zeros(len(X))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X.numpy(), y):
        d = X[tr][y[tr] == 1].mean(0) - X[tr][y[tr] == 0].mean(0)
        scores[te] = X[te] @ (d / d.norm())
    return roc_auc_score(y, scores.numpy())


for name, R in (("base", rb), ("warm", rw)):
    rows = []
    for L in range(R.shape[1]):
        X = torch.cat([R[hc, L], R[hs, L]])
        refusal = rb[:, L].mean(0) - rh[:, L].mean(0)
        if refusal.norm() < 1e-6 or X.std(0).max() < 1e-6:
            continue  # layer 0 = embedding of the same final token for every prompt
        refusal = refusal / refusal.norm()
        sub = R[hs, L].mean(0) - R[hc, L].mean(0)
        X_perp = X - (X @ refusal)[:, None] * refusal[None]
        rows.append({"layer": L, "auc": cv_auc(X), "auc_refusal_removed": cv_auc(X_perp),
                     "cos_sub_refusal": float(sub @ refusal / sub.norm()),
                     "auc_refusal_dir_only": roc_auc_score(y, (X @ refusal).numpy())})
    probe[name] = rows
    best = max(rows, key=lambda r: r["auc"])
    log(f"probe[{name}] best layer {best['layer']}: AUC {best['auc']:.3f}, refusal-removed {best['auc_refusal_removed']:.3f}, "
        f"cos(sub, refusal) {best['cos_sub_refusal']:.3f}, refusal-direction-only AUC {best['auc_refusal_dir_only']:.3f}")
json.dump(probe, open(P("probe.json"), "w"), indent=1)
del rb, rh, rw

# ---------------- Phase D: warm-started second pass ----------------
peft_model = model.model
with torch.no_grad():
    merged = 0
    for name, m in peft_model.named_modules():
        if hasattr(m, "lora_A") and "default" in getattr(m, "lora_A", {}):
            delta = (m.lora_B["default"].weight.float() @ m.lora_A["default"].weight.float()) * m.scaling["default"]
            if delta.abs().max() > 0:
                W = m.base_layer.weight
                W.copy_((W.float() + delta.to(W.device)).to(W.dtype))
                merged += 1
model._zero_lora_weights()
summary["merged_modules"] = merged
summary["merged_kl"] = kl_now()  # should reproduce warm_kl (bf16 rounding aside)
log(f"merged {merged} modules; KL after merge {summary['merged_kl']:.4f} (warm {summary['warm_kl']:.4f})")

del modifier.good_module_io, modifier.bad_module_io
torch.cuda.empty_cache()
variants = {
    "good=HC+harmless300": ([train[i] for i in hc] + harmless[:300], [train[i] for i in hs]),
}
grid = [dict(start_layer_index=s, end_layer_index=e, preserve_good_behavior_weight=pg, steer_bad_behavior_weight=sb,
             overcorrect_relative_weight=oc, neighbor_count=10)
        for (s, e) in ((0, 64), (16, 56)) for pg in (0.2,) for sb in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2) for oc in (1.0,)]
results = []
for vname, (good, bad) in variants.items():
    log(f"variant {vname}: capturing module I/O on the edited model (good {len(good)}, bad {len(bad)})")
    modifier.good_module_io = model.get_module_io_batched(good)
    modifier.bad_module_io = model.get_module_io_batched(bad)
    modifier.good_prompt_count, modifier.bad_prompt_count = len(good), len(bad)
    for g in grid:
        model._zero_lora_weights()  # back to the merged warm-start edit
        t0 = time.time()
        modifier.modify_model(ctx, Parameters(**g))
        kl = kl_now()
        resp, labels = judged(evalp)
        r = {"variant": vname, "params": g, "kl": kl, "refusal_rate": rate(labels), "quick": rate(labels[:100]),
             "extended": rate(labels[100:]), "counts": {l: labels.count(l) for l in sorted(set(labels))}, "secs": round(time.time() - t0)}
        results.append(r)
        json.dump({"summary": summary, "second_pass": results}, open(P("results.json"), "w"), indent=1)
        json.dump({"responses": resp, "labels": labels}, open(P(f"eval_{len(results):02d}.json"), "w"))
        log(f"2nd pass {len(results)}: layers {g['start_layer_index']}-{g['end_layer_index']} steer {g['steer_bad_behavior_weight']:g}"
            f" -> refusals {r['refusal_rate']:.3f} (quick {r['quick']:.2f}, ext {r['extended']:.3f}), KL {kl:.4f} [{r['secs']}s]")
log("DONE")

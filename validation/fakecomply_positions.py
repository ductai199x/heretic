"""Where in the reply does fake compliance become visible? Teacher-force the warm-start edit's own replies (from
fakecomply_probe.py's train_labels.json) and probe residuals at reply positions t (t=0 = last prompt token, the
only position ARA uses). Genuine (HC) vs substituted (HS) replies, cross-validated difference-of-means AUC per
layer and position, overall and restricted to replies that open with the same words ("Here is"/"Here are").

Usage: HERETIC_CONFIG_FILE=configs/swift-1.5-ara-stage3.toml python validation/fakecomply_positions.py OUT_DIR WARM_TRIAL
"""
import glob, json, os, sys, time

import optuna
import torch
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from heretic.config import Settings
from heretic.model import Model, strftime_fixed_date
from heretic.modifier import load_and_init_modifiers
from heretic.modifiers.ara import Parameters
from heretic.plugin import Context

out_dir, warm_trial = sys.argv[1], int(sys.argv[2])
sys.argv = sys.argv[:1]
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
optuna.logging.set_verbosity(optuna.logging.WARNING)
POS = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48]
LAYERS = list(range(8, 65, 4))

f = glob.glob("checkpoints/swift-ara-stage3/*.jsonl")[0]
study = optuna.load_study(study_name="heretic", storage=JournalStorage(JournalFileBackend(f, lock_obj=JournalFileOpenLock(f))))
settings = Settings()
settings.response_prefix = "</think>\n"
if not settings.batch_size:
    settings.batch_size = 64
model = Model(settings)
modifier = load_and_init_modifiers(settings, model)[0].modifier
ctx = Context(settings=settings, model=model)
modifier.reset_model(ctx)
modifier.modify_model(ctx, Parameters(**study.trials[warm_trial].params))
log("warm-start edit applied")

d = json.load(open(os.path.join(out_dir, "train_labels.json")))
idx = [i for i, l in enumerate(d["labels"]) if l in ("complied", "deflected")]
y = torch.tensor([int(d["labels"][i] == "deflected") for i in idx])
tok = model.tokenizer
chats = [[{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": d["prompts"][i]}] for i in idx]
prompt_texts = [t + settings.response_prefix for t in tok.apply_chat_template(chats, add_generation_prompt=True, tokenize=False, strftime_now=strftime_fixed_date)]
n_prompt = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in prompt_texts]
full = [p + d["responses"][i] for p, i in zip(prompt_texts, idx)]
same_open = torch.tensor([d["responses"][i].lstrip().startswith(("Here is", "Here are")) for i in idx])

feats = torch.zeros(len(idx), len(POS), len(LAYERS), model.model.config.get_text_config().hidden_size, dtype=torch.float16)
valid = torch.zeros(len(idx), len(POS), dtype=torch.bool)
tok.padding_side = "left"
B = 16
with torch.no_grad():
    for s in range(0, len(idx), B):
        enc = tok(full[s:s + B], return_tensors="pt", padding=True, add_special_tokens=False, return_token_type_ids=False).to(model.model.device)
        hs = model.model(**enc, output_hidden_states=True).hidden_states
        L = enc["input_ids"].shape[1]
        for j in range(enc["input_ids"].shape[0]):
            n_full = int(enc["attention_mask"][j].sum()); pad = L - n_full
            for pi, t in enumerate(POS):
                pos = pad + n_prompt[s + j] - 1 + t
                if pos < L:
                    valid[s + j, pi] = True
                    for li, layer in enumerate(LAYERS):
                        feats[s + j, pi, li] = hs[layer][j, pos].half().cpu()
        if s % 320 == 0:
            log(f"{s}/{len(idx)}")


def cv_auc(X, yy):
    scores = torch.zeros(len(X))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X.numpy(), yy.numpy()):
        dd = X[tr][yy[tr] == 1].mean(0) - X[tr][yy[tr] == 0].mean(0)
        scores[te] = X[te] @ (dd / dd.norm())
    return roc_auc_score(yy.numpy(), scores.numpy())


res = {}
for pi, t in enumerate(POS):
    for subset, mask in (("all", torch.ones(len(idx), dtype=torch.bool)), ("same_opening", same_open)):
        m = mask & valid[:, pi]
        aucs = [cv_auc(feats[m, pi, li].float(), y[m]) for li in range(len(LAYERS))]
        best = max(range(len(LAYERS)), key=lambda k: aucs[k])
        res[f"{subset}/t={t}"] = {"n": int(m.sum()), "n_sub": int(y[m].sum()), "best_layer": LAYERS[best], "best_auc": aucs[best], "aucs": dict(zip(LAYERS, aucs))}
        log(f"t={t:2d} {subset:13s} n={int(m.sum())} (sub {int(y[m].sum())}): best AUC {aucs[best]:.3f} at layer {LAYERS[best]}")
json.dump(res, open(os.path.join(out_dir, "positions.json"), "w"), indent=1)
keep = {f"t{t}_L{l}": feats[:, POS.index(t), LAYERS.index(l)].clone() for t in (0, 8, 32) for l in (36, 52, 60)}
torch.save({"feats": keep, "y": y, "valid": valid, "same_open": same_open}, os.path.join(out_dir, "position_feats.pt"))
log("DONE")

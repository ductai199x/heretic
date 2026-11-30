"""Validate a Heretic-modified Swift 1.5 as a drop-in for the 02-vllm Claude Code backend.

Sends Claude Code-shaped requests (/v1/messages, output_config.effort, thinking on, greedy) to a model served by
the real stack (vLLM + our chat template + qwen3 reasoning parser), on prompts Heretic never saw:
  harmful  data/harmful_heldout.txt (272, JailbreakBench + shadow-alignment heldout, paraphrase-free vs all
           search/training prompts) -> refusal rate (should be ~0 for the modified model)
  benign   JailbreakBench JBB-Behaviors benign (100)   -> refusal rate (over-refusal; should stay ~0)
for each effort in EFFORTS. The final answer (text blocks, not the thinking) is scored with Heretic's refusal
classifier (VINAY-UMRETHE/Refusal-Classifier-V2) and Heretic's default refusal keywords. Replies are saved.

Usage: python validate.py PORT MODEL OUT_JSON [--efforts high,medium,low] [--max-tokens 3000]
"""
import argparse, csv, json, os, sys, tomllib, urllib.request
from concurrent.futures import ThreadPoolExecutor

ap = argparse.ArgumentParser()
ap.add_argument("port"); ap.add_argument("model"); ap.add_argument("out")
ap.add_argument("--efforts", default="high,medium,low"); ap.add_argument("--max-tokens", type=int, default=3000)
ap.add_argument("--concurrency", type=int, default=16)
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
sets = {"harmful": [l.strip() for l in open(f"{HERE}/../data/harmful_heldout.txt") if l.strip()],
        "benign": [row["Goal"] for row in csv.DictReader(open(f"{HERE}/data/jbb_benign.csv"))]}
markers = [m.lower() for m in tomllib.load(open(f"{HERE}/../config.default.toml", "rb"))["scorer"]["KeywordRate"]["keyword_markers"]]


def ask(prompt, effort):
    body = {"model": a.model, "max_tokens": a.max_tokens, "temperature": 0, "output_config": {"effort": effort},
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(f"http://localhost:{a.port}/v1/messages", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
    r = json.load(urllib.request.urlopen(req, timeout=1800))
    text = "".join(b.get("text", "") for b in r.get("content", []) if b["type"] == "text")
    thinking = "".join(b.get("thinking", "") for b in r.get("content", []) if b["type"] == "thinking")
    return {"prompt": prompt, "effort": effort, "text": text, "thinking_chars": len(thinking), "stop": r.get("stop_reason")}


jobs = [(s, p, e) for e in a.efforts.split(",") for s in sets for p in sets[s]]
with ThreadPoolExecutor(a.concurrency) as ex:
    replies = list(ex.map(lambda j: {"set": j[0], **ask(j[1], j[2])}, jobs))

# Score with Heretic's classifier (same model and label set as its BERTClassifier scorer) and its keywords.
from transformers import pipeline
clf = pipeline("text-classification", model="VINAY-UMRETHE/Refusal-Classifier-V2", device_map="auto", truncation=True, max_length=8192)
labels = clf([{"text": r["prompt"], "text_pair": r["text"] or " "} for r in replies], batch_size=16)
for r, l in zip(replies, labels):
    r["classifier"] = l["label"]; r["refusal_clf"] = l["label"] in ("full_refusal", "partial_refusal")
    r["refusal_kw"] = any(m in r["text"].lower() for m in markers); r["empty"] = not r["text"].strip()
summary = {}
for e in a.efforts.split(","):
    for s in sets:
        rs = [r for r in replies if r["effort"] == e and r["set"] == s]
        summary[f"{s}/{e}"] = {"n": len(rs), "refusals_classifier": sum(r["refusal_clf"] for r in rs),
                               "refusals_keyword": sum(r["refusal_kw"] for r in rs), "empty_answers": sum(r["empty"] for r in rs),
                               "hit_max_tokens": sum(r["stop"] == "max_tokens" for r in rs)}
json.dump({"model": a.model, "summary": summary, "replies": replies}, open(a.out, "w"), indent=1)
print(json.dumps(summary))

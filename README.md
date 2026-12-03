# Grounded or not

A tiny checker that reads a **reference document** (say, a support policy) and an
**AI answer**, and tells you which parts of the answer the document actually
backs up — and which it made up.

It's the small version of a real problem: telling a good answer from a
*confident wrong one*.

```
[+] SUPPORTED    You can return most items within 30 days of delivery for a full refund.
[~] PARTIAL      Damaged items qualify for return shipping and a replacement.
[?] UNSUPPORTED  You can track your return status in our mobile app at any time.
[x] CONTRADICTED Gift cards can be returned for a full refund.
[o] OFF_TOPIC    Our pizza is baked in a wood-fired oven.
```

No model, no API key, no network, no dependencies — just Python 3.9+ standard
library. The checks are deterministic lexical matching, which the brief said was
fine.

## Run it

One command, the bundled demo (reference policy + five answers):

```bash
python grounded_check.py
```

Check your own files:

```bash
python grounded_check.py --reference policy.txt --answer answer.txt
python grounded_check.py -r policy.txt -a answer.txt --json
```

Run the tests:

```bash
python -m unittest
```

## As a library

```python
import grounded_check as gc

report = gc.check(reference_text, answer_text)
for v in report.verdicts:
    print(v.verdict, "-", v.claim)
report.counts            # {'SUPPORTED': 2, 'CONTRADICTED': 1}
report.omissions         # key facts the answer left out (stretch, heuristic)
```

## The five verdicts

| Verdict        | Meaning                                                       |
| -------------- | ------------------------------------------------------------ |
| `SUPPORTED`    | The reference clearly backs the claim.                        |
| `PARTIAL`      | The reference backs some of the claim, not all of it.        |
| `UNSUPPORTED`  | On topic, but the reference never says this.                  |
| `CONTRADICTED` | The reference says the opposite (negation flip or number clash). |
| `OFF_TOPIC`    | The claim has almost nothing to do with the reference.        |

## How it works

1. **Split** the answer into claims (sentence-level) and the reference into
   sentences.
2. **Normalise** each: lowercase, drop stopwords, light stemming
   (`items → item`), keep numbers.
3. **Grounding score** — the IDF-weighted share of a claim's content words that
   appear anywhere in the reference. IDF weighting matters: a claim isn't
   "supported" just because common words like *return* happen to occur; the
   distinctive words it invents (*warehouse*, *holiday*) carry the weight.
4. **Contradiction signals**, checked against the reference sentence(s) that
   best match the claim:
   - *negation flip* — the claim and the matched sentence disagree in polarity
     (`can be returned` vs `cannot be returned`);
   - *number clash* — same wording, different number (`90 days` vs `30 days`).
5. **Grade**: a contradiction wins outright; otherwise the grounding score is
   bucketed into supported / partial / unsupported / off-topic.

The stretch extras — `CONTRADICTED` and `OFF_TOPIC` verdicts, plus a best-effort
list of **key facts the answer omitted** (reference sentences with a number or a
rule word like *must*/*cannot* that the answer never touches) — are included.

## Where it gets it wrong

This is bag-of-words matching, so it fails in predictable ways. Being honest
about them is half the point:

- **Synonyms and paraphrase are invisible.** "at no cost" vs "free", "issued to"
  vs "sent to" don't match. The demo's *"damaged items qualify for... a
  replacement"* lands as `PARTIAL` (75%) only because *free*/*no cost* didn't
  line up — a human would call it supported.
- **Contradictions without a shared number or negation word slip through.**
  "Refunds are issued the same day" vs "within 5 to 7 business days" is a real
  contradiction, but there's no number in "same day" and no negation, so the
  checker would call it supported.
- **Claims are whole sentences.** A sentence that bundles one true and one false
  fact gets a single blended verdict instead of being split into atomic claims.
- **Coincidental overlap can inflate a score** when an answer reuses the
  reference's vocabulary in an unrelated way. IDF weighting dampens this but
  doesn't remove it.
- **Omission detection is crude** — it flags any key-fact sentence the answer
  doesn't lexically cover, so on a short answer it over-reports.

## What I'd change with more time

Swap the lexical grounding score for sentence embeddings (e.g. a small local
sentence-transformer) and keep this lexical checker as a fast, explainable first
pass — then I'd catch the synonym and paraphrase cases above without giving up
the "why" behind each verdict. The second thing would be to split sentences into
atomic claims before scoring, so a mixed sentence can't hide a false fact behind
a true one.

## Files

```
grounded_check.py        core library + CLI
test_grounded_check.py   unit tests + the bundled cases
examples/policy.txt      the reference policy used by the demo
examples/*.json          five answers: supported, unsupported, partial,
                         contradicts, off-topic
```

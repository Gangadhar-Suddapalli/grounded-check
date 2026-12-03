#!/usr/bin/env python3
"""Grounded or not — a tiny, dependency-free grounding checker.

Given a *reference* document (e.g. a support policy) and an *answer* produced
by an AI assistant, this tool splits the answer into claims and labels each one:

    SUPPORTED    the reference clearly backs the claim
    PARTIAL      the reference backs some of it, but not all
    UNSUPPORTED  the claim is on-topic but the reference never says it
    CONTRADICTED the reference says the opposite (negation / number clash)
    OFF_TOPIC    the claim has almost nothing to do with the reference

Everything here is deterministic lexical matching: tokenise, strip stopwords,
light stemming, then measure how much of each claim's content the reference
covers, plus two cheap contradiction signals (negation flips and number
clashes). No model, no API, no network. See README.md for the limits of this.

Run it:
    python grounded_check.py                         # run the bundled demo
    python grounded_check.py -r ref.txt -a ans.txt   # check your own files
    python grounded_check.py -r ref.txt -a ans.txt --json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass, asdict, field
from pathlib import Path

# --------------------------------------------------------------------------- #
# Verdict labels
# --------------------------------------------------------------------------- #

SUPPORTED = "SUPPORTED"
PARTIAL = "PARTIAL"
UNSUPPORTED = "UNSUPPORTED"
CONTRADICTED = "CONTRADICTED"
OFF_TOPIC = "OFF_TOPIC"

# Coverage thresholds (fraction of a claim's content words found in the ref).
# Tuned against the bundled examples; see test_grounded_check.py.
SUPPORTED_AT = 0.80
PARTIAL_AT = 0.40
UNSUPPORTED_AT = 0.20
# A best-matching reference sentence must overlap this much before we trust a
# contradiction signal (so we don't flip a verdict on a coincidental word).
CONTRADICTION_MIN_OVERLAP = 0.50

# --------------------------------------------------------------------------- #
# Tokenisation
# --------------------------------------------------------------------------- #

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "so", "as", "of", "to",
    "in", "on", "at", "by", "for", "with", "from", "into", "about", "over",
    "is", "are", "was", "were", "be", "been", "being", "am", "will", "shall",
    "would", "should", "may", "might", "must", "can", "could", "do", "does",
    "did", "have", "has", "had", "this", "that", "these", "those", "it", "its",
    "you", "your", "yours", "we", "our", "ours", "they", "their", "them", "i",
    "he", "she", "his", "her", "him", "us", "me", "my", "all", "any", "each",
    "most", "more", "some", "such", "than", "too", "very", "also", "just",
    "there", "here", "when", "where", "which", "who", "whom", "what", "how",
    "up", "out", "down", "off", "again", "once", "get", "got", "go", "goes",
    "back", "within", "after", "before", "during", "while", "s", "re",
    # light filler verbs/adverbs: they carry little grounding signal and only
    # add noise when an answer paraphrases ("needs to be", "refunds reach ...").
    "also", "need", "needs", "reach", "reaches",
}

# Words that flip the polarity of a sentence. Kept deliberately to clear,
# predicate-negating words; subordinators like "unless"/"except" are left out
# because they signal exceptions, not a flat reversal, and caused false flags.
NEGATIONS = {
    "not", "no", "never", "none", "nothing", "neither", "nor", "without",
    "cannot", "cant", "can't", "wont", "won't", "dont", "don't", "doesnt",
    "doesn't", "isnt", "isn't", "arent", "aren't", "wasnt", "wasn't",
    "werent", "weren't", "havent", "haven't", "hasnt", "hasn't", "didnt",
    "didn't", "n't", "ineligible", "non-refundable", "nonrefundable",
}

# "no cost", "no charge" etc. are quantity idioms ("zero of"), not a logical
# negation of the surrounding claim, so they should not flip polarity.
_NEG_IDIOM_NEXT = {
    "cost", "costs", "charge", "charges", "fee", "fees",
    "extra", "additional", "obligation", "obligations",
}

_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'\-]*")
_NUMBER_RE = re.compile(r"^\d+(?:\.\d+)?%?$")


def raw_tokens(text: str) -> list[str]:
    """Lowercased word-ish tokens, apostrophes and hyphens kept."""
    return [t.lower() for t in _WORD_RE.findall(text)]


def stem(token: str) -> str:
    """A deliberately light stemmer: enough to join plural/verb variants
    (items/item, refunds/refund, issued/issue) without being clever."""
    t = token
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 4 and t.endswith("sses"):  # addresses -> address
        return t[:-2]
    if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        t = t[:-1]
    if len(t) > 5 and t.endswith("ing"):
        t = t[:-3]
    elif len(t) > 4 and t.endswith("ed"):
        t = t[:-2]
    return t


def is_number(token: str) -> bool:
    return bool(_NUMBER_RE.match(token))


def content_tokens(text: str) -> list[str]:
    """Stemmed content words: no stopwords, but numbers are kept."""
    out = []
    for t in raw_tokens(text):
        if t in STOPWORDS:
            continue
        out.append(t if is_number(t) else stem(t))
    return out


def numbers(text: str) -> set[str]:
    return {t for t in raw_tokens(text) if is_number(t)}


def negation_parity(text: str) -> int:
    """0 for an even number of negations (plain), 1 for odd (negated).
    Skips 'no/not <quantity-noun>' idioms like 'at no cost'."""
    toks = raw_tokens(text)
    n = 0
    for i, t in enumerate(toks):
        if t not in NEGATIONS:
            continue
        nxt = toks[i + 1] if i + 1 < len(toks) else ""
        if t in {"no", "not"} and nxt in _NEG_IDIOM_NEXT:
            continue
        n += 1
    return n % 2


_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    """Rough sentence / line splitter. Splits on line breaks and on
    sentence-ending punctuation. Good enough for short policy text."""
    sentences: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        for piece in _SENT_SPLIT_RE.split(line):
            piece = piece.strip()
            # Skip fragments with no real words (e.g. a lone heading number).
            if piece and any(c.isalpha() for c in piece):
                sentences.append(piece)
    return sentences


# --------------------------------------------------------------------------- #
# Core checking
# --------------------------------------------------------------------------- #


@dataclass
class RefSentence:
    text: str
    content: set[str]
    content_nonnum: set[str]
    numbers: set[str]
    parity: int


@dataclass
class ClaimVerdict:
    claim: str
    verdict: str
    coverage: float            # 0..1 fraction of claim content found in ref
    reason: str
    evidence: str | None       # best-matching reference sentence, if any

    def to_dict(self) -> dict:
        d = asdict(self)
        d["coverage"] = round(self.coverage, 2)
        return d


@dataclass
class Report:
    verdicts: list[ClaimVerdict] = field(default_factory=list)
    omissions: list[str] = field(default_factory=list)

    @property
    def counts(self) -> dict[str, int]:
        c: dict[str, int] = {}
        for v in self.verdicts:
            c[v.verdict] = c.get(v.verdict, 0) + 1
        return c

    def to_dict(self) -> dict:
        return {
            "counts": self.counts,
            "verdicts": [v.to_dict() for v in self.verdicts],
            "possible_omissions": self.omissions,
        }


def _build_ref_sentences(reference: str) -> list[RefSentence]:
    out = []
    for s in split_sentences(reference):
        content = set(content_tokens(s))
        nums = {t for t in content if is_number(t)}
        out.append(
            RefSentence(
                text=s,
                content=content,
                content_nonnum=content - nums,
                numbers=nums,
                parity=negation_parity(s),
            )
        )
    return out


def _build_idf(ref_sentences: list[RefSentence]) -> tuple[dict[str, float], float]:
    """Inverse document frequency over reference sentences, so distinctive
    words ('gift card') outweigh common ones ('return'). Returns the idf map
    and the value to use for words absent from the reference."""
    n = max(1, len(ref_sentences))
    df: dict[str, int] = {}
    for s in ref_sentences:
        for t in s.content:
            df[t] = df.get(t, 0) + 1
    idf = {t: math.log((n + 1) / (d + 1)) + 1.0 for t, d in df.items()}
    oov_idf = math.log(n + 1) + 1.0   # a word in no sentence is maximally rare
    return idf, oov_idf


def _weight(tokens: set[str], idf: dict[str, float], oov: float) -> float:
    return sum(idf.get(t, oov) for t in tokens)


def check_claim(claim: str, ref_sentences: list[RefSentence],
                ref_all: set[str], idf: dict[str, float],
                oov_idf: float) -> ClaimVerdict:
    claim_content = set(content_tokens(claim))
    if not claim_content:
        return ClaimVerdict(claim, OFF_TOPIC, 0.0,
                            "No content words to check.", None)

    claim_nums = {t for t in claim_content if is_number(t)}
    claim_nonnum = claim_content - claim_nums

    # Grounding score: IDF-weighted share of the claim's content that appears
    # anywhere in the reference. Weighting means a claim is not "supported"
    # just because its common words (return, available) happen to occur; the
    # distinctive words it invents (extended, holiday) carry the weight.
    found = {t for t in claim_content if t in ref_all}
    total_w = _weight(claim_content, idf, oov_idf)
    coverage = _weight(found, idf, oov_idf) / total_w if total_w else 0.0

    # Score every reference sentence by IDF-weighted overlap, so the match
    # lands on the sentence that shares the rare, meaning-bearing words rather
    # than the most generic one.
    denom = _weight(claim_nonnum, idf, oov_idf) or total_w
    scored = [
        (_weight(claim_nonnum & s.content_nonnum, idf, oov_idf) / denom, s)
        for s in ref_sentences
    ]
    best_overlap, best = max(scored, key=lambda pair: pair[0],
                             default=(0.0, None))
    evidence = best.text if best and best_overlap > 0 else None

    # --- Contradiction signals. A claim may overlap a supporting sentence and
    # a prohibiting one equally well (e.g. "...for a full refund" vs "...cannot
    # be returned"), so we check every sentence that ties for the best match
    # and is above the overlap floor, not just the first one found.
    claim_parity = negation_parity(claim)
    for overlap, s in scored:
        if overlap < CONTRADICTION_MIN_OVERLAP or overlap < best_overlap - 1e-9:
            continue
        if claim_parity != s.parity:
            return ClaimVerdict(
                claim, CONTRADICTED, coverage,
                "The reference states the opposite (negation mismatch).",
                s.text,
            )
        if claim_nums and s.numbers and not (claim_nums & s.numbers):
            return ClaimVerdict(
                claim, CONTRADICTED, coverage,
                f"Reference says {sorted(s.numbers)}, "
                f"claim says {sorted(claim_nums)}.",
                s.text,
            )

    # --- Otherwise decide on coverage alone.
    if coverage >= SUPPORTED_AT:
        return ClaimVerdict(claim, SUPPORTED, coverage,
                            "Reference covers the claim's content.", evidence)
    if coverage >= PARTIAL_AT:
        return ClaimVerdict(claim, PARTIAL, coverage,
                            "Reference backs part of the claim, not all of it.",
                            evidence)
    if coverage >= UNSUPPORTED_AT:
        return ClaimVerdict(claim, UNSUPPORTED, coverage,
                            "On topic, but the reference never states this.",
                            evidence)
    return ClaimVerdict(claim, OFF_TOPIC, coverage,
                        "Little or no overlap with the reference.", evidence)


# Reference sentences worth checking for omission: they carry a number or a
# hard rule word, so leaving them out of an answer is more likely to matter.
_KEYFACT_WORDS = {"must", "cannot", "cant", "only", "required", "unless",
                  "except", "no", "not", "never"}


def find_omissions(reference: str, answer: str,
                   ref_sentences: list[RefSentence]) -> list[str]:
    """Best-effort: reference sentences that carry a key fact (a number or a
    rule word) whose content the answer barely touches. Heuristic — see README.
    """
    answer_content = set(content_tokens(answer))
    missing = []
    for s in ref_sentences:
        raw = set(raw_tokens(s.text))
        is_keyfact = bool(s.numbers) or bool(raw & _KEYFACT_WORDS)
        if not is_keyfact or not s.content:
            continue
        covered = len(s.content & answer_content) / len(s.content)
        if covered < 0.5:
            missing.append(s.text)
    return missing


def check(reference: str, answer: str, *, omissions: bool = True) -> Report:
    """Check an answer against a reference. Returns a Report."""
    ref_sentences = _build_ref_sentences(reference)
    ref_all: set[str] = set()
    for s in ref_sentences:
        ref_all |= s.content
    idf, oov_idf = _build_idf(ref_sentences)

    report = Report()
    for claim in split_sentences(answer):
        report.verdicts.append(
            check_claim(claim, ref_sentences, ref_all, idf, oov_idf))
    if omissions:
        report.omissions = find_omissions(reference, answer, ref_sentences)
    return report


# --------------------------------------------------------------------------- #
# CLI / presentation
# --------------------------------------------------------------------------- #

_SYMBOL = {
    SUPPORTED: "[+]",
    PARTIAL: "[~]",
    UNSUPPORTED: "[?]",
    CONTRADICTED: "[x]",
    OFF_TOPIC: "[o]",
}


def format_report(report: Report, show_omissions: bool = True) -> str:
    lines = []
    for v in report.verdicts:
        lines.append(f"{_SYMBOL.get(v.verdict, '[ ]')} {v.verdict:<12} "
                     f"(coverage {v.coverage:.0%})  {v.claim}")
        lines.append(f"      why: {v.reason}")
        if v.evidence:
            lines.append(f"      ref: \"{v.evidence}\"")
        lines.append("")
    summary = ", ".join(f"{k}={n}" for k, n in sorted(report.counts.items()))
    lines.append(f"Summary: {summary or 'no claims found'}")
    if show_omissions and report.omissions:
        lines.append("")
        lines.append("Possibly omitted key facts from the reference "
                     "(heuristic):")
        for s in report.omissions:
            lines.append(f"  - {s}")
    return "\n".join(lines)


def _run_demo() -> int:
    examples_dir = Path(__file__).parent / "examples"
    policy = (examples_dir / "policy.txt").read_text(encoding="utf-8")
    files = sorted(examples_dir.glob("*.json"))
    if not files:
        print("No example cases found in", examples_dir, file=sys.stderr)
        return 1
    print("=" * 72)
    print("REFERENCE POLICY")
    print("=" * 72)
    print(policy.strip())
    for path in files:
        case = json.loads(path.read_text(encoding="utf-8"))
        print("\n" + "=" * 72)
        print(f"CASE: {case['name']}   ({path.name})")
        if case.get("note"):
            print(f"note: {case['note']}")
        print("-" * 72)
        print(f"ANSWER: {case['answer']}\n")
        report = check(policy, case["answer"])
        print(format_report(report))
    print("\n" + "=" * 72)
    print("Legend: [+] supported  [~] partial  [?] unsupported  "
          "[x] contradicted  [o] off-topic")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check which parts of an AI answer a reference supports.")
    parser.add_argument("-r", "--reference",
                        help="path to the reference document (text file)")
    parser.add_argument("-a", "--answer",
                        help="path to the AI answer (text file)")
    parser.add_argument("--json", action="store_true",
                        help="emit machine-readable JSON")
    parser.add_argument("--no-omissions", action="store_true",
                        help="skip the 'possibly omitted facts' section")
    args = parser.parse_args(argv)

    # No files given -> show the bundled demo (the one-command experience).
    if not args.reference and not args.answer:
        return _run_demo()
    if not (args.reference and args.answer):
        parser.error("provide both --reference and --answer, or neither "
                     "(for the demo).")

    reference = Path(args.reference).read_text(encoding="utf-8")
    answer = Path(args.answer).read_text(encoding="utf-8")
    report = check(reference, answer, omissions=not args.no_omissions)

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(format_report(report, show_omissions=not args.no_omissions))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Check the concept files of the semantic pack. Standard library only.

Usage: python3 check.py [--stats] [file.jsonl ...]
Without files it checks concepts/*.jsonl next to this script.
Exit code: 0 when there are no errors, 1 when there are. Warnings do not fail the check.
The rules are described in FORMAT.md.
"""
import argparse
import collections
import json
import pathlib
import re
import sys
import unicodedata

MIN_COUNT = {"en": 60, "he": 20}        # per label; other languages: MIN_OTHER
MIN_OTHER = 20
NEAR_ERROR = 0.70                       # similarity of two texts, 0 to 1
NEAR_WARNING = 0.55
TEMPLATE_WORDS = 4                      # from this length, two texts may not differ in one word only
SAME_START_WORDS = 3                    # warn when too many texts begin alike
SAME_START_MAX = 4
LENGTH_RATIO_MAX = 1.6                  # mean length, positive against negative
MAX_CHARS = 1000

LABELS = {"positive", "negative"}
LEVELS = {"high", "medium"}
KINDS = {
    "positive": {"typical", "indirect", "negation"},
    "negative": {"hard_negative", "negation", "unrelated"},
}
HEADER_TEXT = ["version", "industry", "definition", "license", "origin"]
HEADER_LISTS = ["included", "not_included", "open_borders", "languages"]
HEADER_KEYS = {"type", "concept", *HEADER_TEXT, *HEADER_LISTS}
EXAMPLE_KEYS = {"type", "concept", "language", "label", "kind", "level", "text", "also",
                "source"}

LATIN = re.compile(r"[A-Za-z\u00C0-\u024F]")
HEBREW = re.compile(r"[\u05D0-\u05EA]")
PRIVATE = [
    ("email address", re.compile(r"\S+@\S+\.\S+")),
    ("web address", re.compile(r"https?://|www\.|\b[a-z0-9-]+\.(?:com|net|org|io|co\.il)\b", re.I)),
    ("long number (phone, account or card)", re.compile(r"\d(?:[ -]?\d){6,}")),
]


class Report:
    def __init__(self):
        self.errors = []
        self.warnings = []

    def error(self, where, message):
        self.errors.append(f"ERROR   {where}: {message}")

    def warning(self, where, message):
        self.warnings.append(f"WARNING {where}: {message}")


def no_repeated_keys(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError("the same key appears twice in one object")
    return dict(pairs)


def normal(text):
    """Lower case, no punctuation, single spaces: the form used to compare texts."""
    text = unicodedata.normalize("NFKC", text).lower()
    return " ".join(re.sub(r"[^\w\s]", "", text).split())


def features(text):
    """Character trigrams of the normal form."""
    padded = f"  {normal(text)} "
    return frozenset(padded[i:i + 3] for i in range(len(padded) - 2))


def similarity(a, b):
    """Jaccard similarity of two feature sets."""
    common = len(a & b)
    return common / (len(a) + len(b) - common)


def read_file(path, report):
    """Return (header, examples). Each example gets a private key _where."""
    header, examples = None, []
    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        report.error(path.name, "starts with a byte order mark")
    if b"\r" in raw:
        report.error(path.name, "has Windows line ends, use \\n")
    if not raw.endswith(b"\n"):
        report.error(path.name, "the last line has no line end")
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        report.error(path.name, f"not valid UTF-8: {exc}")
        return header, examples
    # split on \n only: str.splitlines() also splits on rare characters inside a text
    for number, line in enumerate(content.removesuffix("\n").split("\n"), 1):
        where = f"{path.name}:{number}"
        try:
            row = json.loads(line, object_pairs_hook=no_repeated_keys)
        except ValueError as exc:
            report.error(where, f"not valid JSON: {exc}")
            continue
        if not isinstance(row, dict):
            report.error(where, "the line is not a JSON object")
        elif number == 1:
            header = row
            check_header(path, row, where, report)
        elif check_example(path, row, where, report):
            row["_where"] = where
            examples.append(row)
    return header, examples


def check_header(path, row, where, report):
    if row.get("type") != "concept":
        report.error(where, 'the first line must have "type": "concept"')
    if row.get("concept") != path.stem:
        report.error(where, f'"concept" must be the file name, {path.stem}')
    if not re.fullmatch(r"[a-z][a-z0-9_]*", path.stem):
        report.error(where, "a concept id has only a-z, 0-9 and _")
    for key in HEADER_TEXT:
        if not isinstance(row.get(key), str) or not row[key].strip():
            report.error(where, f'"{key}" is missing or empty')
    for key in HEADER_LISTS:
        value = row.get(key)
        if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
            report.error(where, f'"{key}" must be a list of texts')
        elif not value and key != "open_borders":
            report.error(where, f'"{key}" is empty')
    if not re.fullmatch(r"\d+\.\d+\.\d+", str(row.get("version", ""))):
        report.error(where, '"version" must look like 1.0.0')
    for key in sorted(set(row) - HEADER_KEYS):
        report.error(where, f'unknown key "{key}"')


def check_example(path, row, where, report):
    """Check one line. Return True when the texts can be compared with others."""
    before = len(report.errors)
    if row.get("type") != "example":
        report.error(where, '"type" must be "example"')
    if row.get("concept") != path.stem:
        report.error(where, f'"concept" must be {path.stem}')
    for key in sorted(set(row) - EXAMPLE_KEYS):
        report.error(where, f'unknown key "{key}"')
    label, kind = row.get("label"), row.get("kind")
    if label not in LABELS:
        report.error(where, f"unknown label {label!r}")
    elif kind not in KINDS[label]:
        report.error(where, f"kind {kind!r} is not allowed for a {label} example")
    if not re.fullmatch(r"[a-z]{2,3}", str(row.get("language", ""))):
        report.error(where, '"language" must be a code such as en or he')
    also = row.get("also", [])
    if not isinstance(also, list) or not all(isinstance(v, str) for v in also):
        report.error(where, '"also" must be a list of concept ids')
    elif path.stem in also:
        report.error(where, '"also" names the concept of this file')
    if "source" in row and "also" in row:
        report.error(where, 'a line with "source" must have no "also"')
    if "source" in row and row["source"] == path.stem:
        report.error(where, '"source" names this file')
    if "level" in row and (label != "positive" or row["level"] not in LEVELS):
        report.error(where, '"level" must be high or medium, and only on a positive example')
    text = row.get("text")
    if not isinstance(text, str) or not normal(text):
        report.error(where, '"text" is missing or empty')
        return False
    check_text(text, row.get("language"), where, report)
    return len(report.errors) == before


def check_text(text, language, where, report):
    if text != text.strip() or "  " in text:
        report.error(where, "extra spaces in the text")
    if len(text) > MAX_CHARS:
        report.error(where, f"text longer than {MAX_CHARS} characters")
    for char in text:
        if unicodedata.category(char) in ("Cc", "Cf", "Co", "Cn"):
            report.error(where, f"control or invisible character U+{ord(char):04X}")
            break
    for name, pattern in PRIVATE:
        if pattern.search(text):
            report.error(where, f"possible private data: {name}")
    if language == "he":
        if LATIN.search(text):
            report.error(where, "Latin letters inside a Hebrew text")
        if not HEBREW.search(text):
            report.error(where, "language is he, but there are no Hebrew letters")
    elif HEBREW.search(text):
        report.error(where, f"language is {language}, but there are Hebrew letters")


def check_counts(name, header, examples, report):
    counts = collections.Counter((e["language"], e["label"]) for e in examples)
    declared = (header or {}).get("languages") or []
    for language in sorted(set(declared) | {k[0] for k in counts}):
        if language not in declared:
            report.error(name, f"language {language} is not in the header")
        for label in sorted(LABELS):
            need = MIN_COUNT.get(language, MIN_OTHER)
            if counts[language, label] < need:
                report.error(name, f"{counts[language, label]} {label} examples in {language}, "
                                   f"at least {need} needed")
        kinds = {(e["label"], e["kind"]) for e in examples if e["language"] == language}
        for label in sorted(LABELS):
            for kind in sorted(KINDS[label]):
                if (label, kind) not in kinds:
                    report.error(name, f"no {label} example of kind {kind} in {language}")
        # A model must not learn "long text = positive".
        mean = {}
        for label in LABELS:
            sizes = [len(e["text"]) for e in examples
                     if e["language"] == language and e["label"] == label]
            mean[label] = sum(sizes) / len(sizes) if sizes else 0
        low, high = sorted(mean.values())
        if low and high / low > LENGTH_RATIO_MAX:
            report.warning(name, f"{language}: mean length differs, positive {mean['positive']:.0f}, "
                                 f"negative {mean['negative']:.0f} characters")


def check_levels(name, examples, report):
    """When a concept uses levels, every positive example needs one."""
    positive = [e for e in examples if e["label"] == "positive"]
    if any("level" in e for e in positive):
        for e in positive:
            if "level" not in e:
                report.error(e["_where"], '"level" is missing, other positives in this file have it')
        for level in sorted(LEVELS - {e.get("level") for e in positive}):
            report.error(name, f"no example with level {level}")


def check_starts(name, examples, report):
    starts = collections.Counter()
    for e in examples:
        words = normal(e["text"]).split()
        if len(words) > SAME_START_WORDS and "source" not in e:
            starts[e["language"], e["label"], " ".join(words[:SAME_START_WORDS])] += 1
    for (language, label, start), count in sorted(starts.items()):
        if count > SAME_START_MAX:
            report.warning(name, f'{count} {label} {language} texts begin with "{start}"')


def check_sources(files, report):
    """Check borrowed texts: same text and language as in the source, and labels that agree.

    Borrowed as positive: positive in the source, and its "also" names this concept.
    Borrowed as negative: its "also" does not name this concept.
    """
    own = {}
    for name, (_, examples) in files.items():
        for e in examples:
            if "source" not in e:
                own[name, e["text"]] = e
    for name, (_, examples) in files.items():
        for e in examples:
            for other in e.get("also", []):
                if other not in files:
                    report.error(e["_where"], f'"also" names an unknown concept: {other}')
            if "source" not in e:
                continue
            if e["source"] not in files:
                report.error(e["_where"], f'unknown source concept: {e["source"]}')
                continue
            original = own.get((e["source"], e["text"]))
            if original is None:
                report.error(e["_where"], f'text not found in its source, {e["source"]}')
            elif e["label"] == "positive":
                if original["label"] != "positive" or name not in original.get("also", []):
                    report.error(e["_where"], f'borrowed as positive, but the source is not a '
                                              f'positive example that also fits {name}')
            elif name in original.get("also", []):
                report.error(e["_where"], f'borrowed as negative, but the source says it also '
                                          f'fits {name}')
            elif original["language"] != e["language"]:
                report.error(e["_where"], "language differs from the source")


def check_duplicates(files, report):
    by_language = collections.defaultdict(list)
    for name, (_, examples) in files.items():
        seen = {}
        for e in examples:
            key = normal(e["text"])
            if key in seen:
                report.error(e["_where"], f"duplicate of {seen[key]}")
            seen.setdefault(key, e["_where"])
            if "source" not in e:       # a borrowed text is compared once, in its source
                by_language[e["language"]].append((features(e["text"]), e))
    for rows in by_language.values():
        check_templates([e for _, e in rows], report)
        rows.sort(key=lambda r: len(r[0]))
        for i, (a, first) in enumerate(rows):
            for b, second in rows[i + 1:]:
                if len(a) < NEAR_WARNING * len(b):
                    break               # sizes too different, and the rest are longer
                score = similarity(a, b)
                if score < NEAR_WARNING:
                    continue
                message = (f"{score:.2f} similar to {second['_where']}: "
                           f"{first['text']!r} / {second['text']!r}")
                if score >= NEAR_ERROR:
                    report.error(first["_where"], message)
                else:
                    report.warning(first["_where"], message)


def check_templates(examples, report):
    """Find pairs that are the same sentence with one word exchanged."""
    seen = {}
    for e in examples:
        words = normal(e["text"]).split()
        if len(words) < TEMPLATE_WORDS:
            continue
        for i, word in enumerate(words):
            pattern = (i, *words[:i], None, *words[i + 1:])
            other_word, other = seen.setdefault(pattern, (word, e))
            if other_word != word:
                report.error(e["_where"], f"same sentence as {other['_where']} with one word "
                                          f"exchanged: {e['text']!r} / {other['text']!r}")


def print_stats(files):
    print(f"{'concept':<25}{'lang':<6}{'pos':>5}{'neg':>5}{'own neg':>9}"
          f"{'chars pos':>11}{'chars neg':>11}{'min':>5}{'max':>5}")
    for name, (_, examples) in files.items():
        for language in sorted({e["language"] for e in examples}):
            rows = [e for e in examples if e["language"] == language]
            pos = [len(e["text"]) for e in rows if e["label"] == "positive"]
            neg = [len(e["text"]) for e in rows if e["label"] == "negative"]
            own = sum(e["label"] == "negative" and "source" not in e for e in rows)
            print(f"{name:<25}{language:<6}{len(pos):>5}{len(neg):>5}{own:>9}"
                  f"{sum(pos) / max(len(pos), 1):>11.0f}{sum(neg) / max(len(neg), 1):>11.0f}"
                  f"{min(pos + neg):>5}{max(pos + neg):>5}")


def main():
    parser = argparse.ArgumentParser(description="Check the concept files of the semantic pack.")
    parser.add_argument("files", nargs="*", type=pathlib.Path)
    parser.add_argument("--stats", action="store_true", help="print a table of counts and lengths")
    args = parser.parse_args()
    folder = pathlib.Path(__file__).resolve().parent / "concepts"
    # The whole pack is always read, so that "source" and duplicates can be checked.
    paths = {p.resolve() for p in folder.glob("*.jsonl")} | {p.resolve() for p in args.files}
    if not paths:
        sys.exit("no concept files found")
    report, files = Report(), {}
    for path in sorted(paths):
        if not path.is_file():
            sys.exit(f"no such file: {path}")
        if path.stem in files:
            sys.exit(f"two files for the concept {path.stem}")
        header, examples = read_file(path, report)
        files[path.stem] = (header, examples)
        check_counts(path.name, header, examples, report)
        check_levels(path.name, examples, report)
        check_starts(path.name, examples, report)
    check_sources(files, report)
    check_duplicates(files, report)
    if args.stats:
        print_stats(files)
    messages = report.errors + report.warnings
    if args.files:
        names = {p.name for p in args.files}
        messages = [m for m in messages if any(n in m for n in names)]
    for message in messages:
        print(message)
    errors = sum(m.startswith("ERROR") for m in messages)
    unique = sum("source" not in e for _, ex in files.values() for e in ex)
    print(f"{len(files)} concepts, {sum(len(ex) for _, ex in files.values())} examples "
          f"({unique} different texts): {errors} errors, {len(messages) - errors} warnings")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())

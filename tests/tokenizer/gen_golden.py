#!/usr/bin/env python3
"""Write golden.inc: small tokenizers, texts, and the ids that the reference package gives.

The unit tests need no network and no Python; run this only to change the cases.
Needs: pip install 'tokenizers==0.23.3'.  Run: python3 gen_golden.py > golden.inc
"""
import base64
import json
import struct

import tokenizers

SPACE = "\u2581"


def chars_map(entries):
    """A SentencePiece precompiled_charsmap (Darts trie). Every node gets its own block of 256 units."""
    text, root, bases, units = b"", {}, 1, {}
    for key, value in entries.items():
        node = root
        for b in key.encode():
            node = node.setdefault(b, {})
        node[0] = len(text)
        text += value.encode() + b"\0"
    queue = [(root, 0, 0)]
    while queue:
        node, position, unit = queue.pop()
        base, bases = bases * 256, bases + 1
        units[position] = unit | (position ^ base) << 10 | (256 if 0 in node else 0)
        for label, child in node.items():
            if label:
                queue.append((child, base ^ label, label))
            else:
                units[base] = child | 1 << 31
    trie = struct.pack(f"<{bases * 256}I", *(units.get(i, 0) for i in range(bases * 256)))
    return base64.b64encode(struct.pack("<I", len(trie)) + trie + text).decode()


MAP = {"\ufb01": "fi", "\u2026": "...", "\t": " ", "\n": " ", "\r": " ", "\u3000": " ", "\u00ad": "",
       "e\u0301": "\u00e9", "\u0958": "\u0915\u093c", "\uff01": "!", "\ufdfa": "a b c", "\u00a8": " \u0308",
       "\uff1c": "<", "\uff53": "s", "\uff1e": ">"}


def added(tokens):
    return [dict(id=i, content=t, single_word=False, lstrip=t == "<mask>", rstrip=t == "<r>",
                 normalized=t == "[N]", special=True) for i, t in tokens]


def template(bos, eos, pair_type):
    def s(token):
        return {"SpecialToken": {"id": token[1], "type_id": 0}}
    a, b = {"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": pair_type}}
    end = {"SpecialToken": {"id": eos[1], "type_id": pair_type}}
    return {"type": "TemplateProcessing", "single": [s(bos), a, s(eos)],
            "pair": [s(bos), a, s(eos)] + ([] if pair_type else [s(eos)]) + [b, end],
            "special_tokens": {t[1]: {"id": t[1], "ids": [t[0]], "tokens": [t[1]]} for t in (bos, eos)}}


def unigram(normalizer, pre_tokenizer):
    words = ["hello", "world", "wor", "ld", "he", "llo", "fi", "sh", "\u05e9\u05dc\u05d5\u05dd", "\u4e2d\u6587",
             "\u00e9t", "...", "12", "aaaa"]
    vocab = [["<s>", 0.0], ["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0], [SPACE, -3.9299705028533936]]
    vocab += [[SPACE + w, -7.25 - i * 0.3712345678901234] for i, w in enumerate(words)]
    vocab += [[w, -8.5 - i * 0.2912345678901234] for i, w in enumerate(words)]
    vocab += [[c, -10.123456789012345 - i * 0.05] for i, c in enumerate(
        "abcdefghilmnorstuw.,!<>/1234\u05e9\u05dc\u05d5\u05dd\u4e2d\u00e9\u0915\u093c\u094d\u0308\u0301\uac00")]
    n = len(vocab)
    return {"version": "1.0", "truncation": None, "padding": None,
            "added_tokens": added([(0, "<s>"), (1, "<pad>"), (2, "</s>"), (3, "<unk>"), (n, "<mask>"),
                                   (n + 1, "<r>"), (n + 2, "[N]"), (n + 3, "[N][N]")]),
            "normalizer": normalizer, "pre_tokenizer": pre_tokenizer,
            "post_processor": template((0, "<s>"), (2, "</s>"), 0), "decoder": None,
            "model": {"type": "Unigram", "unk_id": 3, "vocab": vocab}}


def wordpiece(lowercase):
    tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "hello", "Hello", "world", "wor", "##ld", "##l", "##d", "h", "##e",
              "##llo", "caf", "##\u00e9", "##e", "cafe", ",", ".", "!", "#", "[", "]", "\u4e2d", "\u05e9\u05dc",
              "##\u05d5\u05dd", "a", "##a", "i", "##stanbul", "istanbul", "\u0915", "\u1100\u1161", "\uac00", "ss"]
    return {"version": "1.0", "truncation": None, "padding": None,
            "added_tokens": added(list(enumerate(tokens[:4]))),
            "normalizer": {"type": "BertNormalizer", "clean_text": True, "handle_chinese_chars": True,
                           "strip_accents": None, "lowercase": lowercase},
            "pre_tokenizer": {"type": "BertPreTokenizer"},
            "post_processor": template((2, "[CLS]"), (3, "[SEP]"), 1), "decoder": None,
            "model": {"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##",
                      "max_input_chars_per_word": 100, "vocab": {t: i for i, t in enumerate(tokens)}}}


def bpe():
    """Bytes for unknown characters, newlines and spaces as added tokens, merges in an order that matters."""
    vocab = ["<pad>", "<eos>", "<bos>", "<unk>", "<mask>", "\n\n", "\n\n\n", SPACE * 2, "\n"]
    vocab += [f"<0x{b:02X}>" for b in range(256) if b != 10]
    vocab += list("abcdehlorw,!12") + [SPACE, "\u05e9", "\u05dc", "\u05d5", "\u05dd", "\u00e9"]
    merges = [("l", "o"), ("l", "l"), ("h", "e"), ("he", "l"), ("e", "ll"), ("he", "ll"), ("hel", "lo"), ("hell", "o"),
              (SPACE, "he"), (SPACE, "hello"), (SPACE, SPACE), ("a", "a"), ("aa", "aa"), ("aaa", "a"), ("aa", "a"),
              ("w", "o"), ("r", "l"), ("wo", "rl"), ("worl", "d"), (SPACE, "w"), (SPACE + "w", "orld"), ("o", "r"),
              ("or", "l"), ("orl", "d"), ("\u05e9", "\u05dc"), ("\u05d5", "\u05dd"), ("\u05e9\u05dc", "\u05d5\u05dd"),
              ("1", "2"), ("\n", "\n"), (SPACE, "\u05e9\u05dc")]
    merges = [m for m in merges if m != ("worl", "d")]  # its result is not needed
    vocab += [m for m in dict.fromkeys(a + b for a, b in merges) if m not in vocab]
    merges.sort(key=lambda m: len(m[0] + m[1]) > 6)
    return {"version": "1.0", "truncation": None, "padding": None,
            "added_tokens": added([(vocab.index(t), t) for t in vocab[:8]]),
            "normalizer": replace("String", " ", SPACE), "pre_tokenizer": META,
            "post_processor": template((2, "<bos>"), (1, "<eos>"), 0), "decoder": None,
            "model": {"type": "BPE", "dropout": None, "unk_token": "<unk>", "continuing_subword_prefix": None,
                      "end_of_word_suffix": None, "fuse_unk": True, "byte_fallback": True, "ignore_merges": False,
                      "vocab": {t: i for i, t in enumerate(vocab)}, "merges": [list(m) for m in merges]}}


def replace(kind, pattern, content):
    return {"type": "Replace", "pattern": {kind: pattern}, "content": content}


def sequence(key, *parts):
    return {"type": "Sequence", key: list(parts)}


MAPPER = {"type": "Precompiled", "precompiled_charsmap": chars_map(MAP)}
META = {"type": "Metaspace", "replacement": SPACE, "prepend_scheme": "always", "split": True}
STRIP = {"type": "Strip", "strip_left": True, "strip_right": True}
TOKENIZERS = {
    "xlmr": unigram(MAPPER, sequence("pretokenizers", {"type": "WhitespaceSplit"}, META)),
    "e5": unigram(sequence("normalizers", MAPPER, replace("Regex", " {2,}", " ")),
                  {"type": "Metaspace", "replacement": SPACE, "add_prefix_space": True}),
    "potion": unigram(sequence("normalizers", MAPPER, replace("String", "!", " ! "), replace("String", ",", " , "),
                               replace("Regex", "\\s+", " "), STRIP), {**META, "split": False}),
    "strip": unigram(sequence("normalizers", STRIP, MAPPER, replace("Regex", " {2,}", " ")),
                     sequence("pretokenizers", META)),
    "uncased": wordpiece(True),
    "cased": wordpiece(False),
    "bpe": bpe(),
}
TEXTS = [
    "", " ", "hello world", "  hello   world  ", "hello\tworld\n", "helloworld hello,world!", "xyz", "x y z hello",
    "\u05e9\u05dc\u05d5\u05dd hello", "\u4e2d\u6587\u4e2d", "\ufb01sh\u2026", "e\u0301t\u00e9", "e\u0301\u0327",
    "\u0958\u0301", "\u0915\u094d\u0958\u0301", "\u0915\u0958\u0301", "\u0600\u0958", "\u00a8 a", "\ufdfa", "a\u00adb",
    "<s>hello</s>", "hello <mask> world", "hello<mask><mask>  <mask>", "hello <r>  world", "<r> <mask>",
    "a[N]b", "[N][N][N]", "\uff1cs\uff1e", "\uff1c\uff53\uff1e hello", "<unk>x", "x<unk>", "a\r\nb", "\r\n\r\n",
    "\u2581hello \u2581\u2581world", "hello\u3000world", "\u200bhello\u200d", "aaaaaaaaaaaaaaaaaaaa", "a\0b",
    "\ufffdhello", "\U0001f468\u200d\U0001f469\u200d\U0001f467 hello", "\U0001f1ee\U0001f1f1\U0001f1ee", "12 1234",
    "\u1100\u1161\u11a8", "\uac00\uac01", "Hello WORLD", "Caf\u00e9 cafe\u0301 CAFE\u0301", "\u0130stanbul",
    "[CLS] hello [SEP]", "[cls]", "##ld", "worldx", "a" * 100, "a" * 101, "a" * 99 + "\u0301\u0301", "\u1e9e \u00df",
    "a\u0345\u0338\u0301", "a\u302e\u0301", "hello\x7f\x01world", "hello\u00a0world", "hello\u2003,\u060cworld",
    "hello world " * 30, "hello, world! \u05e9\u05dc\u05d5\u05dd \ufb01sh  \u4e2d\u6587 " * 5,
]


def c_string(text):
    data = text.encode()
    return '"' + "".join("\\%03o" % b for b in data) + '",' + str(len(data))


def main():
    print("// Generated by gen_golden.py with tokenizers", tokenizers.__version__ + ". Do not edit.")
    for name, config in TOKENIZERS.items():
        text = json.dumps(config)
        chunks = [text[i:i + 8000] for i in range(0, len(text), 8000)]
        print(f"const char* const k_{name}[] = {{")
        print(",\n".join(f'R"~({c})~"' for c in chunks) + ", nullptr};")
    print("const Golden kGolden[] = {")
    for name, config in TOKENIZERS.items():
        hf = tokenizers.Tokenizer.from_str(json.dumps(config))
        for i, text in enumerate(TEXTS):
            e = hf.encode(text)
            print(f"{{k_{name},{c_string(text)},nullptr,0,0,{{{','.join(map(str, e.ids))}}},{{}}}},")
            if i % 7 == 2:
                other = TEXTS[-1 - i]
                for limit in (4, 9, 14):
                    hf.enable_truncation(limit)
                    e = hf.encode(text, other)
                    print(f"{{k_{name},{c_string(text)},{c_string(other)},{limit},"
                          f"{{{','.join(map(str, e.ids))}}},{{{','.join(map(str, e.type_ids))}}}}},")
                hf.no_truncation()
    print("};")


if __name__ == "__main__":
    main()

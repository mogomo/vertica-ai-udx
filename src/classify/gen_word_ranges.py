"""Makes word_ranges.inc: the characters that count as part of a word for GLiNER2 (Python \\w, combining marks, U+200C, U+200D).
Usage: gen_word_ranges.py > word_ranges.inc"""
import sys, unicodedata
f = lambda c: c in "_\u200c\u200d" or c.isalnum() or unicodedata.category(c)[0] == "M"
r, start = [], None
for i in range(sys.maxunicode + 2):
    w = i <= sys.maxunicode and f(chr(i))
    if w and start is None: start = i
    if not w and start is not None: r.append((start, i - 1)); start = None
print(f"// Made by gen_word_ranges.py. Unicode {unicodedata.unidata_version}. First and last character of each range.")
for i in range(0, len(r), 6): print(" ".join(f"{{0x{a:x}, 0x{b:x}}}," for a, b in r[i:i + 6]))

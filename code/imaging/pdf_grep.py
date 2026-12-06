"""Grep a PDF for a pattern by decompressing its content streams.

No PDF library is available in this environment, so this walks the raw file,
inflates every FlateDecode stream, and pulls the literal strings out of the text
operators. It is enough to locate how a paper defines its acronyms; it is not a
general-purpose text extractor.

Usage:  python pdf_grep.py <file.pdf> <pattern> [--window 400]
"""

from __future__ import annotations

import re
import sys
import zlib


def streams(data: bytes):
    for m in re.finditer(rb"stream\r?\n", data):
        start = m.end()
        end = data.find(b"endstream", start)
        if end == -1:
            continue
        raw = data[start:end]
        try:
            yield zlib.decompress(raw)
        except zlib.error:
            continue


def text_of(chunk: bytes) -> str:
    out = []
    # Tj / TJ string literals, handles escaped parens and octal escapes
    for m in re.finditer(rb"\((?:\\.|[^\\()])*\)", chunk):
        s = m.group(0)[1:-1]
        s = re.sub(rb"\\([()\\])", rb"\1", s)
        s = re.sub(rb"\\(\d{1,3})", lambda x: bytes([int(x.group(1), 8) & 0xFF]), s)
        out.append(s)
    return b" ".join(out).decode("latin-1", "replace")


def main() -> None:
    path, pattern = sys.argv[1], sys.argv[2]
    window = 400
    if "--window" in sys.argv:
        window = int(sys.argv[sys.argv.index("--window") + 1])

    data = open(path, "rb").read()
    hits = 0
    for si, chunk in enumerate(streams(data)):
        if b"Tj" not in chunk and b"TJ" not in chunk:
            continue
        txt = text_of(chunk)
        if len(txt) < 20:
            continue
        for m in re.finditer(pattern, txt):
            hits += 1
            lo = max(0, m.start() - window // 2)
            hi = min(len(txt), m.end() + window // 2)
            print("=" * 70)
            print("[stream %d]" % si)
            print(txt[lo:hi].replace("\n", " "))
    print("\n%d hit(s)" % hits)


if __name__ == "__main__":
    main()

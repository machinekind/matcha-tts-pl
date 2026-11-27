#!/usr/bin/env python3
"""
Write a pure-ASCII copy of an HTML page for Hugging Face static Spaces.

HF's static hosting injects a script into every served HTML file and, while rewriting it, can corrupt multi-byte UTF-8
characters (seen: "→" e2 86 92 served as ef bf bd 86 92). A 7-bit file is immune. Non-ASCII characters become
&#xHHHH; entities in markup and \\uHHHH escapes inside <script> blocks (surrogate pairs above U+FFFF).

  python scripts/space_ascii.py web/index.html /tmp/index.html
"""
import re
import sys


def js_escape(text: str) -> str:
    out = []
    for ch in text:
        cp = ord(ch)
        if cp < 128:
            out.append(ch)
        elif cp <= 0xFFFF:
            out.append(f"\\u{cp:04x}")
        else:
            cp -= 0x10000
            out.append(f"\\u{0xD800 + (cp >> 10):04x}\\u{0xDC00 + (cp & 0x3FF):04x}")
    return "".join(out)


def html_escape(text: str) -> str:
    return "".join(ch if ord(ch) < 128 else f"&#x{ord(ch):x};" for ch in text)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    s = open(src, encoding="utf-8").read()
    parts = re.split(r"(<script\b[^>]*>.*?</script>)", s, flags=re.S | re.I)
    out = []
    for p in parts:
        if re.match(r"<script\b", p, flags=re.I):
            m = re.match(r"(<script\b[^>]*>)(.*)(</script>)", p, flags=re.S | re.I)
            out.append(m.group(1) + js_escape(m.group(2)) + m.group(3))
        else:
            out.append(html_escape(p))
    res = "".join(out)
    assert all(ord(c) < 128 for c in res)
    open(dst, "w", encoding="ascii").write(res)
    print(f"{dst}: {len(res)} bytes, ascii")


if __name__ == "__main__":
    main()

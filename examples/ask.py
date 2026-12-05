"""Ask Claude about a recording; print the answer and when each part of it was said.

    voxprep transcribe talk.mp4 -f claude            # writes talk.claude.json
    python examples/ask.py talk.claude.json "What did they decide about the launch date?"

Needs ``pip install anthropic`` and ``ANTHROPIC_API_KEY``.
"""

import json
import re
import sys
import textwrap

import anthropic

doc = json.load(open(sys.argv[1], encoding="utf-8"))  # a Claude document block with citations on
question = sys.argv[2] + " Answer in two or three sentences."
msg = anthropic.Anthropic().messages.create(
    model="claude-sonnet-5-5",
    max_tokens=600,
    messages=[{"role": "user", "content": [doc, {"type": "text", "text": question}]}],
)
for block in msg.content:
    if block.type != "text" or not block.text.strip():
        continue
    print(textwrap.fill(block.text.strip(), 92))
    for c in block.citations or []:
        # each cited line of the transcript starts with its time: "[00:15:06] So by having ..."
        when = re.match(r"\[(\d\d:\d\d:\d\d)\]", c.cited_text).group(1)
        said = " ".join(re.sub(r"\[\d\d:\d\d:\d\d\]", " ", c.cited_text).split())
        print(f"   ▸ {when}  “{textwrap.shorten(said, 70, placeholder=' …')}”")

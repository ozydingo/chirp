"""Assemble the self-contained demo page: web/index.html.

    python3 web/build.py

Inlines src/chirp-core.js, src/chirp3.js, src/listen.js, data/v3data.json (from research/export3.py),
the crowd-noise sample and the test-results table into src/page.html.
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
rd = lambda *p: open(os.path.join(HERE, *p), encoding="utf-8").read()

page = rd("src", "page.html")
out = (page.replace("__CHIRP_JS__", rd("src", "chirp-core.js"))
           .replace("__CHIRP3_JS__", rd("src", "chirp3.js"))
           .replace("__LISTEN_JS__", rd("src", "listen.js"))
           .replace("__V3DATA__", rd("data", "v3data.json"))
           .replace("__NOISE__", rd("data", "crowd-noise.b64").strip())
           .replace("__RESULTS__", json.dumps(json.loads(rd("data", "results.json")))))
out = out.replace("The 3-syllable count includes 32 check words.", "The 3-syllable count includes 128 check words.")
missing = [t for t in ("__CHIRP_JS__", "__CHIRP3_JS__", "__LISTEN_JS__", "__V3DATA__", "__NOISE__", "__RESULTS__") if t in out]
assert not missing, f"unfilled placeholders: {missing}"
open(os.path.join(HERE, "index.html"), "w", encoding="utf-8").write(out)
print(f"wrote web/index.html ({len(out) // 1024} KB)")

# -*- coding: utf-8 -*-
"""Second-round references: fetch the Crossref record of each DOI and append
a BibTeX entry (built from that record only) to paper_rev2/refs.bib.
Nothing is typed by hand except the citation key."""
import html
import json
import os
import re
import sys
import unicodedata
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
BIB = os.path.join(HERE, "..", "paper_rev2", "refs.bib")
CACHE = os.path.join(HERE, "..", "results", "revision", "rev2_refs_crossref.json")
NEW = [
    ("Groh2024SkinTones", "10.1038/s41591-023-02728-3"),
    ("Kurtansky2024SLICE3D", "10.1038/s41597-024-03743-w"),
    ("Yan2025PanDerm", "10.1038/s41591-025-03747-y"),
    ("Kim2024MONET", "10.1038/s41591-024-02887-x"),
    ("Winkler2023Prospective", "10.1001/jamadermatol.2023.0905"),
    ("Heinlein2024Prospective", "10.1038/s43856-024-00598-5"),
    ("Marchetti2023PROVEAI", "10.1038/s41746-023-00872-1"),
    ("Menzies2023Mobile", "10.1016/S2589-7500(23)00130-9"),
    ("Combalia2022ISIC2019", "10.1016/S2589-7500(22)00021-8"),
    ("Karimi2025FeatureSelection", "10.65278/IJTACI.2025.21"),
]
ACC = {"́": "'", "̀": "`", "̈": '"', "̂": "^", "̃": "~",
       "̧": "c", "̌": "v", "̊": "r"}
SPECIAL = {"ß": r"{\ss}", "ø": r"{\o}", "Ø": r"{\O}", "ł": r"{\l}",
           "’": "'", "‘": "`", "–": "--", "—": "---",
           "“": "``", "”": "''", " ": " ", "‐": "-", "‑": "-"}

def tex(s):
    s = html.unescape(re.sub(r"<[^>]+>", "", s or ""))
    out = []
    for ch in s:
        if ord(ch) < 128:
            out.append("\\" + ch if ch in "&%#_" else ch)
        elif ch in SPECIAL:
            out.append(SPECIAL[ch])
        else:
            d = unicodedata.normalize("NFD", ch)
            if len(d) == 2 and d[1] in ACC and ord(d[0]) < 128:
                a = ACC[d[1]]
                out.append("{\\%s{%s}}" % (a, d[0]) if a.isalpha() else "{\\%s%s}" % (a, d[0]))
            else:
                raise ValueError("unmapped character %r in %r" % (ch, s))
    return re.sub(r"\s+", " ", "".join(out)).strip()

cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
bib = open(BIB, encoding="utf-8").read()
added = []
for key, doi in NEW:
    if doi not in cache:
        req = urllib.request.Request("https://api.crossref.org/works/" + urllib.parse.quote(doi),
                                     headers={"User-Agent": "ref-check/1.0"})
        cache[doi] = json.load(urllib.request.urlopen(req, timeout=60))["message"]
    m = cache[doi]
    assert m["DOI"].lower() == doi.lower(), (m["DOI"], doi)
    authors = " and ".join(
        "%s, %s" % (tex(a["family"]), tex(a.get("given", ""))) if "family" in a else "{%s}" % tex(a["name"])
        for a in m["author"])
    year = m["issued"]["date-parts"][0][0]
    fields = [("author", authors), ("title", "{" + tex(m["title"][0]) + "}"),
              ("journal", tex(m["container-title"][0])), ("year", str(year))]
    if m.get("volume"):
        fields.append(("volume", m["volume"]))
    if m.get("issue"):
        fields.append(("number", m["issue"]))
    pages = m.get("page") or m.get("article-number")
    if pages:
        fields.append(("pages", pages.replace("-", "--")))
    fields.append(("doi", m["DOI"]))
    entry = "@article{%s,\n" % key + "".join("  %s = {%s},\n" % f for f in fields) + "}\n"
    print(key, "|", year, "|", tex(m["container-title"][0]), "| vol", m.get("volume"), "iss", m.get("issue"),
          "pp", pages, "| authors", len(m["author"]), "|", tex(m["title"][0])[:70])
    if "{%s," % key not in bib:
        added.append(entry)
json.dump(cache, open(CACHE, "w"), indent=1)
if added:
    with open(BIB, "a", encoding="utf-8", newline="\n") as f:
        f.write("\n% ---- second-round additions (rev2_add_refs.py; Crossref records in "
                "results/revision/rev2_refs_crossref.json)\n" + "\n".join(added))
print("appended:", len(added))
assert all(ord(c) < 128 for e in added for c in e)

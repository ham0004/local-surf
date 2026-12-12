"""W21 rewording check for reviewer H3: the 50 stricter rewordings already read by two models (docs/v5/research_log.md step 13).

Matches each pair in runs/v5/reworded2/sample50.txt (same order and numbers as the model reading) to its qa_id through the
reworded text in runs/v5/reworded2/questions.jsonl, and writes one offline page runs/v4/review/reword_check/reword_check.html
with the data inside. Answers save in the browser and are exported as w21_reword_answers_H3.json. CPU only, no model.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from videoqa.v4 import io  # noqa: E402

OUT = ROOT / "runs/v4/review/reword_check"


def pairs():
    rw = [json.loads(x) for x in (ROOT / "runs/v5/reworded2/questions.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    by_text = {r["question"].strip(): r for r in rw if r["reworded"]}
    orig = {q["qa_id"]: q for q in io.questions("dev2")}
    text = (ROOT / "runs/v5/reworded2/sample50.txt").read_text(encoding="utf-8")
    out = []
    for m in re.finditer(r"^(\d+)\. key ([A-D])\n  OLD .*\n  NEW (.*) \[", text, re.M):
        n, key, new = int(m.group(1)), m.group(2), m.group(3).strip()
        r = by_text[new]
        q = orig[r["qa_id"]]
        out.append(dict(n=n, qa_id=r["qa_id"], key=key, old_q=q["question"], old_o=q["options"], new_q=r["question"], new_o=r["options"]))
    assert [p["n"] for p in out] == list(range(1, 51)), "sample50 did not parse into 50 pairs"
    return out


PAGE = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rewording check (H3)</title><style>
body{font:1rem/1.55 system-ui,sans-serif;color:#182737;background:#faf9f6;margin:2rem auto;padding:0 1rem;max-width:62rem}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:1rem}.box{border:1px solid #9aa8ad;border-radius:.4rem;padding:.8rem;background:#fff}
.key{font-weight:bold;color:#0b6e4f}fieldset{margin:1rem 0;border:1px solid #9aa8ad;border-radius:.4rem}button{font:inherit;padding:.4rem .9rem}
@media(max-width:700px){.pair{grid-template-columns:1fr}}</style></head><body>
<h1>Rewording check, reviewer H3</h1>
<p>Each item shows a question as first written (left) and the same question rewritten by a computer (right). The correct answer
is marked. Decide only one thing: <b>do both versions ask the same thing, with the same correct answer?</b> You do not need the
lecture. Work alone, without AI tools or internet search. Answers save automatically in this browser.</p>
<p id="progress"></p><div id="item"></div>
<fieldset><legend>Same meaning and same correct answer?</legend>
<label><input type="radio" name="v" value="same"> Yes, same meaning</label><br>
<label><input type="radio" name="v" value="changed"> No, the meaning or the correct answer changed</label><br>
<label><input type="radio" name="v" value="unsure"> Not sure</label><br>
<label>Note (optional) <input id="note" size="60"></label></fieldset>
<button id="prev">Previous</button> <button id="next">Next</button> <button id="export">Export answers</button>
<script>
const DATA = __DATA__;
const KEY = "w21_reword_H3";
const ans = JSON.parse(localStorage.getItem(KEY) || "{}");
let i = 0;
const L = "ABCD";
function opts(o, k) { return o.map((t, j) => `<div${L[j] === k ? ' class="key"' : ''}>${L[j]}. ${esc(t)}${L[j] === k ? ' (correct)' : ''}</div>`).join(""); }
function esc(s) { return String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\\"":"&quot;"}[c])); }
function show() {
  const p = DATA[i], a = ans[p.n] || {};
  document.getElementById("item").innerHTML = `<h2>Item ${p.n} of ${DATA.length}</h2><div class="pair">
    <div class="box"><b>As first written</b><p>${esc(p.old_q)}</p>${opts(p.old_o, p.key)}</div>
    <div class="box"><b>Rewritten</b><p>${esc(p.new_q)}</p>${opts(p.new_o, p.key)}</div></div>`;
  document.querySelectorAll("input[name=v]").forEach(r => r.checked = r.value === a.v);
  document.getElementById("note").value = a.note || "";
  document.getElementById("progress").textContent = `Answered ${Object.keys(ans).filter(k => ans[k].v).length} of ${DATA.length}`;
}
function save() {
  const v = document.querySelector("input[name=v]:checked");
  ans[DATA[i].n] = {v: v ? v.value : "", note: document.getElementById("note").value, qa_id: DATA[i].qa_id};
  localStorage.setItem(KEY, JSON.stringify(ans));
}
document.querySelectorAll("input[name=v]").forEach(r => r.onchange = () => { save(); show(); });
document.getElementById("note").oninput = save;
document.getElementById("prev").onclick = () => { save(); if (i > 0) i--; show(); };
document.getElementById("next").onclick = () => { save(); if (i < DATA.length - 1) i++; show(); };
document.getElementById("export").onclick = () => {
  save();
  const b = new Blob([JSON.stringify({reviewer: "H3", task: "reword_check", answers: ans}, null, 1)], {type: "application/json"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(b); a.download = "w21_reword_answers_H3.json"; a.click();
};
show();
</script></body></html>
"""


def main():
    ps = pairs()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pairs.json").write_text(json.dumps(ps, ensure_ascii=False, indent=1), encoding="utf-8")
    data = json.dumps([{k: p[k] for k in ("n", "qa_id", "key", "old_q", "old_o", "new_q", "new_o")} for p in ps], ensure_ascii=False)
    (OUT / "reword_check.html").write_text(PAGE.replace("__DATA__", data.replace("</", "<\\/")), encoding="utf-8")
    print(f"wrote {len(ps)} pairs to {OUT}")


if __name__ == "__main__":
    main()

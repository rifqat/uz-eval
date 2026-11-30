#!/usr/bin/env python3
"""
Yangi o'zbekcha to'plam uchun relevantlik izohlash (annotatsiya) vositasi va izohlovchilar kelishuvi (Cohen kappa).

1) HTML yaratish (internetsiz ishlaydi, ma'lumot ichiga joylanadi; natija brauzerning localStorage'ida saqlanib
   boradi va "Yuklab olish" tugmasi bilan JSON faylga eksport qilinadi):
     python uzrag_annotatsiya.py html --pool data/uzrag/pool.jsonl --annotator A --out izoh_A.html
   pool.jsonl qatori: {"pair_id", "qid", "query", "doc_id", "doc_title", "doc_text"}
   Juftliklar tartibi izohlovchi nomiga bog'liq holda aralashtiriladi (tizim/reyting tartibi ko'rinmaydi).
   Pool kengaytirilib HTML qayta yaratilsa, shu brauzerdagi shu izohlovchining avvalgi baholari pair_id bo'yicha
   ko'chiriladi (pair_id = sha1(qid, doc_id, savol matni) - uzrag_pool.pair_id).

2) Kelishuvni hisoblash va yakuniy qrels:
     python uzrag_annotatsiya.py kappa izoh_A.json izoh_B.json --out data/uzrag/qrels.json
   Hisoblanadi: 3 darajali (0/1/2) Cohen kappa (oddiy va chiziqli vaznli), ikkilik kappa (>=1 relevant),
   foiz kelishuv, kelishmovchiliklar ro'yxati (hakamlik uchun). Yakuniy ball: hakam fayli (--adjudication) baholagan
   juftlikda - hakam bahosi; aks holda ikkala izoh bir xil bo'lsa o'sha, farq bo'lsa minimum (ehtiyotkor) qiymat.
   Faqat bitta izohlovchi baholagan juftliklar: --single drop (standart, ogohlantirish bilan) yoki --single use.

Ballar:
   2 = matn savolga to'liq javob beradi;  1 = qisman / bog'liq, lekin to'liq javob emas;  0 = javob bermaydi.
"""
import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter

HTML = r"""<!doctype html>
<html lang="uz"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Relevantlik izohi</title>
<style>
:root{--bg:#fafaf8;--fg:#1d1d1b;--mut:#6b6b66;--card:#fff;--line:#e3e2dc;--acc:#2f5d8a;--ok:#2e7d4f;--mid:#b07d12;--no:#a33b3b}
@media (prefers-color-scheme:dark){:root{--bg:#191917;--fg:#ecebe6;--mut:#a3a29b;--card:#23231f;--line:#3a3934;--acc:#7fb0e0;--ok:#6cc08d;--mid:#e0b04f;--no:#e07a7a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:860px;margin:0 auto;padding:16px}
header{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;justify-content:space-between;margin-bottom:12px}
.mut{color:var(--mut);font-size:14px}.bar{height:6px;background:var(--line);border-radius:3px;overflow:hidden;margin:8px 0 16px}
.bar>i{display:block;height:100%;background:var(--acc)}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;margin-bottom:12px}
.q{font-size:19px;font-weight:600}.doc{white-space:pre-wrap;max-height:48vh;overflow:auto}
.btns{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}
button{font:inherit;padding:12px 8px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--fg);cursor:pointer}
button.sel{outline:3px solid var(--acc)}.b2{border-color:var(--ok)}.b1{border-color:var(--mid)}.b0{border-color:var(--no)}
.nav{display:flex;gap:8px;flex-wrap:wrap;margin-top:12px}.nav button{flex:1;min-width:120px}
textarea{width:100%;font:inherit;padding:8px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--fg)}
kbd{border:1px solid var(--line);border-radius:4px;padding:0 5px;font-size:13px}
</style></head><body><main>
<header><div><b>Relevantlik izohi</b> <span class="mut" id="who"></span></div><div class="mut" id="cnt"></div></header>
<div class="bar"><i id="prog"></i></div>
<div class="card"><div class="mut">Savol</div><div class="q" id="q"></div></div>
<div class="card"><div class="mut" id="dt"></div><div class="doc" id="d"></div></div>
<div class="btns">
 <button class="b2" data-s="2"><b>2</b> — toʻliq javob beradi</button>
 <button class="b1" data-s="1"><b>1</b> — qisman / bogʻliq</button>
 <button class="b0" data-s="0"><b>0</b> — javob bermaydi</button>
</div>
<div class="card" style="margin-top:12px"><div class="mut">Izoh (ixtiyoriy): savol notoʻgʻri, matn buzilgan va h.k.</div><textarea id="note" rows="2"></textarea></div>
<div class="nav"><button id="prev">← Oldingi</button><button id="next">Keyingi →</button><button id="skip">Birinchi baholanmagan</button><button id="dl">Yuklab olish (JSON)</button></div>
<p class="mut">Tugmalar: <kbd>2</kbd> <kbd>1</kbd> <kbd>0</kbd> — baho va keyingisi; <kbd>←</kbd> <kbd>→</kbd> — oʻtish. Natija shu brauzerda avtomatik saqlanadi; tugatgach JSON faylni yuklab olib yuboring.</p>
</main>
<script>
const DATA = __DATA__; const WHO = __WHO__; const KEY = "uzrag_izoh_" + WHO + "_" + DATA.length + "_" + __HASH__;
let st = {}; try { st = JSON.parse(localStorage.getItem(KEY) || "{}") || {}; } catch (e) { st = {}; }
let i = 0; const byId = id => document.getElementById(id);
function save(){ try { localStorage.setItem(KEY, JSON.stringify(st)); } catch (e) {} }
// Pool kengaytirilib HTML qayta yaratilsa (yangi KEY), shu izohlovchining eski kalitlardagi baholari pair_id bo'yicha
// ko'chiriladi (faqat DATA dagi juftliklar; pair_id savol matnini ham o'z ichiga oladi).
try { const ids = new Set(DATA.map(p => p.pair_id)), pre = "uzrag_izoh_" + WHO + "_"; let moved = 0;
  for (let j = 0; j < localStorage.length; j++) { const k = localStorage.key(j);
    if (!k || k === KEY || !k.startsWith(pre) || !/^\d+_[0-9a-f]+$/.test(k.slice(pre.length))) continue;
    const o = JSON.parse(localStorage.getItem(k) || "{}") || {};
    for (const id in o) if (ids.has(id) && !st[id]) { st[id] = o[id]; moved++; } }
  if (moved) save(); } catch (e) {}
function done(){ return DATA.filter(p => st[p.pair_id] && st[p.pair_id].s !== undefined).length; }
function show(){
  const p = DATA[i], a = st[p.pair_id] || {};
  byId("who").textContent = "izohlovchi: " + WHO; byId("q").textContent = p.query;
  byId("dt").textContent = (p.doc_title || "Matn") ; byId("d").textContent = p.doc_text;
  byId("note").value = a.note || ""; const n = done();
  byId("cnt").textContent = (i+1) + " / " + DATA.length + " · baholangan: " + n; byId("prog").style.width = (100*n/DATA.length) + "%";
  document.querySelectorAll(".btns button").forEach(b => b.classList.toggle("sel", a.s !== undefined && String(a.s) === b.dataset.s));
  byId("d").scrollTop = 0;
}
function setScore(s){ const p = DATA[i]; st[p.pair_id] = Object.assign(st[p.pair_id] || {}, {s: s, t: new Date().toISOString()}); save(); if (i < DATA.length-1) i++; show(); }
// blur: fokus bosilgan tugmada qolsa, Space/Enter keyingi (ko'rilmagan) juftlikka ham shu bahoni qo'yardi
document.querySelectorAll(".btns button").forEach(b => b.onclick = () => { b.blur(); setScore(+b.dataset.s); });
byId("note").oninput = () => { const p = DATA[i]; st[p.pair_id] = Object.assign(st[p.pair_id] || {}, {note: byId("note").value}); save(); };
byId("prev").onclick = () => { if (i > 0) i--; show(); }; byId("next").onclick = () => { if (i < DATA.length-1) i++; show(); };
byId("skip").onclick = () => { const k = DATA.findIndex(p => !(st[p.pair_id] && st[p.pair_id].s !== undefined)); if (k >= 0) { i = k; show(); } };
byId("dl").onclick = () => { const out = {annotator: WHO, n: DATA.length, labels: DATA.map(p => ({pair_id: p.pair_id, qid: p.qid, doc_id: p.doc_id, score: (st[p.pair_id] && st[p.pair_id].s !== undefined) ? st[p.pair_id].s : null, note: st[p.pair_id] ? (st[p.pair_id].note || "") : ""}))};
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], {type: "application/json"})); a.download = "izoh_" + WHO + ".json"; a.click(); };
document.addEventListener("keydown", e => { if (e.target.tagName === "TEXTAREA" || e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
  if (["0","1","2"].includes(e.key)) setScore(+e.key); else if (e.key === "ArrowRight") byId("next").click(); else if (e.key === "ArrowLeft") byId("prev").click(); });
const k0 = DATA.findIndex(p => !(st[p.pair_id] && st[p.pair_id].s !== undefined)); i = k0 >= 0 ? k0 : 0; show();
</script></body></html>"""


def js_literal(o):
    """<script> ichiga xavfsiz joylanadigan JSON: har bir '<' (</script>, <!-- ...) va U+2028/2029 qochiriladi.
    JSON'da '<' faqat satr ichida uchraydi, u yerda \\u003c ham JSON, ham JS uchun o'sha belgi."""
    return (json.dumps(o, ensure_ascii=False).replace("<", "\\u003c")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


def build_html(args):
    pool = [json.loads(l) for l in open(args.pool, encoding="utf-8") if l.strip()]
    for p in pool:
        for k in ("pair_id", "qid", "query", "doc_id", "doc_text"):
            if k not in p:
                raise SystemExit(f"pool qatorida '{k}' yo'q: {p}")
    rnd = random.Random(int(hashlib.sha1(args.annotator.encode()).hexdigest()[:8], 16))
    if not args.keep_order:
        rnd.shuffle(pool)
    keep = ("pair_id", "qid", "query", "doc_id", "doc_title", "doc_text")
    data = [{k: p.get(k) for k in keep} for p in pool]
    h = hashlib.sha1(json.dumps([p["pair_id"] for p in data]).encode()).hexdigest()[:8]
    subs = {"DATA": js_literal(data), "WHO": js_literal(args.annotator), "HASH": js_literal(h)}
    # bir o'tishda almashtirish: joylangan ma'lumot ichidagi "__WHO__" kabi matn qayta almashtirilmaydi
    page = re.sub(r"__(DATA|WHO|HASH)__", lambda m: subs[m.group(1)], HTML)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"{len(data)} juftlik -> {args.out} (izohlovchi {args.annotator})")


def cohen_kappa(a, b, labels, weights=None):
    """a, b: teng uzunlikdagi baholar. weights: None (oddiy) yoki 'linear'."""
    n = len(a)
    if n == 0:
        return float("nan")
    idx = {l: i for i, l in enumerate(labels)}
    k = len(labels)
    obs = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b):
        obs[idx[x]][idx[y]] += 1
    pa = [sum(obs[i]) / n for i in range(k)]
    pb = [sum(obs[i][j] for i in range(k)) / n for j in range(k)]
    w = [[(abs(i - j) / (k - 1) if weights == "linear" else float(i != j)) for j in range(k)] for i in range(k)]
    do = sum(w[i][j] * obs[i][j] / n for i in range(k) for j in range(k))
    de = sum(w[i][j] * pa[i] * pb[j] for i in range(k) for j in range(k))
    return 1.0 - do / de if de else float("nan")


def load_labels(path):
    """Izoh fayli -> {pair_id: yozuv} (bahosi yo'q / null bo'lganlar tashlanadi)."""
    return {x["pair_id"]: x for x in json.load(open(path, encoding="utf-8"))["labels"] if x.get("score") is not None}


def no_nan(v):
    """JSON'ga yaroqsiz NaN (masalan ikkala izohlovchi bitta toifani ishlatganda kappa) -> None."""
    if isinstance(v, float) and v != v:
        return None
    if isinstance(v, dict):
        return {k: no_nan(x) for k, x in v.items()}
    if isinstance(v, list):
        return [no_nan(x) for x in v]
    return v


def kappa(args):
    """Kelishuv (faqat ikkala izohlovchi baholagan juftliklar bo'yicha) va yakuniy qrels. qrels qoidasi:
    hakam fayli (--adjudication) qaysi juftlikni baholagan bo'lsa - hakam bahosi (har qanday juftlik uchun);
    aks holda ikkala baho bir xil bo'lsa - o'sha, farq qilsa - minimum (hal qilinmagan kelishmovchilik);
    faqat bitta izohlovchi baholagan juftlik: --single drop (standart; qrels ga kirmaydi) yoki use (o'sha baho)."""
    A, B = load_labels(args.a), load_labels(args.b)
    common = sorted(set(A) & set(B))
    a = [A[p]["score"] for p in common]
    b = [B[p]["score"] for p in common]
    only_a, only_b = len(set(A) - set(B)), len(set(B) - set(A))
    res = {"n_common": len(common), "only_a": only_a, "only_b": only_b,
           "agreement": sum(x == y for x, y in zip(a, b)) / len(common) if common else None,
           "kappa_3": cohen_kappa(a, b, [0, 1, 2]), "kappa_3_linear": cohen_kappa(a, b, [0, 1, 2], "linear"),
           "kappa_binary": cohen_kappa([int(x >= 1) for x in a], [int(y >= 1) for y in b], [0, 1]),
           "kappa_binary_strict": cohen_kappa([int(x == 2) for x in a], [int(y == 2) for y in b], [0, 1]),
           "dist_a": dict(Counter(a)), "dist_b": dict(Counter(b))}
    if only_a or only_b:
        print(f"OGOHLANTIRISH: faqat bitta izohlovchi baholagan juftliklar bor (faqat A: {only_a}, faqat B: {only_b});"
              f" --single {args.single}: " + ("qrels ga kirmaydi" if args.single == "drop" else "o'sha baho olinadi"),
              file=sys.stderr)
    adj = load_labels(args.adjudication) if args.adjudication else {}
    meta = {**adj, **B, **A}  # qid / doc_id (faqat hakam baholagan juftliklar uchun - hakam faylidan)
    qrels, disagree = {}, []
    n_single_used = n_single_dropped = n_adj = 0
    for p in sorted(set(A) | set(B) | set(adj)):
        x = A[p]["score"] if p in A else None
        y = B[p]["score"] if p in B else None
        if p in adj:
            s = adj[p]["score"]
            n_adj += 1
        elif x is not None and y is not None:
            if x == y:
                s = x
            else:
                s = min(x, y)
                disagree.append({"pair_id": p, "qid": A[p]["qid"], "doc_id": A[p]["doc_id"], "a": x, "b": y,
                                 "note_a": A[p].get("note", ""), "note_b": B[p].get("note", "")})
        elif args.single == "use":
            s = x if x is not None else y
            n_single_used += 1
        else:
            n_single_dropped += 1
            continue
        qrels.setdefault(meta[p]["qid"], {})[meta[p]["doc_id"]] = s
    res.update({"adjudicated": n_adj, "single_annotated_used": n_single_used,
                "single_annotated_dropped": n_single_dropped, "unresolved_disagreements": len(disagree)})
    res = no_nan(res)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"agreement": res, "qrels": qrels, "disagreements": disagree}, f, ensure_ascii=False, indent=1,
                      allow_nan=False)
        print(f"-> {args.out} (qrels: {len(qrels)} savol; hal qilinmagan kelishmovchilik: {len(disagree)})")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("html")
    h.add_argument("--pool", required=True)
    h.add_argument("--annotator", required=True)
    h.add_argument("--out", required=True)
    h.add_argument("--keep-order", action="store_true")
    k = sub.add_parser("kappa")
    k.add_argument("a")
    k.add_argument("b")
    k.add_argument("--adjudication", help="hakam izoh fayli: undagi baho har qanday juftlik uchun yakuniy")
    k.add_argument("--single", choices=["drop", "use"], default="drop",
                   help="faqat bitta izohlovchi baholagan juftliklar: drop - qrels ga kirmaydi, use - o'sha baho")
    k.add_argument("--out")
    args = ap.parse_args(argv)
    build_html(args) if args.cmd == "html" else kappa(args)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Yangi o'zbekcha to'plam savollarini Claude (Claude Code subagentlari) bilan yaratish uchun eksport/import.

uzrag_savollar.py bilan AYNAN bir xil: manba tanlovi (sample, seed), system prompt (PROMPT_VERSION, hozir v4; system_for), user xabari
(build_user), javob tekshiruvi (parse_json: uchala maydon, 2-30 so'z, kirill ulushi >= 0.7) va yozuvlar
(make_records: text_cyr, overlap maydonlari). Farqi faqat generatorda: API o'rniga Claude Code workflow agentlari
partiya fayllarini o'qib, savollarni yozadi (1-agent: qoralama, 2-agent: tanqidchi - tekshiradi va tuzatadi).

    # 1) partiyalarga bo'lish (har biri --batch ta manba; system prompt va user xabari tayyor holda)
    python uzrag_claude.py export --src data/uzrag/lex_moddalar.jsonl --n 300 --batch 25 \
        --outdir data/uzrag/claude/lex
    # 2) agentlar har bir batch_XXX.json uchun batch_XXX.out.json yozadi:
    #    {"model": "...", "items": [{"id", "rasmiy", "sozlashuv", "sozlashuv_kirill",
    #                                "revised": bool, "draft": {...} (o'zgargan bo'lsa), "note": "..."}]}
    # 3) yig'ish va tekshirish (uzrag_savollar.py chiqishi bilan bir xil format)
    python uzrag_claude.py import --src data/uzrag/lex_moddalar.jsonl --rawdir data/uzrag/claude/lex \
        --out data/uzrag/savollar_claude_lex.jsonl

Qayta tiklanuvchanlik: API seed/temperature yo'q; buning o'rniga partiya fayllari (aniq prompt), agentlarning
xom chiqishi (qoralama va tuzatilgan variant) va model nomi saqlanadi. Maqolada "generator: Claude (model nomi),
2 bosqich (qoralama + tanqidchi), so'ng 2 odam tekshiruvi" deb yoziladi.
"""
import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import uzrag_savollar as S  # noqa: E402

BACKEND = "claude-code"


def load_recs(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def export(args):
    recs = load_recs(args.src)
    chosen = S.sample(recs, args.n, args.seed, args.min_words, args.max_words)
    if not chosen:
        raise SystemExit("hech qanday manba tanlanmadi (--min-words/--max-words?)")
    os.makedirs(args.outdir, exist_ok=True)
    old = glob.glob(os.path.join(args.outdir, "batch_*.json"))
    if old and not args.force:
        raise SystemExit(f"{args.outdir} da partiyalar bor ({len(old)} fayl); --force bering yoki boshqa papka")
    n_batches = 0
    for b in range(0, len(chosen), args.batch):
        part = chosen[b:b + args.batch]
        systems = {S.system_for(r) for r in part}
        if len(systems) != 1:  # lex va wiki aralashsa har bir manba uchun alohida prompt kerak bo'lardi
            raise SystemExit("bitta partiyada turli manba turlari (lex/wiki): --src ni alohida bering")
        out = {"prompt_version": S.PROMPT_VERSION, "src": os.path.basename(args.src), "seed": args.seed,
               "batch": b // args.batch, "system": systems.pop(),
               "items": [{"id": r["id"], "user": S.build_user(r)} for r in part]}
        fp = os.path.join(args.outdir, f"batch_{b // args.batch:03d}.json")
        with open(fp, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
        n_batches += 1
    meta = {"src": args.src, "n": args.n, "chosen": len(chosen), "seed": args.seed, "batch": args.batch,
            "min_words": args.min_words, "max_words": args.max_words, "n_batches": n_batches,
            "prompt_version": S.PROMPT_VERSION, "ids": [r["id"] for r in chosen]}
    with open(os.path.join(args.outdir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f"{len(recs)} manba, tanlandi {len(chosen)} -> {n_batches} partiya: {args.outdir}")


def collect(rawdir):
    """batch_*.out.json fayllaridan {id: item} va model nomlari. Takroriy id xato."""
    items, models, files = {}, set(), sorted(glob.glob(os.path.join(rawdir, "batch_*.out.json")))
    for fp in files:
        d = json.load(open(fp, encoding="utf-8"))
        models.add(d.get("model") or "?")
        for it in d.get("items", []):
            if it.get("id") in items:
                raise SystemExit(f"takroriy id {it.get('id')} ({fp})")
            items[it.get("id")] = it
    return items, models, files


def do_import(args):
    recs = {r["id"]: r for r in load_recs(args.src)}
    meta_fp = os.path.join(args.rawdir, "meta.json")
    expected = json.load(open(meta_fp, encoding="utf-8"))["ids"] if os.path.exists(meta_fp) else None
    items, models, files = collect(args.rawdir)
    if not files:
        raise SystemExit(f"{args.rawdir} da batch_*.out.json yo'q")
    unknown = [i for i in items if i not in recs or (expected is not None and i not in set(expected))]
    if unknown:
        raise SystemExit(f"tanlanmagan/noma'lum id'lar: {unknown[:5]} ... ({len(unknown)})")
    order = expected if expected is not None else sorted(items)
    n_ok, bad, missing, n_rev = 0, [], [], 0
    with open(args.out, "w", encoding="utf-8") as fo:
        for sid in order:
            it = items.get(sid)
            if it is None:
                missing.append(sid)
                continue
            qs = S.parse_json(json.dumps({k: it.get(k) for k in S.FIELDS}, ensure_ascii=False))
            if not qs:
                bad.append(sid)
                fo.write(json.dumps({"src_id": sid, "error": "parse", "raw": {k: it.get(k) for k in S.FIELDS}},
                                    ensure_ascii=False) + "\n")
                continue
            revised = bool(it.get("revised"))
            n_rev += revised
            meta = {"model": args.model or (sorted(models)[0] if len(models) == 1 else ",".join(sorted(models))),
                    "backend": BACKEND, "prompt": S.PROMPT_VERSION, "seed": None, "critic_revised": revised}
            for rec in S.make_records(recs[sid], qs, meta):
                if revised and isinstance(it.get("draft"), dict):
                    key = "rasmiy" if rec["style"] == "rasmiy" else "sozlashuv"
                    rec["draft_text"] = it["draft"].get(key)
                    if rec["style"] == "sozlashuv":
                        rec["draft_text_cyr"] = it["draft"].get("sozlashuv_kirill")
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_ok += 1
    print(f"{len(files)} fayl, {len(items)} manba: yozildi {n_ok} ({2 * n_ok} savol), tanqidchi o'zgartirgan "
          f"{n_rev}, tekshiruvdan o'tmadi {len(bad)}, yo'q {len(missing)} -> {args.out}")
    if bad:
        print(f"  tekshiruvdan o'tmagan: {bad[:10]}")
    if missing:
        print(f"  javobsiz manbalar: {missing[:10]}{' ...' if len(missing) > 10 else ''}")
    return {"ok": n_ok, "bad": bad, "missing": missing, "revised": n_rev}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--src", required=True)
    e.add_argument("--n", type=int, default=300)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--min-words", type=int, default=25)
    e.add_argument("--max-words", type=int, default=400)
    e.add_argument("--batch", type=int, default=25)
    e.add_argument("--outdir", required=True)
    e.add_argument("--force", action="store_true")
    i = sub.add_parser("import")
    i.add_argument("--src", required=True)
    i.add_argument("--rawdir", required=True)
    i.add_argument("--out", required=True)
    i.add_argument("--model", default=None, help="model nomi (standart: .out.json fayllaridagi 'model')")
    args = ap.parse_args(argv)
    if args.cmd == "export":
        if args.batch < 1 or args.n < 1:
            raise SystemExit("--batch va --n >= 1")
        export(args)
    else:
        do_import(args)


if __name__ == "__main__":
    main()

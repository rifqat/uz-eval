#!/usr/bin/env python3
"""
Hugging Face modellarini DGX'da AYNAN Mac'dagi versiyada (commit SHA) va aynan o'sha fayllar bilan tayyorlash.

Nega kerak: run_A.sh / run_B.sh HF_HUB_OFFLINE=1 bilan ishlaydi va modellarni repo nomi bo'yicha (refs/main) yuklaydi.
Oddiy `hf download` eng yangi main'ni olib keladi - u Mac'dagidan farq qilishi mumkin (natijalar solishtirilmaydi).
Shuning uchun:
  1) Mac'da:  python modellar.py manifest --out modellar_mac.json
     -> har bir kerakli repo uchun Mac keshidagi commit SHA, refs/main ga bog'liqligi va snapshot'dagi fayllar ro'yxati.
  2) DGX'da: HF_HOME=/raid/.../hf_cache python modellar.py yukla --manifest modellar_mac.json
     -> har bir repo aynan shu SHA da, faqat shu fayllar bilan yuklanadi; refs/main shu SHA ga yoziladi (offline
        yuklash Mac'dagi versiyani topishi uchun). HF_HOME berilmasa ishlamaydi: umumiy ~/.cache dagi refs/main ni
        o'zgartirish shu mashinadagi boshqa servislarga ta'sir qilishi mumkin.
  3) python modellar.py tekshir --manifest modellar_mac.json   (offline: hamma fayl va refs/main joyidami)

Ro'yxat: compare_uz_retrieval.EMBEDDERS/RERANKERS dagi hf (+ revision) lar (Mac keshida borlari), NLLB uchtasi va
trust_remote_code kod repolari (jina, nomic, gte). Keshda yo'q yozuvlar (masalan mxbai_base) e'lon qilinib tashlanadi.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# Model yozuvlarida ko'rinmaydigan, lekin trust_remote_code bilan yuklanadigan kod repolari (auto_map orqali)
CODE_REPOS = ["jinaai/xlm-roberta-flash-implementation", "nomic-ai/nomic-bert-2048", "Alibaba-NLP/new-impl"]
# Mac keshidagi, lekin loyihada ishlatilmaydigan qoldiqlar (manifestga kirmaydi)
UNUSED = {"unsloth/bge-small-en-v1.5", "unsloth/gemma-4-E4B-it", "google/embeddinggemma-300m"}


def repo_dir(cache, repo):
    return os.path.join(cache, "models--" + repo.replace("/", "--"))


def default_cache():
    from huggingface_hub import constants
    return constants.HF_HUB_CACHE


def wanted_repos():
    """[(repo, pinned_revision_or_None, used_by)]"""
    import compare_uz_retrieval as cur
    import nllb_tarjima as nt
    out = {}
    for kind, reg in (("embedder", cur.EMBEDDERS), ("reranker", cur.RERANKERS)):
        for key, cfg in reg.items():
            hf = cfg.get("hf")
            if not hf:
                continue  # tfidf, bm25 ...
            rev = cfg.get("revision")
            k = (hf, rev)
            out.setdefault(k, []).append(f"{kind}:{key}")
    for key, hf in nt.MODELS.items():
        out.setdefault((hf, None), []).append(f"nllb:{key}")
    for hf in CODE_REPOS:
        out.setdefault((hf, None), []).append("remote_code")
    return [(hf, rev, used) for (hf, rev), used in out.items()]


def snapshot_files(snap_dir):
    files, size = [], 0
    for root, _, names in os.walk(snap_dir):
        for n in names:
            p = os.path.join(root, n)
            files.append(os.path.relpath(p, snap_dir))
            try:
                size += os.path.getsize(p)  # symlink -> blob hajmi
            except OSError:
                pass
    return sorted(files), size


def manifest(args):
    cache = args.cache or default_cache()
    entries, skipped = [], []
    for hf, rev, used in sorted(wanted_repos()):
        if hf in UNUSED:
            continue
        d = repo_dir(cache, hf)
        if not os.path.isdir(d):
            skipped.append((hf, used, "keshda yo'q"))
            continue
        refs_main = None
        rp = os.path.join(d, "refs", "main")
        if os.path.exists(rp):
            refs_main = open(rp).read().strip()
        sha = rev or refs_main
        snap = os.path.join(d, "snapshots", sha or "")
        if not sha or not os.path.isdir(snap):
            skipped.append((hf, used, f"snapshot yo'q (sha={sha})"))
            continue
        files, size = snapshot_files(snap)
        entries.append({"repo": hf, "revision": sha, "pinned_in_code": bool(rev), "set_refs_main": rev is None,
                        "used_by": used, "files": files, "bytes": size})
    out = {"source": "Mac HF cache", "cache": cache, "n": len(entries),
           "total_gb": round(sum(e["bytes"] for e in entries) / 2**30, 2), "entries": entries,
           "skipped": [{"repo": h, "used_by": u, "why": w} for h, u, w in skipped]}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"{len(entries)} repo, {out['total_gb']} GB -> {args.out}")
    for s in out["skipped"]:
        print(f"  tashlandi: {s['repo']} ({', '.join(s['used_by'])}): {s['why']}")


def check(entries, cache):
    problems = []
    for e in entries:
        d = repo_dir(cache, e["repo"])
        snap = os.path.join(d, "snapshots", e["revision"])
        missing = [f for f in e["files"] if not os.path.exists(os.path.join(snap, f))]
        if missing:
            problems.append(f"{e['repo']}@{e['revision'][:10]}: {len(missing)} fayl yo'q (masalan {missing[0]})")
        if e["set_refs_main"]:
            rp = os.path.join(d, "refs", "main")
            got = open(rp).read().strip() if os.path.exists(rp) else None
            if got != e["revision"]:
                problems.append(f"{e['repo']}: refs/main={got} (kerak {e['revision']})")
    return problems


def yukla(args):
    if not os.environ.get("HF_HOME") and not args.allow_default_cache:
        raise SystemExit("HF_HOME berilmagan. Loyiha uchun alohida kesh bering, masalan:\n"
                         "  HF_HOME=/raid/Projects/embedding_reranker_rag/hf_cache python modellar.py yukla ...\n"
                         "(umumiy ~/.cache dagi refs/main o'zgarsa, shu mashinadagi boshqa servislarga ta'sir qilishi "
                         "mumkin; baribir kerak bo'lsa --allow-default-cache)")
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        raise SystemExit("HF_HUB_OFFLINE=1 o'rnatilgan - yuklash uchun uni olib tashlang")
    from huggingface_hub import snapshot_download
    m = json.load(open(args.manifest, encoding="utf-8"))
    cache = default_cache()
    entries = [e for e in m["entries"] if not args.only or any(o in e["repo"] for o in args.only)]
    print(f"HF kesh: {cache}; {len(entries)} repo, ~{sum(e['bytes'] for e in entries) / 2**30:.1f} GB")
    failed = []
    for i, e in enumerate(entries, 1):
        print(f"[{i}/{len(entries)}] {e['repo']} @ {e['revision'][:12]} ({e['bytes'] / 2**30:.2f} GB, "
              f"{len(e['files'])} fayl)", flush=True)
        try:  # bitta repo xatosi (masalan gated) qolganlarini to'xtatmasin
            snapshot_download(e["repo"], revision=e["revision"], allow_patterns=e["files"],
                              max_workers=args.workers)
        except Exception as ex:  # noqa: BLE001
            print(f"  XATO: {type(ex).__name__}: {str(ex)[:300]}")
            failed.append(e["repo"])
            continue
        if e["set_refs_main"]:
            refs = os.path.join(repo_dir(cache, e["repo"]), "refs")
            os.makedirs(refs, exist_ok=True)
            with open(os.path.join(refs, "main"), "w") as f:
                f.write(e["revision"])
    if failed:
        print(f"Yuklanmadi ({len(failed)}): {', '.join(failed)}")
        print("  Gated repo bo'lsa: foydalanuvchi o'zi kiradi (HF_HOME ni ko'rsatib):  HF_HOME=$HF_HOME .venv/bin/hf auth login")
        print("  keyin qayta: python modellar.py yukla --only " + " ".join(r.split("/")[-1] for r in failed))
    problems = check(entries, cache)
    if problems:
        print("MUAMMOLAR:")
        for p in problems:
            print("  " + p)
        raise SystemExit(1)
    print("Hammasi joyida: barcha repolar Mac'dagi commit'da, refs/main to'g'ri.")


def tekshir(args):
    m = json.load(open(args.manifest, encoding="utf-8"))
    cache = default_cache()
    problems = check(m["entries"], cache)
    print(f"HF kesh: {cache}; {len(m['entries'])} repo tekshirildi")
    for p in problems:
        print("  " + p)
    if problems:
        raise SystemExit(1)
    print("Hammasi joyida.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("manifest")
    a.add_argument("--out", default="modellar_mac.json")
    a.add_argument("--cache", default=None, help="HF hub keshi (standart: huggingface_hub sozlamasi)")
    b = sub.add_parser("yukla")
    b.add_argument("--manifest", default="modellar_mac.json")
    b.add_argument("--only", nargs="*", default=None, help="faqat nomida shu qism bor repolar")
    b.add_argument("--workers", type=int, default=8)
    b.add_argument("--allow-default-cache", action="store_true")
    c = sub.add_parser("tekshir")
    c.add_argument("--manifest", default="modellar_mac.json")
    args = ap.parse_args(argv)
    {"manifest": manifest, "yukla": yukla, "tekshir": tekshir}[args.cmd](args)


if __name__ == "__main__":
    main()

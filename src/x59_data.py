"""Build the X-59 photo dataset from the NASA Image and Video Library.

Three steps, each a command:

  python -m src.x59_data download   # NASA API -> data/x59/raw/*.jpg + data/x59/metadata.csv
  python -m src.x59_data curate     # automatic filtering -> data/x59/review.csv + contact sheets
      (open data/x59/review/sheet_*.jpg, fix any wrong decisions in the `keep` column of review.csv)
  python -m src.x59_data mark keep 101 105 230-236    # record decisions by thumbnail number
  python -m src.x59_data split --only_marked          # -> data/x59/manifest.csv + docs/data_curation.md

Curation rules (all decisions are written to review.csv with a reason):
  * artist illustrations / renders -> kept separately as an out-of-distribution test set ("ood")
  * not the whole aircraft (lab rigs, wind-tunnel models, cockpit, engine parts) -> excluded
  * photos dated before SINCE -> excluded (the aircraft wasn't built yet: these are earlier
    research campaigns, chase planes, meetings) and left off the contact sheets
  * images smaller than MIN_SIDE pixels -> excluded
  * exact or near-exact duplicates (perceptual hash) -> only the first copy is kept
  * photos from the same photo shoot (same NASA job number) or near-duplicates go to the
    SAME split, so the test set never contains a near-copy of a training photo

API docs: https://images.nasa.gov/docs/images.nasa.gov_api_docs.pdf
Images: courtesy of NASA, used under https://www.nasa.gov/nasa-brand-center/images-and-media/

[Provided scaffolding: generated with Claude (Anthropic); see ATTRIBUTION.md]
"""
import argparse
import csv
import io
import random
import re
import time
from collections import Counter, defaultdict

from PIL import Image, ImageDraw

from . import config

API = "https://images-api.nasa.gov/search"
QUERIES = ["X-59", "Quesst", "QueSST", "low-boom flight demonstrator"]
MUST_MENTION = re.compile(r"x-?59|quesst|low[- ]boom flight demonstrator|\blbfd\b", re.I)
MAX_SIDE = 768        # downloaded images are resized so the long side is at most this
MIN_SIDE = 400        # smaller images are excluded
SINCE = "2023-01-01"  # earlier photos can't show the finished X-59 (rolled out Jan 2024, first flight Oct 2025)

RENDER_WORDS = re.compile(r"illustrat|artist|concept|render|graphic|animation|infographic|"
                          r"\bcfd\b|computational fluid|logo|patch|poster|virtual background", re.I)
PART_WORDS = re.compile(r"\bsil\b|systems? integration lab|simulator|wind tunnel|scale model|"
                        r"\bmodel\b|nozzle|\bengine\b|cockpit|\bxvs\b|external vision|"
                        r"\bpanel\b|\bwing (?:section|assembly)|tail section|test fixture|"
                        r"\bsensor\b|probe|headset|pilot portrait|team photo|group photo", re.I)

RAW_META = config.X59_DIR / "metadata.csv"   # kept in git so the dataset is documented
REVIEW = config.X59_DIR / "review.csv"
SHEETS = config.X59_DIR / "review"
META_FIELDS = ["nasa_id", "file", "title", "date_created", "center", "keywords", "description", "url"]


# ====================================================================== download
def _get(session, url, **params):
    for attempt in range(4):
        try:
            r = session.get(url, params=params or None, timeout=60)
            r.raise_for_status()
            return r
        except Exception as e:                                  # network hiccup: wait and retry
            if attempt == 3:
                raise
            print(f"  retry {attempt + 1} after error: {e}")
            time.sleep(2 ** attempt)


def _best_image_url(session, item):
    """Prefer ~large, then ~medium, then ~orig. Older items only list a thumbnail in `links`;
    for those, the item's `href` points to a JSON list of every available file."""
    order = ("~large.jpg", "~medium.jpg", "~orig.jpg")
    hrefs = [l.get("href", "") for l in item.get("links", [])]
    for suffix in order:
        for h in hrefs:
            if h.lower().endswith(suffix):
                return h
    if item.get("href"):
        files = _get(session, item["href"]).json()
        for suffix in order:
            for h in files:
                if h.lower().endswith(suffix):
                    return h
    return None


def search_all(session):
    """Every image item for all QUERIES, de-duplicated by nasa_id, kept only if it mentions the X-59."""
    found = {}
    for q in QUERIES:
        page = 1
        while True:
            data = _get(session, API, q=q, media_type="image", page=page, page_size=100).json()
            items = data["collection"].get("items", [])
            for it in items:
                d = it["data"][0]
                text = " ".join([d.get("title", ""), d.get("description", ""), " ".join(d.get("keywords", []))])
                if d["nasa_id"] not in found and MUST_MENTION.search(text):
                    found[d["nasa_id"]] = it
            has_next = any(l.get("rel") == "next" for l in data["collection"].get("links", []))
            print(f"query '{q}' page {page}: {len(items)} items ({len(found)} unique so far)")
            if not items or not has_next:
                break
            page += 1
    return found


def _safe(nasa_id):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", nasa_id)


def download(session=None):
    import requests
    session = session or requests.Session()
    config.X59_RAW.mkdir(parents=True, exist_ok=True)
    items = search_all(session)
    old_urls = {r["nasa_id"]: r["url"] for r in csv.DictReader(open(RAW_META))} if RAW_META.exists() else {}
    rows = []
    for n, (nasa_id, it) in enumerate(sorted(items.items()), 1):
        d = it["data"][0]
        fname = _safe(nasa_id) + ".jpg"
        out = config.X59_RAW / fname
        url = old_urls.get(nasa_id, "")
        if not out.exists():
            url = _best_image_url(session, it)
            if url is None:
                print(f"  no image file for {nasa_id}, skipped"); continue
            img = Image.open(io.BytesIO(_get(session, url).content)).convert("RGB")
            img.thumbnail((MAX_SIDE, MAX_SIDE))
            img.save(out, quality=92)
            time.sleep(0.1)                                     # be polite to the API
        rows.append({"nasa_id": nasa_id, "file": fname, "title": d.get("title", ""),
                     "date_created": d.get("date_created", "")[:10], "center": d.get("center", ""),
                     "keywords": "; ".join(d.get("keywords", [])),
                     "description": " ".join(d.get("description", "").split())[:500], "url": url})
        if n % 25 == 0:
            print(f"downloaded {n}/{len(items)}")
    with open(RAW_META, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=META_FIELDS); w.writeheader(); w.writerows(rows)
    print(f"saved {len(rows)} images and {RAW_META}")


# ====================================================================== curate
def dhash(img, size=8):
    """64-bit difference hash: robust to resizing and recompression, used to find near-duplicates."""
    g = img.convert("L").resize((size + 1, size), Image.LANCZOS)
    px = list(g.getdata())
    bits = 0
    for r in range(size):
        for c in range(size):
            bits = (bits << 1) | (px[r * (size + 1) + c] > px[r * (size + 1) + c + 1])
    return bits


def hamming(a, b):
    return bin(a ^ b).count("1")


def shoot_key(nasa_id, date):
    """Photos from one NASA job share an ID prefix, e.g. P21-120-18 and P21-120-36 -> P21-120.
    IDs without a numbered suffix fall back to their date."""
    m = re.match(r"^(.*?)[-_]\d{1,4}$", nasa_id)
    return m.group(1) if m else f"date:{date}"


class _Groups:                                                  # union-find for split groups
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        self.parent[self.find(a)] = self.find(b)


def auto_decide(row, img, since=SINCE):
    text = " ".join([row["title"], row["keywords"], row["description"]])
    if row["date_created"] and row["date_created"] < since:
        return "exclude", f"dated before {since[:4]} (aircraft not built yet)"
    if RENDER_WORDS.search(text):
        return "ood", "artist illustration or render (out-of-distribution test)"
    if PART_WORDS.search(row["title"] + " " + row["keywords"]):
        return "exclude", "not the whole aircraft (lab, model, part or people)"
    if min(img.size) < MIN_SIDE:
        return "exclude", f"too small ({img.size[0]}x{img.size[1]})"
    return "keep", "photo of the aircraft"


def curate(dup_dist=4, group_dist=10, since=SINCE):
    rows = list(csv.DictReader(open(RAW_META)))
    # re-running curate keeps any manual decisions already typed into review.csv
    previous = {r["nasa_id"]: r["keep"] for r in csv.DictReader(open(REVIEW))} if REVIEW.exists() else {}
    hashes, groups = {}, _Groups()
    out = []
    for row in rows:
        img = Image.open(config.X59_RAW / row["file"]).convert("RGB")
        decision, reason = auto_decide(row, img, since)
        h = dhash(img)
        group = shoot_key(row["nasa_id"], row["date_created"])
        groups.find(group)
        if decision != "exclude":
            for other_id, (oh, ogroup, odecision) in hashes.items():
                d = hamming(h, oh)
                if d <= dup_dist and odecision == decision:
                    decision, reason = "exclude", f"duplicate of {other_id}"
                    break
                if d <= group_dist:
                    groups.union(group, ogroup)              # near-copies must share a split
        if decision != "exclude":
            hashes[row["nasa_id"]] = (h, group, decision)
        out.append({"row": len(out), "nasa_id": row["nasa_id"], "file": row["file"],
                    "title": row["title"], "date": row["date_created"], "auto": decision,
                    "reason": reason, "group": group, "keep": previous.get(row["nasa_id"], "")})
    for r in out:
        r["group"] = groups.find(r["group"])
    with open(REVIEW, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    # contact sheets skip the date-excluded photos (hundreds of them); everything else is shown
    contact_sheets([r for r in out if not r["reason"].startswith("dated before")])
    c = Counter(r["auto"] for r in out)
    n_old = sum(r["reason"].startswith("dated before") for r in out)
    print(f"{len(out)} images: {c['keep']} keep, {c['ood']} ood (renders), {c['exclude']} excluded "
          f"({n_old} of them dated before {since[:4]}, not shown on the contact sheets)")
    print(f"Now open {SHEETS}/sheet_*.jpg. To override a decision, put keep / exclude / ood in the "
          f"`keep` column of {REVIEW} (row numbers are printed on each thumbnail). Then run: "
          f"python -m src.x59_data split")


def contact_sheets(rows, per_sheet=48, cols=8, thumb=180):
    SHEETS.mkdir(parents=True, exist_ok=True)
    for old in SHEETS.glob("sheet_*.jpg"):
        old.unlink()
    colors = {"keep": (40, 160, 60), "ood": (40, 90, 200), "exclude": (200, 50, 40)}
    for s in range(0, len(rows), per_sheet):
        chunk = rows[s:s + per_sheet]
        n_rows = (len(chunk) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * thumb, n_rows * (thumb + 22)), "white")
        draw = ImageDraw.Draw(sheet)
        for i, r in enumerate(chunk):
            im = Image.open(config.X59_RAW / r["file"]).convert("RGB")
            im.thumbnail((thumb - 6, thumb - 6))
            x, y = (i % cols) * thumb, (i // cols) * (thumb + 22)
            sheet.paste(im, (x + 3, y + 3))
            top = y + 3 + im.height                                 # label right under the photo
            draw.rectangle([x, top, x + thumb - 1, top + 20], fill=colors[r["auto"]])
            draw.text((x + 4, top + 4), f"#{r['row']} {r['auto']}", fill="white")
        sheet.save(SHEETS / f"sheet_{s // per_sheet + 1:02d}.jpg", quality=85)


# ====================================================================== split
def assign_splits(groups, fractions, seed):
    """Assign whole groups to splits so each split's share of images approaches its target fraction."""
    names = list(groups)
    random.Random(seed).shuffle(names)
    names.sort(key=lambda g: -len(groups[g]))                   # big groups first, ties shuffled
    counts = {s: 0 for s in fractions}
    out = {}
    for g in names:
        total = sum(counts.values()) + len(groups[g])
        split = max(fractions, key=lambda s: fractions[s] * total - counts[s])   # biggest shortfall
        out[g] = split
        counts[split] += len(groups[g])
    return out


def _parse_numbers(tokens):
    nums = []
    for t in " ".join(tokens).replace(",", " ").split():
        if "-" in t:
            a, b = t.split("-")
            nums += list(range(int(a), int(b) + 1))
        else:
            nums.append(int(t))
    return nums


def mark(decision, tokens):
    """Write a decision into review.csv for thumbnail numbers like 12 15 30-34 (clear = undo)."""
    if decision not in ("keep", "exclude", "ood", "clear"):
        raise ValueError("decision must be keep, exclude, ood or clear")
    rows = list(csv.DictReader(open(REVIEW)))
    by_row = {int(r["row"]): r for r in rows}
    nums = _parse_numbers(tokens)
    bad = [n for n in nums if n not in by_row]
    if bad:
        raise ValueError(f"no such row numbers: {bad}")
    for n in nums:
        by_row[n]["keep"] = "" if decision == "clear" else decision
    with open(REVIEW, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    marked = Counter(r["keep"] for r in rows if r["keep"])
    print(f"marked {len(nums)} as {decision}. Totals so far: {dict(marked)}")


def split(test_frac=0.30, val_frac=0.15, only_marked=False):
    rows = list(csv.DictReader(open(REVIEW)))
    for r in rows:
        # only_marked: photos you didn't mark are left out (fast review: just pick the good ones)
        default = "exclude" if only_marked else r["auto"]
        r["final"] = (r["keep"].strip().lower() or default)
        if r["final"] not in ("keep", "exclude", "ood"):
            raise ValueError(f"row {r['row']}: keep column must be keep / exclude / ood, got {r['keep']!r}")
    kept = [r for r in rows if r["final"] == "keep"]
    groups = defaultdict(list)
    for r in kept:
        groups[r["group"]].append(r)
    where = assign_splits(groups, {"test": test_frac, "val": val_frac,
                                   "train_pool": 1 - test_frac - val_frac}, config.DATA_SEED)
    manifest = [{"file": r["file"], "nasa_id": r["nasa_id"], "split": where[r["group"]], "group": r["group"]}
                for r in kept]
    manifest += [{"file": r["file"], "nasa_id": r["nasa_id"], "split": "ood", "group": r["group"]}
                 for r in rows if r["final"] == "ood"]
    with open(config.X59_MANIFEST, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "nasa_id", "split", "group"]); w.writeheader(); w.writerows(manifest)

    n = Counter(m["split"] for m in manifest)
    reasons = Counter("not selected in manual review" if only_marked and not r["keep"].strip()
                      else (r["reason"] if r["final"] == r["auto"] else "manual review")
                      for r in rows if r["final"] == "exclude")
    overrides = sum(1 for r in rows if r["keep"].strip())
    for s, need in (("train_pool", max(config.SHOTS)), ("val", 5), ("test", 15)):
        if n[s] < need:
            print(f"WARNING: only {n[s]} images in {s}; at least {need} recommended")
    lines = ["# X-59 data curation", "",
             "Generated by `python -m src.x59_data split`. Source: NASA Image and Video Library API "
             f"(queries: {', '.join(QUERIES)}).", "",
             "| Step | Images |", "| --- | --- |",
             f"| Downloaded (unique NASA IDs mentioning the X-59) | {len(rows)} |"]
    lines += [f"| Excluded: {k} | {v} |" for k, v in reasons.most_common()]
    lines += [f"| Artist renders kept as out-of-distribution test set | {n['ood']} |",
              f"| Real photos kept | {len(kept)} |",
              f"| ... train pool (k photos are sampled from here) | {n['train_pool']} |",
              f"| ... validation | {n['val']} |", f"| ... test | {n['test']} |", "",
              f"Manual review changed {overrides} automatic decisions. Photos from the same photo shoot "
              f"(NASA job number) or near-duplicates (perceptual hash distance <= 10) were kept in one split: "
              f"{len(groups)} groups in total.", ""]
    (config.ROOT / "docs").mkdir(exist_ok=True)
    (config.ROOT / "docs" / "data_curation.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["download", "curate", "mark", "split"])
    p.add_argument("args", nargs="*", help="mark: keep|exclude|ood|clear then row numbers, e.g. keep 3 7 10-14")
    p.add_argument("--since", default=SINCE, help="curate: exclude photos dated before this (YYYY-MM-DD)")
    p.add_argument("--only_marked", action="store_true", help="split: use only photos marked keep/ood")
    a = p.parse_args()
    config.X59_DIR.mkdir(parents=True, exist_ok=True)
    if a.step == "curate":
        curate(since=a.since)
    elif a.step == "mark":
        mark(a.args[0], a.args[1:])
    elif a.step == "split":
        split(only_marked=a.only_marked)
    else:
        download()


if __name__ == "__main__":
    main()

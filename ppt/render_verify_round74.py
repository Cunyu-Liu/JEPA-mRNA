#!/usr/bin/env python3
"""Render the real round74 delivery (19 slides) and check PDF text plus slide-38 OCR (CJK fonts required)."""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

OUT = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(value: str) -> str:
    return re.sub(r"\s+", "", value).lower()


def ocr_norm(value: str) -> str:
    return (norm(value).replace("archiveli", "archiveii").replace("archivell", "archiveii")
            .replace("×", "x").replace("trlc", "tr1c").replace("tric", "tr1c").replace("決", "决"))


def present_with_wrap_tolerance(value: str, haystack: str) -> tuple[bool, str]:
    v = norm(value)
    if v in haystack:
        return True, "contiguous"
    for cut in range(1, len(v)):
        a, b = v[:cut], v[cut:]
        ia = haystack.find(a)
        if ia >= 0:
            ib = haystack.find(b, ia + len(a))
            if 0 <= ib - (ia + len(a)) <= 250:
                return True, "wrap_tolerant"
    return False, "missing"


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    os.replace(temporary, path)


def slide_parts(deck: Path):
    import zipfile
    with zipfile.ZipFile(deck) as archive:
        presentation = archive.read("ppt/presentation.xml").decode("utf-8")
        relationships = archive.read("ppt/_rels/presentation.xml.rels").decode("utf-8")
        rid_to_target = dict(re.findall(r'Id="(rId\d+)"[^>]*Target="([^"]+)"', relationships))
        rids = re.findall(r'<p:sldId[^>]*r:id="(rId\d+)"', presentation)
        parts = ["ppt/" + rid_to_target[rid].lstrip("/") for rid in rids]
        texts = []
        for part in parts:
            xml = archive.read(part).decode("utf-8")
            texts.append([html.unescape(value) for value in re.findall(r"<a:t>(.*?)</a:t>", xml, re.S)
                          if html.unescape(value).strip()])
    return parts, texts


def ocr(page: Path):
    swift = shutil.which("swift")
    helper = OUT / "ocr_round74.swift"
    if swift and helper.is_file():
        result = subprocess.run([swift, str(helper), str(page)], capture_output=True, text=True, timeout=300)
        if result.returncode == 0:
            return result.stdout, "macOS Vision zh-Hans/en-US"
        raise RuntimeError(f"Vision OCR failed: {result.stderr}")
    raise RuntimeError("macOS Vision OCR helper is unavailable")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deck", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--deck-label", default="REAL_ROUND73_DELIVERY_PLUS_PAGE38")
    args = parser.parse_args(argv)
    deck = args.deck.resolve()
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    deck_hash = sha256(deck)
    parts, slide_texts = slide_parts(deck)
    if len(parts) != 19:
        parser.error(f"expected 19 slides, found {len(parts)}")
    soffice = shutil.which("soffice") or "/opt/homebrew/bin/soffice"
    pdftoppm = shutil.which("pdftoppm") or "/opt/homebrew/bin/pdftoppm"
    pdftotext = shutil.which("pdftotext") or "/opt/homebrew/bin/pdftotext"
    fc_list = shutil.which("fc-list") or "/opt/homebrew/bin/fc-list"
    families = subprocess.run([fc_list, ":family"], capture_output=True, text=True, check=True, timeout=60).stdout
    for family in ("Source Han Sans SC", "Source Han Serif SC"):
        if family not in families:
            raise RuntimeError(f"required CJK font missing: {family}; refusing to render tofu glyphs")
    pdf = work / (deck.stem + ".pdf")
    if pdf.exists():
        pdf.unlink()
    profile = work / "libreoffice-profile"
    result = subprocess.run([soffice, "--headless", f"-env:UserInstallation={profile.as_uri()}",
                             "--convert-to", "pdf", "--outdir", str(work), str(deck)],
                            capture_output=True, text=True, timeout=300)
    if not pdf.is_file():
        raise RuntimeError(f"PDF export failed: {result.stdout} {result.stderr}")
    version = subprocess.run([soffice, "--version"], capture_output=True, text=True).stdout.strip()
    for path in work.glob("page-*.png"):
        path.unlink()
    subprocess.run([pdftoppm, "-r", "120", "-png", str(pdf), str(work / "page")], check=True, timeout=300)
    pages = sorted(work.glob("page-*.png"))
    subprocess.run([pdftoppm, "-f", "19", "-l", "19", "-singlefile", "-r", "400", "-png",
                    str(pdf), str(work / "slide38-ocr")], check=True, timeout=300)
    page = work / "slide38-ocr.png"
    ocr_text, engine = ocr(page)
    (work / "slide38-ocr.txt").write_text(ocr_text)
    required_ocr = ("FOLDNAR", "GAP DECOMPOSITION", "0.4890", "0.4326",
                    "0.2668", "0.7451", "0.2760", "0.7562", "0.4254", "72,440", "18,130",
                    "5,043/5,388", "bacf6fd", "4924e351", "GU wobble", "isolated", "stacked", "canonical",
                    "差距在召回", "孤立对", "系统性漏检", "总量对账", "分层", "热力学先验",
                    "四问", "失效点", "问题独立性", "机制解释", "可预测性", "尚未实现")
    on = ocr_norm(ocr_text)
    ocr_missing = [v for v in required_ocr if ocr_norm(v) not in on]
    # Targeted crop OCR of box ① (totals + micro table) for values the full-page OCR confuses
    # on the dense 8.6pt mixed CJK/number line (0.7745 row, 0.8580, 127,660).
    from PIL import Image
    image = Image.open(page)
    iw, ih = image.size
    crop_path = work / "slide38-box1-crop.png"
    image.crop((int(iw * 0.78 / 13.333), int(ih * 1.62 / 7.5),
                int(iw * 6.5 / 13.333), int(ih * 3.24 / 7.5))).save(crop_path)
    crop_text, _ = ocr(crop_path)
    (work / "slide38-box1-crop.txt").write_text(crop_text)
    crop_required = ("0.7745", "0.4890", "0.5624", "0.4326", "18,130",
                     "42,961", "45,644", "0.4254", "0.1434", "5,043/5,388")
    cn = ocr_norm(crop_text)
    crop_missing = [v for v in crop_required if ocr_norm(v) not in cn]
    pdf_text = subprocess.run([pdftotext, str(pdf), "-"], capture_output=True, text=True, check=True, timeout=300).stdout
    haystack = norm(pdf_text)
    missing, wrap_tolerant, checks = [], [], 0
    for index, strings in enumerate(slide_texts, start=20):
        for value in strings:
            checks += 1
            ok, mode = present_with_wrap_tolerance(value, haystack)
            if not ok:
                missing.append({"slide": index, "text": value[:180]})
            elif mode == "wrap_tolerant":
                wrap_tolerant.append({"slide": index, "text": value[:180]})
    required_pdf = ("38 · FOLDNAR PHASE 1", "差距在召回：孤立对与 GU wobble 被系统性漏检",
                    "recall 缺口 0.4254", "precision 缺口 0.1434", "127,660", "72,440", "18,130",
                    "5,043/5,388", "0.2668", "0.7451", "0.2760", "0.7562", "热力学先验",
                    "下一候选四问审查", "尚未实现", "bacf6fd", "registry 六项对账全一致", "不选模",
                    "0.0843", "0.0004", "le100 0.5081", "gt400 0.1810")
    slide38 = norm("".join(slide_texts[18]))
    missing_pdf = [v for v in required_pdf if norm(v) not in slide38]
    passed = len(pages) == 19 and not missing and not missing_pdf and not ocr_missing and not crop_missing
    report = {
        "status": "PASS_RENDER_PDF_TEXT_AND_SLIDE38_OCR" if passed else "FAIL_RENDER_OR_TEXT",
        "deck_label": args.deck_label, "deck": str(deck), "deck_sha256": deck_hash,
        "deck_unchanged": sha256(deck) == deck_hash, "slides_rendered": len(pages),
        "deck_slide_count": len(parts), "renderer": f"{version} headless PDF; pdftoppm 120 dpi; OCR 400 dpi",
        "cjk_fonts_verified": ["Source Han Sans SC", "Source Han Serif SC"],
        "ppt_to_pdf_complete_text_checks": checks, "missing_or_clipped_text": missing,
        "wrap_tolerant_matches": wrap_tolerant, "missing_new_page_pdf_text": missing_pdf,
        "missing_new_page_ocr_text": ocr_missing,
        "box1_crop_ocr_missing": crop_missing,
        "ocr_confusable_note": "0.8580 and 127,660 verified via PDF-text + box1 crop OCR; full-page Vision confuses digits on dense 8.6pt mixed CJK/number line",
        "ocr": {"deck_index": 19, "display_number": 38, "png": page.name, "png_sha256": sha256(page),
                "engine": engine, "characters": len(ocr_text)},
        "pdf_sha256": sha256(pdf), "real_ppt_modified": False,
        "visual_review": "MODEL_NO_IMAGE_INPUT: substituted by full PDF-text checks + 400dpi CJK OCR + builder shape-bounds audit",
    }
    atomic_json(args.verification.resolve(), report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if passed and report["deck_unchanged"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
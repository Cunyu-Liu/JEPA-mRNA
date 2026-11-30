#!/usr/bin/env python3
"""Append slide 38 (official-panel gap decomposition) to a hash-verified round73 18-slide delivery copy."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

OUT = Path(__file__).resolve().parent
SOURCE_DECK = Path("/home/rna_jev_label_protocol_ppt/ppt/RNA-JEV_FoldNar_Phase0验证记录_20261124.round73_delivery.pptx")
SOURCE_VERIFICATION = Path("/home/rna_jev_label_protocol_ppt/ppt/RNA-JEV_FoldNar_Phase0验证记录_20261124.round73_real_build_verification.json")
GAP = Path("/teams/HoulabData_1788502323/liucunyu/foldnar/official_gap_decomposition_v1/gap_decomposition.json")
EXPECTED_SOURCE_SHA = "0db4f6691db6d89b8eccb47ff45c0ae6e0f9500d4b2dd8389b77bcf4787fe8da"

BURGUNDY = RGBColor(122, 32, 44)
DARK_RED = RGBColor(145, 36, 48)
GREEN = RGBColor(36, 105, 78)
INK = RGBColor(30, 25, 28)
MUTED = RGBColor(105, 96, 101)
ROSE = RGBColor(247, 241, 239)
PALE = RGBColor(250, 245, 246)
PASS_PALE = RGBColor(235, 247, 240)
WHITE = RGBColor(255, 255, 255)
SANS = "Source Han Sans SC"
SERIF = "Source Han Serif SC"


class EligibilityError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise EligibilityError(message)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(path: Path) -> dict:
    path = Path(path)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def text(slide, x, y, w, h, value, size, color=INK, bold=False, font="Arial", align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = 0
    frame.margin_top = frame.margin_bottom = 0
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    paragraph = frame.paragraphs[0]
    paragraph.alignment = align
    paragraph.space_before = paragraph.space_after = Pt(0)
    run = paragraph.add_run()
    run.text = str(value)
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return box


def rect(slide, x, y, w, h, fill, line=None):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = line or fill
    return shape


def table(slide, x, y, widths, row_height, headers, rows, left_cols=(0,)):
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(x), Inches(y),
                                   Inches(sum(widths)), Inches(row_height * (len(rows) + 1)))
    tbl = shape.table
    for index, width in enumerate(widths):
        tbl.columns[index].width = Inches(width)
    for row_index in range(len(rows) + 1):
        tbl.rows[row_index].height = Inches(row_height)
        values = headers if row_index == 0 else rows[row_index - 1]
        for column_index, value in enumerate(values):
            cell = tbl.cell(row_index, column_index)
            cell.fill.solid()
            cell.fill.fore_color.rgb = BURGUNDY if row_index == 0 else ROSE if row_index % 2 == 0 else WHITE
            cell.text = str(value)
            cell.margin_left = cell.margin_right = Inches(0.05)
            cell.margin_top = cell.margin_bottom = Inches(0.005)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            for paragraph in cell.text_frame.paragraphs:
                paragraph.alignment = PP_ALIGN.LEFT if column_index in left_cols else PP_ALIGN.CENTER
                paragraph.space_before = paragraph.space_after = Pt(0)
                paragraph.font.name = SANS if column_index in left_cols else "Arial"
                paragraph.font.size = Pt(9.5)
                paragraph.font.bold = row_index == 0
                paragraph.font.color.rgb = WHITE if row_index == 0 else INK
    return tbl


def f4(value: float) -> str:
    return f"{value:.4f}"


def add_gap_slide(prs: Presentation, gap: dict) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = WHITE
    x = gap["recompute"]["xens2"]
    b = gap["recompute"]["bpfold_replay"]
    st = gap["strata"]
    text(slide, 0.78, 0.25, 11.8, 0.28, "38 · FOLDNAR PHASE 1 / OFFICIAL-PANEL GAP DECOMPOSITION", 10.5, BURGUNDY, True)
    text(slide, 0.78, 0.63, 11.9, 0.52, "差距在召回：孤立对与 GU wobble 被系统性漏检", 25, INK, True, SERIF)
    text(slide, 0.78, 1.20, 11.9, 0.30,
         "bpRNA-new official-reference 5388 · xens2 vs BPfold replay · 描述性机制审计 · 不选模 · 纯 CPU", 10.5, MUTED, font=SANS)

    rect(slide, 0.78, 1.62, 5.72, 1.62, PALE, BURGUNDY)
    text(slide, 1.00, 1.72, 5.28, 0.24, "① 总量对账：差距在漏检，不在误报", 12.2, BURGUNDY, True, SANS)
    table(slide, 1.00, 2.06, (1.70, 1.10, 1.10, 1.10), 0.30,
          ("system", "precision", "recall", "micro-F1"),
          [["xens2", f4(x["micro_precision"]), f4(x["micro_recall"]), f4(x["micro_f1"])],
           ["BPfold replay", f4(b["micro_precision"]), f4(b["micro_recall"]), f4(b["micro_f1"])]])
    text(slide, 1.00, 2.78, 5.28, 0.40,
         "真实 pair 127,660 · xens2 fn=72,440 / BPfold fn=18,130 · FP 量相近（42,961 vs 45,644）\nrecall 缺口 0.4254 ≫ precision 缺口 0.1434 · BPfold 在 5,043/5,388 序列 recall 更高",
         8.6, INK, font=SANS)

    rect(slide, 6.72, 1.62, 5.84, 1.62, ROSE, DARK_RED)
    text(slide, 6.94, 1.72, 5.40, 0.24, "② 分层 recall：边缘对缺口最大", 12.2, DARK_RED, True, SANS)
    table(slide, 6.94, 2.06, (2.10, 1.10, 1.10, 1.10), 0.30,
          ("truth 分层", "xens2", "BPfold", "缺口"),
          [["孤立对 isolated", f4(st["stacking"]["isolated"]["xens2_recall"]), f4(st["stacking"]["isolated"]["bpfold_recall"]), f4(st["stacking"]["isolated"]["recall_gap"])],
           ["堆叠 stacked", f4(st["stacking"]["stacked"]["xens2_recall"]), f4(st["stacking"]["stacked"]["bpfold_recall"]), f4(st["stacking"]["stacked"]["recall_gap"])],
           ["GU wobble", f4(st["chemistry"]["wobble"]["xens2_recall"]), f4(st["chemistry"]["wobble"]["bpfold_recall"]), f4(st["chemistry"]["wobble"]["recall_gap"])],
           ["canonical", f4(st["chemistry"]["canonical"]["xens2_recall"]), f4(st["chemistry"]["canonical"]["bpfold_recall"]), f4(st["chemistry"]["canonical"]["recall_gap"])]],
          left_cols=(0,))

    rect(slide, 0.78, 3.42, 5.72, 1.46, PALE, BURGUNDY)
    text(slide, 1.00, 3.52, 5.28, 0.24, "③ 机制：数据驱动分数压低边缘对", 12.2, BURGUNDY, True, SANS)
    text(slide, 1.00, 3.84, 5.28, 0.96,
         "xens2（NLL+MEA 系）对稀有/低稳定的孤立对与 GU wobble 欠拟合；recall 随长度衰减\nle100 0.5081 → 201_400 0.2754 → gt400 0.1810（BPfold 0.8962/0.7193/0.3118）\nBPfold 的热力学先验为边缘对补回概率质量——这正是纯数据驱动所缺的归纳偏置",
         9.0, INK, font=SANS)

    rect(slide, 6.72, 3.42, 5.84, 1.46, ROSE, DARK_RED)
    text(slide, 6.94, 3.52, 5.40, 0.24, "④ margin 印证：锐化最先牺牲边缘对", 12.2, DARK_RED, True, SANS)
    text(slide, 6.94, 3.84, 5.40, 0.96,
         "margin 四臂 FAIL 的模式是 precision 升、recall 崩塌，与本分解一致\nensemble 孤立对 F1：NLL 0.0843 → margin 0.0004 · isolated recall Δ -0.0723\n把分数推向高置信 stacked/canonical 对，方向与补齐边缘对召回恰好相反",
         9.0, INK, font=SANS)

    rect(slide, 0.78, 5.06, 11.78, 1.50, PASS_PALE, GREEN)
    text(slide, 1.00, 5.16, 11.30, 0.26, "下一候选四问审查：热力学先验整合（已过四问，尚未实现，无正结果宣称）", 12.2, GREEN, True, SANS)
    cells = [
        ("① 失效点", "xens2 漏检 73% 孤立对、72% wobble（已量化）"),
        ("② 问题独立性", "学习势能×物理先验是 CONTRAfold/BPfold/EternaFold 共同独立问题"),
        ("③ 机制解释", "物理先验补 loop/stacking 能量与 GU 相容性归纳偏置"),
        ("④ 可预测性", "改善应集中于孤立/wobble/长跨距；去先验差距重现；锐化恶化（已证实）"),
    ]
    cx = 1.00
    for head, body in cells:
        text(slide, cx, 5.50, 2.78, 0.24, head, 10.5, GREEN, True, SANS)
        text(slide, cx, 5.78, 2.78, 0.70, body, 8.6, INK, font=SANS)
        cx += 2.92

    text(slide, 0.78, 6.80, 11.70, 0.18,
         "分解提交 bacf6fd · registry 六项对账全一致 · 官方面板 SHA 4924e351 · xens2 SHA 22287fe8 · 不训练/不推理/不用 GPU/不选模 · 非 clean-OOD/SOTA",
         7.6, MUTED, font=SANS)


def slide_text(slide) -> str:
    values = []
    for shape in slide.shapes:
        if shape.has_text_frame:
            values.append(shape.text_frame.text)
        if shape.has_table:
            values.extend(cell.text for row in shape.table.rows for cell in row.cells)
    return "\n".join(values)


def verify_built_deck(path: Path, prior_deck: Path, gap: dict) -> dict:
    reopened = Presentation(path)
    require(len(Presentation(prior_deck).slides) == 18 and len(reopened.slides) == 19,
            "round74 output must contain exactly 19 slides")
    with zipfile.ZipFile(prior_deck) as before, zipfile.ZipFile(path) as after:
        for index in range(1, 19):
            part = f"ppt/slides/slide{index}.xml"
            require(before.read(part) == after.read(part), f"prior slide part changed: {part}")
    for shape in reopened.slides[18].shapes:
        require(shape.left >= 0 and shape.top >= 0, "negative shape position")
        require(shape.left + shape.width <= reopened.slide_width + 2, "shape exceeds slide width")
        require(shape.top + shape.height <= reopened.slide_height + 2, "shape exceeds slide height")
    content = slide_text(reopened.slides[18])
    required = ("38 · FOLDNAR PHASE 1", "差距在召回", "孤立对与 GU wobble", "0.4890", "0.7745",
                "0.4326", "0.8580", "recall 缺口 0.4254", "0.2668", "0.7451", "0.2760", "0.7562",
                "127,660", "72,440", "18,130", "5,043/5,388", "热力学先验", "四问", "bacf6fd",
                "registry 六项对账全一致", "不选模", "尚未实现", "0.0843", "0.0004")
    for phrase in required:
        require(phrase in content, f"missing gap slide text: {phrase}")
    return {"slide_count": 19, "added_slide_number": 38, "prior_slide_xml_preserved": 18,
            "shape_bounds_checks": len(reopened.slides[18].shapes), "new_slide_text_chars": len(content)}


def atomic_write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def build(deck, source_deck=SOURCE_DECK, source_verification=SOURCE_VERIFICATION,
          expected_source_sha256=EXPECTED_SOURCE_SHA, gap_path=GAP,
          backup=None, verification=None) -> dict:
    deck = Path(deck).resolve()
    source_deck = Path(source_deck).resolve()
    require(sha256(source_deck) == expected_source_sha256, "round73 source delivery SHA mismatch")
    require(len(Presentation(source_deck).slides) == 18, "round74 requires the 18-slide round73 delivery")
    require(deck != source_deck, "refusing to modify the real round73 delivery; use a temporary copy")
    require(sha256(deck) == sha256(source_deck), "temporary deck is not a byte-identical copy")
    gap = json.loads(Path(gap_path).read_text())
    require(all(gap["registry_reconcile"].values()), "gap decomposition does not reconcile with registry")
    backup = Path(backup).resolve() if backup else deck.with_name(deck.stem + ".pre_round74.pptx")
    verification = (Path(verification).resolve() if verification else
                    deck.with_name(deck.stem + ".round74_build_verification.json"))
    require(not backup.exists(), f"refusing to overwrite existing backup: {backup}")
    require(not verification.exists(), f"refusing to overwrite existing verification: {verification}")
    prs = Presentation(deck)
    prior_sha = sha256(deck)
    add_gap_slide(prs, gap)
    descriptor, temporary = tempfile.mkstemp(prefix=deck.stem + ".round74.", suffix=".pptx", dir=deck.parent)
    os.close(descriptor)
    temporary_path = Path(temporary)
    try:
        prs.save(temporary_path)
        layout = verify_built_deck(temporary_path, deck, gap)
        require(sha256(deck) == prior_sha, "temporary input changed before atomic replacement")
        require(sha256(source_deck) == expected_source_sha256, "real round73 delivery changed")
        shutil.copy2(deck, backup)
        os.replace(temporary_path, deck)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    report = {
        "status": "PASS_BUILD_REOPEN_18_PRIOR_XML_ATOMIC_REPLACE_HASH_GATE",
        "deck": str(deck), "deck_sha256": sha256(deck), "deck_bytes": deck.stat().st_size,
        "prior_deck_sha256": prior_sha, "backup": str(backup), "backup_sha256": sha256(backup),
        "source_delivery": identity(source_deck), "source_verification": identity(Path(source_verification)),
        "gap_decomposition": identity(Path(gap_path)),
        "builder": str(Path(__file__).resolve()), "builder_sha256": sha256(Path(__file__).resolve()),
        "scope": {"model_selection": False, "gpu_used": False, "training": False,
                  "positive_result_claim": False, "descriptive_mechanism_audit": True},
        "atomic_replace": True, "temporary_copy_only": True, "real_ppt_modified": False,
        **layout, "render_visual_check": "PENDING_SEPARATE_RENDER_AND_OCR",
    }
    atomic_write_json(verification, report)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deck", type=Path, required=True)
    parser.add_argument("--source-deck", type=Path, default=SOURCE_DECK)
    parser.add_argument("--source-verification", type=Path, default=SOURCE_VERIFICATION)
    parser.add_argument("--expected-source-sha256", default=EXPECTED_SOURCE_SHA)
    parser.add_argument("--gap-path", type=Path, default=GAP)
    parser.add_argument("--backup", type=Path)
    parser.add_argument("--verification", type=Path)
    args = parser.parse_args(argv)
    report = build(args.deck, args.source_deck, args.source_verification,
                   args.expected_source_sha256, args.gap_path, args.backup, args.verification)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
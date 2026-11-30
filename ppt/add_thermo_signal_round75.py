#!/usr/bin/env python3
"""Append slide 39 (thermodynamic-prior signal & hybrid synergy) to a hash-verified round74 19-slide copy."""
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

SOURCE_DECK = Path("/home/rna_jev_gap_result_ppt/ppt/RNA-JEV_FoldNar_Phase0验证记录_20261124.round74_delivery.pptx")
SOURCE_VERIFICATION = Path("/home/rna_jev_gap_result_ppt/ppt/round74_real_build_verification.json")
SIGNAL = Path("/teams/HoulabData_1788502323/liucunyu/foldnar/official_gap_decomposition_v1/thermo_prior_signal.json")
EXPECTED_SOURCE_SHA = "3c322d31200db13b066bd2bf39df5a1eb111dac3f2495ccfaec3c526e8237e79"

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


def table(slide, x, y, widths, row_height, headers, rows, left_cols=(0,), highlight_rows=()):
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
            if row_index == 0:
                cell.fill.fore_color.rgb = BURGUNDY
            elif row_index in highlight_rows:
                cell.fill.fore_color.rgb = PASS_PALE
            else:
                cell.fill.fore_color.rgb = ROSE if row_index % 2 == 0 else WHITE
            cell.text = str(value)
            cell.margin_left = cell.margin_right = Inches(0.05)
            cell.margin_top = cell.margin_bottom = Inches(0.005)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            for paragraph in cell.text_frame.paragraphs:
                paragraph.alignment = PP_ALIGN.LEFT if column_index in left_cols else PP_ALIGN.CENTER
                paragraph.space_before = paragraph.space_after = Pt(0)
                paragraph.font.name = SANS if column_index in left_cols else "Arial"
                paragraph.font.size = Pt(10)
                paragraph.font.bold = row_index == 0 or row_index in highlight_rows
                paragraph.font.color.rgb = WHITE if row_index == 0 else INK
    return tbl


def f4(value: float) -> str:
    return f"{value:.4f}"


def add_signal_slide(prs: Presentation, signal: dict) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = WHITE
    sys = signal["systems"]
    order = ["xens2", "vienna_mfe", "vienna_mea", "contrafold", "bpfold_official_release", "bpfold_replay"]
    labels = {"xens2": "xens2 · 纯神经", "vienna_mfe": "Vienna MFE · 纯热力学",
              "vienna_mea": "Vienna MEA · 纯热力学", "contrafold": "CONTRAfold · 学习热力学",
              "bpfold_official_release": "BPfold official release", "bpfold_replay": "BPfold replay · 神经+先验"}
    text(slide, 0.78, 0.25, 11.8, 0.28, "39 · FOLDNAR PHASE 1 / THERMODYNAMIC PRIOR SIGNAL", 10.5, BURGUNDY, True)
    text(slide, 0.78, 0.63, 11.9, 0.52, "先验携带边缘对信号，神经+先验混合逐层最优", 25, INK, True, SERIF)
    text(slide, 0.78, 1.20, 11.9, 0.30,
         "bpRNA-new official-reference 5388 · 六冻结系统统一分层 recall · 描述性机制审计 · 不选模 · 纯 CPU", 10.5, MUTED, font=SANS)
    rows = []
    for name in order:
        s = sys[name]["strata"]
        rows.append([labels[name], f4(sys[name]["micro"]["micro_f1"]),
                     f4(s["stacking"]["isolated"]["recall"]), f4(s["chemistry"]["wobble"]["recall"]),
                     f4(s["chemistry"]["canonical"]["recall"]), f4(s["span"]["ge128"]["recall"])])
    table(slide, 0.78, 1.70, (3.70, 1.55, 1.55, 1.55, 1.55, 1.55), 0.40,
          ("system", "micro-F1", "孤立对 recall", "wobble recall", "canonical recall", "ge128 recall"),
          rows, left_cols=(0,), highlight_rows=(6,))
    rect(slide, 0.78, 4.62, 5.72, 1.70, PASS_PALE, GREEN)
    text(slide, 1.00, 4.72, 5.28, 0.24, "① 先验携带边缘对信号 · ② 混合协同", 12.2, GREEN, True, SANS)
    text(slide, 1.00, 5.04, 5.28, 1.20,
         "纯热力学（Vienna/CONTRAfold）孤立对 recall≈0.60、wobble≈0.60，是 xens2（0.267/0.276）的两倍以上\nBPfold replay（神经+先验）在每一分层都严格优于纯神经与纯热力学：孤立 0.745、wobble 0.756、canonical 0.870\n机制与上限同时确立：先验补边缘对，神经+先验存在协同",
         9.2, INK, font=SANS)
    rect(slide, 6.72, 4.62, 5.84, 1.70, ROSE, DARK_RED)
    text(slide, 6.94, 4.72, 5.40, 0.24, "关键含义与下一候选", 12.2, DARK_RED, True, SANS)
    text(slide, 6.94, 5.04, 5.40, 1.20,
         "xens2 在所有分层均低于纯 Vienna MEA——当前神经集成在该官方分布上甚至不及简单热力学基线\n提示神经评分本身欠校准/欠拟合；先验整合需同时补边缘对召回与神经评分质量\n下一候选：神经+热力学先验 score-level 混合（已过四问，尚未实现，无正结果宣称）",
         9.2, INK, font=SANS)
    text(slide, 0.78, 6.80, 11.70, 0.18,
         "分解提交 60e59a8 · micro-F1 与 system_metrics 十字节对账（vienna_mea 0.6156863010 / contrafold 0.6296755882）· 不训练/不推理/不用 GPU/不选模 · 非 clean-OOD/SOTA",
         7.6, MUTED, font=SANS)


def slide_text(slide) -> str:
    values = []
    for shape in slide.shapes:
        if shape.has_text_frame:
            values.append(shape.text_frame.text)
        if shape.has_table:
            values.extend(cell.text for row in shape.table.rows for cell in row.cells)
    return "\n".join(values)


def verify_built_deck(path: Path, prior_deck: Path, signal: dict) -> dict:
    reopened = Presentation(path)
    require(len(Presentation(prior_deck).slides) == 19 and len(reopened.slides) == 20,
            "round75 output must contain exactly 20 slides")
    with zipfile.ZipFile(prior_deck) as before, zipfile.ZipFile(path) as after:
        for index in range(1, 20):
            part = f"ppt/slides/slide{index}.xml"
            require(before.read(part) == after.read(part), f"prior slide part changed: {part}")
    for shape in reopened.slides[19].shapes:
        require(shape.left >= 0 and shape.top >= 0, "negative shape position")
        require(shape.left + shape.width <= reopened.slide_width + 2, "shape exceeds slide width")
        require(shape.top + shape.height <= reopened.slide_height + 2, "shape exceeds slide height")
    content = slide_text(reopened.slides[19])
    required = ("39 · FOLDNAR PHASE 1", "先验携带边缘对信号", "神经+先验混合逐层最优",
                "0.4890", "0.6157", "0.6297", "0.7745", "0.2668", "0.6020", "0.7451",
                "0.2760", "0.7562", "两倍以上", "严格优于", "xens2 在所有分层均低于纯 Vienna MEA",
                "60e59a8", "0.6156863010", "0.6296755882", "尚未实现", "不选模")
    for phrase in required:
        require(phrase in content, f"missing signal slide text: {phrase}")
    return {"slide_count": 20, "added_slide_number": 39, "prior_slide_xml_preserved": 19,
            "shape_bounds_checks": len(reopened.slides[19].shapes), "new_slide_text_chars": len(content)}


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
          expected_source_sha256=EXPECTED_SOURCE_SHA, signal_path=SIGNAL,
          backup=None, verification=None) -> dict:
    deck = Path(deck).resolve()
    source_deck = Path(source_deck).resolve()
    require(sha256(source_deck) == expected_source_sha256, "round74 source delivery SHA mismatch")
    require(len(Presentation(source_deck).slides) == 19, "round75 requires the 19-slide round74 delivery")
    require(deck != source_deck, "refusing to modify the real round74 delivery; use a temporary copy")
    require(sha256(deck) == sha256(source_deck), "temporary deck is not a byte-identical copy")
    signal = json.loads(Path(signal_path).read_text())
    backup = Path(backup).resolve() if backup else deck.with_name(deck.stem + ".pre_round75.pptx")
    verification = (Path(verification).resolve() if verification else
                    deck.with_name(deck.stem + ".round75_build_verification.json"))
    require(not backup.exists(), f"refusing to overwrite existing backup: {backup}")
    require(not verification.exists(), f"refusing to overwrite existing verification: {verification}")
    prs = Presentation(deck)
    prior_sha = sha256(deck)
    add_signal_slide(prs, signal)
    descriptor, temporary = tempfile.mkstemp(prefix=deck.stem + ".round75.", suffix=".pptx", dir=deck.parent)
    os.close(descriptor)
    temporary_path = Path(temporary)
    try:
        prs.save(temporary_path)
        layout = verify_built_deck(temporary_path, deck, signal)
        require(sha256(deck) == prior_sha, "temporary input changed before atomic replacement")
        require(sha256(source_deck) == expected_source_sha256, "real round74 delivery changed")
        shutil.copy2(deck, backup)
        os.replace(temporary_path, deck)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    report = {
        "status": "PASS_BUILD_REOPEN_19_PRIOR_XML_ATOMIC_REPLACE_HASH_GATE",
        "deck": str(deck), "deck_sha256": sha256(deck), "deck_bytes": deck.stat().st_size,
        "prior_deck_sha256": prior_sha, "backup": str(backup), "backup_sha256": sha256(backup),
        "source_delivery": identity(source_deck), "source_verification": identity(Path(source_verification)),
        "thermo_prior_signal": identity(Path(signal_path)),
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
    parser.add_argument("--signal-path", type=Path, default=SIGNAL)
    parser.add_argument("--backup", type=Path)
    parser.add_argument("--verification", type=Path)
    args = parser.parse_args(argv)
    report = build(args.deck, args.source_deck, args.source_verification,
                   args.expected_source_sha256, args.signal_path, args.backup, args.verification)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
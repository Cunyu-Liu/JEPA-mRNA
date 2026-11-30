#!/usr/bin/env python3
"""Append slide 40 (prior-weight sweep refutation + label shift + pivot) to a verified round75 20-slide copy."""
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

SOURCE_DECK = Path("/home/rna_jev_gap_result_ppt/ppt/RNA-JEV_FoldNar_Phase0验证记录_20261124.round75_delivery.pptx")
SOURCE_VERIFICATION = Path("/home/rna_jev_gap_result_ppt/ppt/round75_real_build_verification.json")
SWEEP = Path("/teams/HoulabData_1788502323/liucunyu/foldnar/prior_weight_sweep_v1/sweep.json")
SHIFT = Path("/teams/HoulabData_1788502323/liucunyu/foldnar/official_gap_decomposition_v1/label_provenance_shift.json")
DISJ = Path("/teams/HoulabData_1788502323/liucunyu/foldnar/prior_weight_sweep_v1/tr0_test_disjointness.json")
EXPECTED_SOURCE_SHA = "ecc2d42f30df7ff2602affa30c364e64fcb4961f71d1c608f2919685c59f43fc"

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


def require(c, m):
    if not c:
        raise EligibilityError(m)


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def identity(p):
    p = Path(p)
    return {"path": str(p), "bytes": p.stat().st_size, "sha256": sha256(p)}


def text(slide, x, y, w, h, value, size, color=INK, bold=False, font="Arial", align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    f = box.text_frame
    f.clear(); f.word_wrap = True
    f.margin_left = f.margin_right = f.margin_top = f.margin_bottom = 0
    f.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = f.paragraphs[0]; p.alignment = align; p.space_before = p.space_after = Pt(0)
    r = p.add_run(); r.text = str(value)
    r.font.name = font; r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color
    return box


def rect(slide, x, y, w, h, fill, line=None):
    s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid(); s.fill.fore_color.rgb = fill; s.line.color.rgb = line or fill
    return s


def table(slide, x, y, widths, rh, headers, rows, left_cols=(0,)):
    sh = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(x), Inches(y),
                                Inches(sum(widths)), Inches(rh * (len(rows) + 1)))
    t = sh.table
    for i, w in enumerate(widths):
        t.columns[i].width = Inches(w)
    for ri in range(len(rows) + 1):
        t.rows[ri].height = Inches(rh)
        vals = headers if ri == 0 else rows[ri - 1]
        for ci, v in enumerate(vals):
            c = t.cell(ri, ci); c.fill.solid()
            c.fill.fore_color.rgb = BURGUNDY if ri == 0 else ROSE if ri % 2 == 0 else WHITE
            c.text = str(v)
            c.margin_left = c.margin_right = Inches(0.05); c.margin_top = c.margin_bottom = Inches(0.005)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            for p in c.text_frame.paragraphs:
                p.alignment = PP_ALIGN.LEFT if ci in left_cols else PP_ALIGN.CENTER
                p.space_before = p.space_after = Pt(0)
                p.font.name = SANS if ci in left_cols else "Arial"
                p.font.size = Pt(9.5); p.font.bold = ri == 0
                p.font.color.rgb = WHITE if ri == 0 else INK
    return t


def f4(v):
    return f"{v:.4f}"


def add_slide(prs, sweep, shift, disj):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid(); slide.background.fill.fore_color.rgb = WHITE
    h = sweep["official_panel_heldout"]
    v = sweep["vl0_selection"]
    text(slide, 0.78, 0.25, 11.8, 0.28, "40 · FOLDNAR PHASE 1 / PRIOR-WEIGHT SWEEP & LABEL SHIFT", 10.5, BURGUNDY, True)
    text(slide, 0.78, 0.63, 11.9, 0.52, "先验强度非瓶颈：标签口径错配才是主因", 25, INK, True, SERIF)
    text(slide, 0.78, 1.20, 11.9, 0.30,
         "VL0 选权重 · 官方 5388 held-out 配对 CI · 零训练仿射扫描 · 内部负结果如实记录 · 不选模", 10.5, MUTED, font=SANS)

    rect(slide, 0.78, 1.62, 5.72, 1.70, PALE, BURGUNDY)
    text(slide, 1.00, 1.72, 5.28, 0.24, "① VL0 选择：训练权重近最优", 12.2, BURGUNDY, True, SANS)
    curve = v["curve"]
    rows = []
    for w in ("0.35", "0.7017", "4.0"):
        c = curve[w]
        rows.append([w, f4(c["micro_f1"]), f4(c["strata"]["stacking"]["isolated"]["recall"])])
    table(slide, 1.00, 2.06, (1.80, 1.70, 1.70), 0.26,
          ("先验权重", "VL0 micro-F1", "孤立对 recall"), rows)
    text(slide, 1.00, 3.12, 5.28, 0.20,
         "选中 0.35 仅比训练值 0.7017 高 0.0005；增大权重损害边缘对",
         8.6, INK, font=SANS)

    rect(slide, 6.72, 1.62, 5.84, 1.70, ROSE, DARK_RED)
    text(slide, 6.94, 1.72, 5.40, 0.24, "② 官方 held-out：降权重显著有害", 12.2, DARK_RED, True, SANS)
    text(slide, 6.94, 2.06, 5.40, 1.18,
         "选中 w=0.35：F1 0.4060（P 0.5635 / R 0.3174）\n基线 w=0.7017：F1 0.4919（P 0.5617 / R 0.4375）\nΔ = -0.0859 · 配对 macro 95% CI [-0.1006, -0.0929] 显著为负\n降权重 → recall 崩塌（0.4375→0.3174），precision 不变 → 先验强度杠杆被否定",
         9.2, INK, font=SANS)

    rect(slide, 0.78, 3.50, 5.72, 1.62, PALE, BURGUNDY)
    text(slide, 1.00, 3.60, 5.28, 0.24, "③ 标签口径错配是主因", 12.2, BURGUNDY, True, SANS)
    text(slide, 1.00, 3.92, 5.28, 1.12,
         "项目（BPfold 派生）vs 官方真值标签仅 106/5388（2%）一致\nxens2：项目 0.5531 → 官方 0.4890（-0.0641，过拟合派生口径）\nBPfold replay：项目 0.7370 → 官方 0.7745（+0.0375，物理先验泛化到真值）\nannotation-style 错配，而非单纯模型能力不足",
         9.0, INK, font=SANS)

    rect(slide, 6.72, 3.50, 5.84, 1.62, PASS_PALE, GREEN)
    text(slide, 6.94, 3.60, 5.40, 0.24, "④ 正结果转向：官方标签训练", 12.2, GREEN, True, SANS)
    text(slide, 6.94, 3.92, 5.40, 1.12,
         "TR0 官方训练 10,814 与 bpRNAnew 测试 5,388 精确不相交（0 名称 / 0 序列重叠）\nTR0 训练 jsonl 已就绪（结构一致性 0 错误）\n候选：官方真值标签 + 物理先验训练，GPU 训练到收敛\n需补同源性检查；与失败 margin / 先验强度均不同机制",
         9.0, INK, font=SANS)

    rect(slide, 0.78, 5.30, 11.78, 1.18, ROSE, DARK_RED)
    text(slide, 1.00, 5.40, 11.30, 0.26, "科学裁决：先验强度候选否定（内部负结果），主线转向官方标签训练", 12.2, DARK_RED, True, SANS)
    text(slide, 1.00, 5.72, 11.30, 0.70,
         "证据链：边缘对召回缺口（p38）→ 先验携带信号+混合协同（p39）→ 先验强度非瓶颈+标签口径错配（本页）→ 官方标签训练候选\n训练先验权重 0.7017 近最优；降低或增大都不能改善官方面板。正结果须来自官方真值标签训练，而非先验强度或 margin 调门。",
         9.2, INK, font=SANS)
    text(slide, 0.78, 6.80, 11.70, 0.18,
         "扫描 c4b14b0 · 标签口径 755e06c · 不相交 00404a2 · TR0 jsonl 192f818 · CUDA 强制（5090 sm_120）· 不训练/不选模 · 非 clean-OOD/SOTA",
         7.6, MUTED, font=SANS)


def slide_text(slide):
    vals = []
    for sh in slide.shapes:
        if sh.has_text_frame:
            vals.append(sh.text_frame.text)
        if sh.has_table:
            vals.extend(c.text for r in sh.table.rows for c in r.cells)
    return "\n".join(vals)


def verify_built(path, prior, sweep, shift, disj):
    re = Presentation(path)
    require(len(Presentation(prior).slides) == 20 and len(re.slides) == 21, "round76 must have 21 slides")
    with zipfile.ZipFile(prior) as b, zipfile.ZipFile(path) as a:
        for i in range(1, 21):
            part = f"ppt/slides/slide{i}.xml"
            require(b.read(part) == a.read(part), f"prior slide changed: {part}")
    for sh in re.slides[20].shapes:
        require(sh.left >= 0 and sh.top >= 0, "negative position")
        require(sh.left + sh.width <= re.slide_width + 2, "exceeds width")
        require(sh.top + sh.height <= re.slide_height + 2, "exceeds height")
    content = slide_text(re.slides[20])
    required = ("40 · FOLDNAR PHASE 1", "先验强度非瓶颈", "标签口径错配才是主因", "0.8788", "0.8783",
                "0.4060", "0.4919", "-0.0859", "[-0.1006, -0.0929]", "106/5388", "0.5531", "0.4890",
                "0.7370", "0.7745", "10,814", "5,388", "精确不相交", "官方标签训练", "c4b14b0",
                "内部负结果", "0.7017")
    for ph in required:
        require(ph in content, f"missing slide text: {ph}")
    return {"slide_count": 21, "added_slide_number": 40, "prior_slide_xml_preserved": 20,
            "shape_bounds_checks": len(re.slides[20].shapes), "new_slide_text_chars": len(content)}


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(value, fh, ensure_ascii=False, indent=2, allow_nan=False); fh.write("\n"); fh.flush(); os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def build(deck, source_deck=SOURCE_DECK, source_verification=SOURCE_VERIFICATION,
          expected_source_sha256=EXPECTED_SOURCE_SHA, sweep_path=SWEEP, shift_path=SHIFT, disj_path=DISJ,
          backup=None, verification=None):
    deck = Path(deck).resolve(); source_deck = Path(source_deck).resolve()
    require(sha256(source_deck) == expected_source_sha256, "round75 source SHA mismatch")
    require(len(Presentation(source_deck).slides) == 20, "round76 requires 20-slide round75 delivery")
    require(deck != source_deck, "refusing to modify real round75 delivery")
    require(sha256(deck) == sha256(source_deck), "temp deck not byte-identical")
    sweep = json.loads(Path(sweep_path).read_text())
    shift = json.loads(Path(shift_path).read_text())
    disj = json.loads(Path(disj_path).read_text())
    require(disj["exact_disjoint"] is True, "TR0/test not disjoint")
    backup = Path(backup).resolve() if backup else deck.with_name(deck.stem + ".pre_round76.pptx")
    verification = Path(verification).resolve() if verification else deck.with_name(deck.stem + ".round76_build_verification.json")
    require(not backup.exists(), f"backup exists: {backup}")
    require(not verification.exists(), f"verification exists: {verification}")
    prs = Presentation(deck); prior_sha = sha256(deck)
    add_slide(prs, sweep, shift, disj)
    fd, tmp = tempfile.mkstemp(prefix=deck.stem + ".round76.", suffix=".pptx", dir=deck.parent)
    os.close(fd); tmp_path = Path(tmp)
    try:
        prs.save(tmp_path)
        layout = verify_built(tmp_path, deck, sweep, shift, disj)
        require(sha256(deck) == prior_sha, "temp input changed")
        require(sha256(source_deck) == expected_source_sha256, "real round75 changed")
        shutil.copy2(deck, backup); os.replace(tmp_path, deck)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    report = {"status": "PASS_BUILD_REOPEN_20_PRIOR_XML_ATOMIC_REPLACE_HASH_GATE",
              "deck": str(deck), "deck_sha256": sha256(deck), "deck_bytes": deck.stat().st_size,
              "prior_deck_sha256": prior_sha, "backup": str(backup), "backup_sha256": sha256(backup),
              "source_delivery": identity(source_deck), "source_verification": identity(Path(source_verification)),
              "sweep": identity(Path(sweep_path)), "label_shift": identity(Path(shift_path)), "disjointness": identity(Path(disj_path)),
              "builder": str(Path(__file__).resolve()), "builder_sha256": sha256(Path(__file__).resolve()),
              "scope": {"model_selection": False, "gpu_used": False, "training": False,
                        "positive_result_claim": False, "internal_negative_result_recorded": True},
              "atomic_replace": True, "temporary_copy_only": True, "real_ppt_modified": False,
              **layout, "render_visual_check": "PENDING_SEPARATE_RENDER_AND_OCR"}
    atomic_json(verification, report)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--deck", type=Path, required=True)
    ap.add_argument("--source-deck", type=Path, default=SOURCE_DECK)
    ap.add_argument("--source-verification", type=Path, default=SOURCE_VERIFICATION)
    ap.add_argument("--expected-source-sha256", default=EXPECTED_SOURCE_SHA)
    ap.add_argument("--backup", type=Path)
    ap.add_argument("--verification", type=Path)
    args = ap.parse_args(argv)
    print(json.dumps(build(args.deck, args.source_deck, args.source_verification,
                           args.expected_source_sha256, backup=args.backup, verification=args.verification),
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
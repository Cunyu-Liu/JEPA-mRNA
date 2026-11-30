from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import zipfile

import pytest
from pptx import Presentation
from pptx.util import Inches

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "ppt/add_prior_sweep_round76.py"
SPEC = importlib.util.spec_from_file_location("prior_sweep_round76", MODULE_PATH)
M = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(M)
HAVE = M.SWEEP.is_file() and M.SHIFT.is_file() and M.DISJ.is_file()


def synthetic_source(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    source = root / "synthetic_round75_delivery.pptx"
    prs = Presentation()
    prs.slide_width = Inches(13.333333)
    prs.slide_height = Inches(7.5)
    for index in range(20):
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        slide.shapes.add_textbox(Inches(1), Inches(1), Inches(5), Inches(0.5)).text_frame.text = (
            f"SYNTHETIC PRIOR SLIDE {index + 1}")
    prs.save(source)
    return source


@pytest.mark.skipif(not HAVE, reason="prior sweep artifacts unavailable")
def test_synthetic20_to_page40_preserves_prior_xml(tmp_path):
    source = synthetic_source(tmp_path / "src")
    deck = tmp_path / "copy.pptx"
    deck.write_bytes(source.read_bytes())
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    report = M.build(deck, source_deck=source, source_verification=source,
                     expected_source_sha256=source_hash,
                     backup=tmp_path / "backup.pptx", verification=tmp_path / "verify.json")
    assert len(Presentation(source).slides) == 20
    assert len(Presentation(deck).slides) == 21
    assert report["prior_slide_xml_preserved"] == 20
    assert report["added_slide_number"] == 40
    assert report["real_ppt_modified"] is False
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash
    with zipfile.ZipFile(source) as before, zipfile.ZipFile(deck) as after:
        for index in range(1, 21):
            part = f"ppt/slides/slide{index}.xml"
            assert before.read(part) == after.read(part)
    content = M.slide_text(Presentation(deck).slides[20])
    for phrase in ("先验强度非瓶颈", "标签口径错配才是主因", "0.8788", "0.4060", "0.4919",
                   "-0.0859", "[-0.1006, -0.0929]", "106/5388", "0.5531", "0.7745",
                   "精确不相交", "官方标签训练", "c4b14b0", "内部负结果"):
        assert phrase in content


@pytest.mark.skipif(not HAVE, reason="prior sweep artifacts unavailable")
def test_source_hash_gate_and_duplicate_refusal(tmp_path):
    source = synthetic_source(tmp_path / "src")
    deck = tmp_path / "copy.pptx"
    deck.write_bytes(source.read_bytes())
    with pytest.raises(M.EligibilityError):
        M.build(deck, source_deck=source, source_verification=source,
                expected_source_sha256="0" * 64,
                backup=tmp_path / "b.pptx", verification=tmp_path / "v.json")
    assert len(Presentation(deck).slides) == 20
    good_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    M.build(deck, source_deck=source, source_verification=source,
            expected_source_sha256=good_hash,
            backup=tmp_path / "b1.pptx", verification=tmp_path / "v1.json")
    with pytest.raises(M.EligibilityError):
        M.build(deck, source_deck=source, source_verification=source,
                expected_source_sha256=good_hash,
                backup=tmp_path / "b2.pptx", verification=tmp_path / "v2.json")
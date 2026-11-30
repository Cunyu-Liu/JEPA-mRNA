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
MODULE_PATH = ROOT / "ppt/add_thermo_signal_round75.py"
SPEC = importlib.util.spec_from_file_location("signal_round75", MODULE_PATH)
M = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(M)
SIGNAL = json.loads(M.SIGNAL.read_text()) if M.SIGNAL.is_file() else None


def synthetic_source(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    source = root / "synthetic_round74_delivery.pptx"
    prs = Presentation()
    prs.slide_width = Inches(13.333333)
    prs.slide_height = Inches(7.5)
    for index in range(19):
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        slide.shapes.add_textbox(Inches(1), Inches(1), Inches(5), Inches(0.5)).text_frame.text = (
            f"SYNTHETIC PRIOR SLIDE {index + 1}")
    prs.save(source)
    return source


@pytest.mark.skipif(SIGNAL is None, reason="thermo prior signal artifact unavailable")
def test_synthetic19_to_page39_preserves_prior_xml(tmp_path):
    source = synthetic_source(tmp_path / "src")
    deck = tmp_path / "copy.pptx"
    deck.write_bytes(source.read_bytes())
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    report = M.build(deck, source_deck=source, source_verification=source,
                     expected_source_sha256=source_hash, signal_path=M.SIGNAL,
                     backup=tmp_path / "backup.pptx", verification=tmp_path / "verify.json")
    assert len(Presentation(source).slides) == 19
    assert len(Presentation(deck).slides) == 20
    assert report["prior_slide_xml_preserved"] == 19
    assert report["added_slide_number"] == 39
    assert report["real_ppt_modified"] is False
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash
    with zipfile.ZipFile(source) as before, zipfile.ZipFile(deck) as after:
        for index in range(1, 20):
            part = f"ppt/slides/slide{index}.xml"
            assert before.read(part) == after.read(part)
    content = M.slide_text(Presentation(deck).slides[19])
    for phrase in ("先验携带边缘对信号", "神经+先验混合逐层最优", "0.4890", "0.6157", "0.6297",
                   "0.7745", "0.2668", "0.6020", "0.7451", "两倍以上", "严格优于",
                   "60e59a8", "尚未实现", "不选模"):
        assert phrase in content


@pytest.mark.skipif(SIGNAL is None, reason="thermo prior signal artifact unavailable")
def test_source_hash_gate_and_duplicate_refusal(tmp_path):
    source = synthetic_source(tmp_path / "src")
    deck = tmp_path / "copy.pptx"
    deck.write_bytes(source.read_bytes())
    with pytest.raises(M.EligibilityError):
        M.build(deck, source_deck=source, source_verification=source,
                expected_source_sha256="0" * 64, signal_path=M.SIGNAL,
                backup=tmp_path / "b.pptx", verification=tmp_path / "v.json")
    assert len(Presentation(deck).slides) == 19
    good_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    M.build(deck, source_deck=source, source_verification=source,
            expected_source_sha256=good_hash, signal_path=M.SIGNAL,
            backup=tmp_path / "b1.pptx", verification=tmp_path / "v1.json")
    with pytest.raises(M.EligibilityError):
        M.build(deck, source_deck=source, source_verification=source,
                expected_source_sha256=good_hash, signal_path=M.SIGNAL,
                backup=tmp_path / "b2.pptx", verification=tmp_path / "v2.json")
import os

import cv2

import main as cli


def test_cli_folder_and_report(tmp_path, sample):
    photo, _, _ = sample
    src = tmp_path / "in"
    src.mkdir()
    cv2.imwrite(str(src / "a.jpg"), photo)
    cv2.imwrite(str(src / "b.png"), photo)
    out = tmp_path / "out"
    cli.main([str(src), "--out", str(out), "--manual", "never",
              "--clahe-clip", "2.0", "--clahe-tiles", "4", "--wb", "white_patch", "--sharpen"])
    assert (out / "report.html").exists()
    for n in ("a", "b"):
        for f in ("enhanced.jpg", "rectified.jpg", "comparison.jpg", "white_balance_compare.jpg"):
            assert (out / n / f).exists()
    html = (out / "report.html").read_text()
    assert "white_patch" in html and "2.0" in html

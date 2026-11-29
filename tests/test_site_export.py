import json
from pathlib import Path
import re

import pytest

from kilokb.site_export import ROOT, REPORT_FILES, build_site


def test_build_keeps_public_reports_and_offline_assets(tmp_path: Path):
    output = tmp_path / "KiloKB"
    build_site(ROOT / "reports", output, "/KiloKB/")
    html = (output / "index.html").read_text(encoding="utf-8")
    assert 'content="/KiloKB/"' in html
    for target in re.findall(r'(?:src|href)="\./([^"]+)"', html):
        assert (output / target).is_file()
    for relative in REPORT_FILES.values():
        assert (output / "reports" / relative).read_bytes() == (ROOT / "reports" / relative).read_bytes()
    data = json.loads((output / "data.js").read_text().removeprefix("window.KILOKB_DATA = ").rstrip(";\n"))
    assert len(data["presets"]) == 3
    assert data["pr"]["summary"]["changed_queries"] == 0
    pure_chinese = next(row for row in data["presets"] if row["id"] == "orm-compare")
    v2 = next(row for row in pure_chinese["versions"] if row["release"] == "v2.7.4")
    example = next(row for row in v2["anchors"] if row["api"] == "model_validate")
    assert example["ranks"]["hybrid"] is None and example["ranks"]["maxsim"] == 2
    assert example["url"].endswith("/docs/concepts/models.md#L285")
    assert data["regression"]["example"]["lost_complete_sides"] == ["v2.7.4"]
    assert data["confidence"]["holdout_conflicts"] == 3


def test_rejects_base_path_that_can_change_markup(tmp_path: Path):
    with pytest.raises(ValueError, match="Base path"):
        build_site(ROOT / "reports", tmp_path, '/"onload=/')

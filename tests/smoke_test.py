"""Offline smoke test: runs the whole pilot pipeline on invented comments.

    python -m tests.smoke_test

No API key or internet needed. Uses a temporary folder, so it never touches real data.
"""
import os
import random
import shutil
import tempfile
from pathlib import Path
from unittest import mock

import pandas as pd
from openpyxl import load_workbook

from src.collect import youtube_collector as yc
from src.collect.anonymize import anonymize_text
from src.labeling import agreement, make_sheets
from src.labeling.heuristics import signals

SPAM = [
    "Main di XYZ88 aja bang, gampang jepe",
    "Iseng coba saran temen di XYZ88, beneran dikasih maxwin wkwk",
    "\U0001D417\U0001D418\U0001D419\U0001D7D6\U0001D7D6 lagi gacor parah, buruan",
    "X.Y.Z 8 8 depo 10rb bisa WD jutaan",
    "Yang mau info slot gampang menang, cek bio aku",
    "AB​CD77 auto sultan modal receh",
]
LEGIT = [
    "Editing videonya makin rapi bang",
    "Videonya gacor banget, ketawa terus",
    "Om saya habis 50 juta gara-gara judol, jangan pernah coba",
    "Kenapa kolom komentar penuh promosi slot",
    "Pinjol bunga rendah, cek link di profil",
    "Mantap @someuser setuju banget",
    "Lanjut part 2 dong",
    "Suaranya kurang jelas di menit 3",
]


def fake_api_response(video_id, n):
    items = []
    for i in range(n):
        text = random.choice(SPAM if random.random() < 0.3 else LEGIT)
        snip = {"textDisplay": text, "publishedAt": "2026-11-18T00:00:00Z", "likeCount": 0,
                "authorChannelId": {"value": f"UC{random.randint(1, 50)}"}}
        items.append({"snippet": {"topLevelComment": {"id": f"{video_id}_c{i}", "snippet": snip}},
                      "replies": {"comments": []}})
    resp = mock.Mock(status_code=200)
    resp.json.return_value = {"items": items}
    return resp


def main():
    random.seed(0)
    assert anonymize_text("hi @budi_123 lihat https://youtube.com/@abc") == "hi @USER lihat [CHANNEL_URL]"
    s = signals("X.Y.Z 8 8 depo 10rb")
    assert s["sig_site_name"] and s["sig_terms"] >= 1, s
    assert signals("\U0001D417\U0001D418\U0001D419\U0001D7D6\U0001D7D6")["sig_styled"]
    assert signals("AB​CD77")["sig_invisible"]

    cwd = os.getcwd()
    tmp = Path(tempfile.mkdtemp())
    try:
        os.chdir(tmp)
        # 1. collector with a mocked API
        rows_all = []
        for vid, ctype in [("vidA", "gaming"), ("vidB", "news"), ("vidC", "entertainment")]:
            with mock.patch.object(yc.requests, "get", return_value=fake_api_response(vid, 150)):
                rows, units, status = yc.fetch_video(vid, ctype, "KEY", "salt", 500, "time",
                                                     True, "2026-11-18T00:00:00+00:00")
            assert status == "ok" and units == 1 and len(rows) == 150
            assert all("UC" not in r["author_hash"] for r in rows)
            rows_all += rows
        raw = Path("data/raw")
        raw.mkdir(parents=True)
        pd.DataFrame(rows_all).to_csv(raw / "comments_20261118_000000.csv", index=False)

        # 2. sheets
        with mock.patch("sys.argv", ["x", "--n-random", "200", "--n-candidate", "60",
                                     "--n-hard", "20"]):
            make_sheets.main()
        prefix = Path("data/labeling/pilot_20261118_000000")
        wb = load_workbook(f"{prefix}_annotator_A.xlsx")
        ws = wb["label"]
        assert [c.value for c in ws[1]] == ["item_id", "text", "text_visible", "label",
                                            "obfuscated", "technique", "note"]
        assert len(ws.data_validations.dataValidation) == 3
        key = pd.read_csv(f"{prefix}_key.csv")
        assert "pool" not in [c.value for c in ws[1]]

        # 3. simulate two annotators (B disagrees on a few items)
        truth = {r.item_id: ("spam" if r.sig_terms or r.sig_site_name or r.sig_styled else "legit")
                 for r in key.itertuples()}
        for who, flip in (("A", 0.0), ("B", 0.05)):
            path = f"{prefix}_annotator_{who}.xlsx"
            wb = load_workbook(path)
            ws = wb["label"]
            for row in ws.iter_rows(min_row=2):
                lab = truth[row[0].value]
                if random.random() < flip:
                    lab = random.choice(["spam", "legit", "unsure"])
                row[3].value, row[4].value = lab, "no"
            wb.save(path)

        # 4. agreement
        with mock.patch("sys.argv", ["x", "--batch", str(prefix), "--minutes-a", "60",
                                     "--minutes-b", "70"]):
            agreement.main()
        assert Path(f"{prefix}_disagreements.xlsx").exists()
        assert Path(f"logs/{prefix.name}_summary.md").exists()
        print("\nSMOKE TEST PASSED")
    finally:
        os.chdir(cwd)
        shutil.rmtree(tmp)


if __name__ == "__main__":
    main()

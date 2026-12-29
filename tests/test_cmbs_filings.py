"""Filed web pages are kept zipped, one page to a file, and every reader opens them through cmbs.filings."""
import zipfile

import pandas as pd
import pytest

from cmbs import filings, library, prospectus, statement
from cmbs.annex import build_loan_tape

PAGE = b"<html><body><table><tr><td>Class A-1</td><td>caf\xc3\xa9</td></tr></table></body></html>"


def test_a_page_reads_the_same_zipped_or_not(tmp_path):
    page = tmp_path / "10-D_2026-01-01_EX-99.1.htm"
    page.write_bytes(PAGE)
    assert filings.read_bytes(page) == PAGE and filings.on_file(page)
    packed = filings.save(page, PAGE)
    first = packed.read_bytes()
    page.unlink()
    assert packed.name == "10-D_2026-01-01_EX-99.1.htm.zip" and filings.on_file(page)
    assert filings.read_bytes(page) == PAGE and filings.read_text(page) == PAGE.decode()
    assert filings.save(page, PAGE).read_bytes() == first                       # zipping the same page twice gives the same file
    assert filings.pages(tmp_path, "10-D_*_EX-99.1.htm") == [page]


def test_a_page_that_is_not_on_file_is_named(tmp_path):
    assert not filings.on_file(tmp_path / "missing.htm")
    with pytest.raises(FileNotFoundError, match="neither missing.htm nor missing.htm.zip"):
        filings.read_bytes(tmp_path / "missing.htm")


def test_a_folder_is_zipped_page_by_page(tmp_path):
    (tmp_path / "deal").mkdir()
    (tmp_path / "deal" / "prospectus.htm").write_bytes(PAGE)
    (tmp_path / "deal" / "statement.html").write_bytes(PAGE * 2)
    (tmp_path / "deal" / "loans.xml").write_bytes(b"<assets/>")
    written = filings.zip_folder(tmp_path)
    assert sorted(p.name for p in written) == ["prospectus.htm.zip", "statement.html.zip"]
    assert sorted(p.name for p in (tmp_path / "deal").iterdir()) == ["loans.xml", "prospectus.htm.zip", "statement.html.zip"]
    assert filings.read_bytes(tmp_path / "deal" / "statement.html") == PAGE * 2


def test_no_filed_page_is_kept_unzipped():
    loose = sorted(p.name for p in library.SAMPLES.rglob("*") if p.suffix.lower() in filings.PAGE)
    assert loose == [], f"zip these with: python -m cmbs.filings {library.SAMPLES}"
    packed = sorted(library.SAMPLES.rglob("*.htm.zip"))
    assert len(packed) >= 12
    for path in packed:
        with zipfile.ZipFile(path) as archive:
            assert archive.namelist() == [path.name[:-len(filings.ZIPPED)]] and archive.testzip() is None


def test_the_statement_reader_opens_the_zipped_statements():
    for key in library.DEALS:
        f = library.files(key)
        page = f.path(f.latest_statement)
        assert not page.exists() and filings.on_file(page)
        report = statement.read(page)
        assert len(report.classes) >= 16 and len(report.loans) >= 38 and report.funds.sum() > 0


def test_the_prospectus_readers_open_the_zipped_prospectus():
    f = library.files("bnk47")
    page = f.path(f.prospectus)
    assert not page.exists() and filings.on_file(page)
    text = prospectus.text_of(page)
    assert "BANK 2024-BNK47" in text and len(prospectus.decrement_tables(text)) > 80          # a row for each class and date
    # Annex A-1, parsed from the zipped page, is the loan tape saved beside the model
    saved = pd.read_csv(f.tape_cache, parse_dates=library.DATE_COLUMNS)
    pd.testing.assert_frame_equal(build_loan_tape(page).reset_index(drop=True), saved, check_dtype=False, check_exact=False, rtol=1e-9)

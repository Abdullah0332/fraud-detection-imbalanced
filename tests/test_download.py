"""Tests for scripts/download_data.py, with urlopen replaced by an in-memory fake server."""

import importlib.util
import io
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from fraud.data import make_synthetic

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "download_data.py"
spec = importlib.util.spec_from_file_location("download_data", SCRIPT)
download_data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(download_data)


class FakeResponse(io.BytesIO):
    def __init__(self, body: bytes, status: int, headers: dict):
        super().__init__(body)
        self.status, self.headers = status, headers


@pytest.fixture
def fake_server(monkeypatch):
    """Serve one in-memory Parquet file and record the Range headers it receives."""
    df = make_synthetic(n_rows=20_000, n_components=28, seed=0)
    df["Class"] = df["Class"].astype(str)
    buffer = io.BytesIO()
    df.to_parquet(buffer, compression=None)
    payload, ranges = buffer.getvalue(), []

    def urlopen(request, timeout=None):
        assert request.get_header("User-agent") == download_data.USER_AGENT
        if request.get_method() == "HEAD":
            return FakeResponse(b"", 200, {"Content-Length": str(len(payload))})
        first, last = request.get_header("Range").removeprefix("bytes=").split("-")
        ranges.append((int(first), int(last)))
        return FakeResponse(payload[int(first) : int(last) + 1], 206, {})

    monkeypatch.setattr(download_data.urllib.request, "urlopen", urlopen)
    return df, payload, ranges


def test_range_file_reads_the_requested_bytes(fake_server):
    _, payload, ranges = fake_server
    remote = download_data.HttpRangeFile("http://unused.invalid/file.pq")
    assert remote.size == len(payload)
    remote.seek(-8, io.SEEK_END)
    assert remote.read(8) == payload[-8:]
    assert ranges == [(len(payload) - 8, len(payload) - 1)]
    assert remote.read(8) == b""  # at end of file, no request is sent
    assert len(ranges) == 1


def test_column_subset_transfers_less_than_the_file(fake_server):
    df, payload, _ = fake_server
    remote = download_data.HttpRangeFile("http://unused.invalid/file.pq")
    table = pq.ParquetFile(remote).read(columns=["Time", "V1", "Amount", "Class"])
    assert table.num_rows == len(df)
    assert table.column_names == ["Time", "V1", "Amount", "Class"]
    assert remote.bytes_fetched < len(payload) / 3


def test_main_rejects_content_that_is_not_the_published_dataset(fake_server, tmp_path, capsys):
    out = tmp_path / "creditcard.parquet"
    assert download_data.main(["--out", str(out), "--pca-components", "2"]) == 1
    assert "unexpected content" in capsys.readouterr().err
    assert not out.exists()


def test_main_writes_the_selected_columns(fake_server, tmp_path, monkeypatch):
    df, _, _ = fake_server
    monkeypatch.setattr(download_data, "EXPECTED_ROWS", len(df))
    monkeypatch.setattr(download_data, "EXPECTED_FRAUDS", int((df["Class"] == "1").sum()))
    out = tmp_path / "raw" / "creditcard.parquet"
    assert download_data.main(["--out", str(out), "--pca-components", "3"]) == 0
    assert pq.read_table(out).column_names == ["Time", "V1", "V2", "V3", "Amount", "Class"]

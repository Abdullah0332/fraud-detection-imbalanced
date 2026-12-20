"""Download the credit-card fraud dataset from OpenML (dataset id 1597). No login needed."""

from __future__ import annotations

import argparse
import io
import sys
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

URL = "https://data.openml.org/datasets/0000/1597/dataset_1597.pq"
USER_AGENT = "fraud-detection-imbalanced-downloader"
N_PCA = 28
EXPECTED_ROWS, EXPECTED_FRAUDS = 284_807, 492  # figures published with the dataset


class HttpRangeFile(io.RawIOBase):
    """Read-only, seekable file backed by HTTP range requests, so only the bytes read are fetched."""

    def __init__(self, url: str):
        self.url = url
        self.position = 0
        self.bytes_fetched = 0
        head = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(head, timeout=60) as response:
            self.size = int(response.headers["Content-Length"])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        start = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = start + offset
        return self.position

    def read(self, size: int = -1) -> bytes:
        end = self.size if size < 0 else min(self.position + size, self.size)
        if end <= self.position:
            return b""
        request = urllib.request.Request(
            self.url,
            headers={"User-Agent": USER_AGENT, "Range": f"bytes={self.position}-{end - 1}"},
        )
        with urllib.request.urlopen(request, timeout=300) as response:
            if response.status != 206:
                raise OSError(f"server ignored the range request (HTTP {response.status})")
            chunk = response.read()
        self.position += len(chunk)
        self.bytes_fetched += len(chunk)
        return chunk


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data/raw/creditcard.parquet")
    parser.add_argument("--pca-components", type=int, default=N_PCA,
                        help=f"keep V1..VN only (default {N_PCA}, all of them)")
    args = parser.parse_args(argv)
    if not 1 <= args.pca_components <= N_PCA:
        parser.error(f"--pca-components must be between 1 and {N_PCA}")

    columns = ["Time", *[f"V{i}" for i in range(1, args.pca_components + 1)], "Amount", "Class"]
    remote = HttpRangeFile(URL)
    print(f"remote file is {remote.size / 1e6:.1f} MB; fetching {len(columns)} of 31 columns")
    table = pq.ParquetFile(remote).read(columns=columns)
    print(f"transferred {remote.bytes_fetched / 1e6:.1f} MB")

    frauds = sum(1 for value in table.column("Class").to_pylist() if str(value) == "1")
    if (table.num_rows, frauds) != (EXPECTED_ROWS, EXPECTED_FRAUDS):
        print(f"unexpected content: {table.num_rows} rows, {frauds} frauds", file=sys.stderr)
        return 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out)
    print(f"wrote {out}: {table.num_rows} rows, {frauds} frauds, {len(columns)} columns")
    return 0


if __name__ == "__main__":
    sys.exit(main())

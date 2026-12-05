"""Audit official additional Webis ZIP metadata without downloading its images."""

import argparse
import hashlib
import io
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
RECORD_URL = "https://zenodo.org/api/records/5530410"
ARCHIVE = "clickbait17-test-170720.zip"


class RangeReader(io.RawIOBase):
    def __init__(self, url, size):
        self.url, self.size, self.position, self.transferred = url, size, 0, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset + (0 if whence == 0 else self.position if whence == 1 else self.size)
        if self.position < 0:
            raise ValueError("Negative archive offset")
        return self.position

    def read(self, count=-1):
        count = min(self.size - self.position, count if count >= 0 else self.size)
        if count <= 0:
            return b""
        if count > 16 * 1024 * 1024:
            raise ValueError("Unexpectedly large ZIP metadata read")
        end = self.position + count - 1
        request = urllib.request.Request(
            self.url, headers={"Range": f"bytes={self.position}-{end}",
                               "User-Agent": "clickbait-research/1.0"},
        )
        with urllib.request.urlopen(request, timeout=90) as response:
            expected = f"bytes {self.position}-{end}/{self.size}"
            if response.status != 206 or response.headers.get("Content-Range") != expected:
                raise ValueError("Server did not honor the exact archive byte range")
            data = response.read(count + 1)
        if len(data) != count:
            raise ValueError("Incomplete archive byte range")
        self.position += count
        self.transferred += count
        return data


def run(output_path, extract_dir=None):
    if output_path.exists():
        raise FileExistsError("External-source audit must use a fresh destination")
    with urllib.request.urlopen(RECORD_URL, timeout=60) as stream:
        record = json.load(stream)
    item, = [row for row in record["files"] if row["key"] == ARCHIVE]
    remote = RangeReader(item["links"]["self"], item["size"])
    with zipfile.ZipFile(remote) as archive:
        members = [
            {"name": info.filename, "bytes": info.file_size, "crc32": info.CRC}
            for info in archive.infolist()
            if Path(info.filename).name in ("instances.jsonl", "truth.jsonl")
        ]
        extracted = {}
        if extract_dir is not None:
            if extract_dir.exists():
                raise FileExistsError("External extraction directory must be fresh")
            extract_dir.mkdir(parents=True)
            for member in members:
                target = extract_dir / Path(member["name"]).name
                with archive.open(member["name"]) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output, 1024 * 1024)
                extracted[target.name] = hashlib.sha256(target.read_bytes()).hexdigest()
    labeled = sum(Path(row["name"]).name == "truth.jsonl" for row in members) == 1
    result = {
        "record_url": RECORD_URL, "archive": ARCHIVE,
        "official_archive_size": item["size"], "official_checksum": item["checksum"],
        "text_members": members, "public_truth_member_present": labeled,
        "metadata_bytes_transferred": remote.transferred,
        "extracted_sha256": extracted,
        "integrity": "HTTPS range extraction verifies ZIP member CRCs; full archive MD5 not recomputed",
        "scope": "same Webis benchmark, not independent newer or cross-source transfer",
        "status": "public labels need extraction and overlap audit" if labeled else
                  "local labeled evaluation blocked: no truth.jsonl in public archive",
        "official_description": record["metadata"]["description"],
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({name: result[name] for name in (
        "archive", "text_members", "public_truth_member_present", "status",
    )}, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/external_source_audit.json")
    parser.add_argument("--extract-dir", type=Path)
    args = parser.parse_args()
    run(args.output, args.extract_dir)

#!/usr/bin/env python3
"""Download the optional UCI SMS Spam Collection into ignored demo data."""
import argparse
import io
from pathlib import Path
import urllib.request
import zipfile

URL = "https://archive.ics.uci.edu/static/public/228/sms%2Bspam%2Bcollection.zip"
LIMIT = 2 * 1024 * 1024
DESTINATION = Path(__file__).resolve().parent / "data" / "SMSSpamCollection"


def fetch(destination):
    if destination.exists():
        print(f"Already present: {destination}")
        return
    with urllib.request.urlopen(URL, timeout=30) as response:
        payload = response.read(LIMIT + 1)
    if len(payload) > LIMIT:
        raise ValueError("archive exceeds expected size limit")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        info = archive.getinfo("SMSSpamCollection")
        if info.file_size > LIMIT:
            raise ValueError("dataset exceeds expected size limit")
        content = archive.read(info)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents accidentally replacing existing local data.
    with destination.open("xb") as output:
        output.write(content)
    print(f"Downloaded {len(content)} bytes to {destination}")
    print("Source: Almeida & Hidalgo, SMS Spam Collection (UCI), DOI 10.24432/C5CC84, CC BY 4.0")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DESTINATION)
    args = parser.parse_args()
    try:
        fetch(args.output)
    except (OSError, ValueError, zipfile.BadZipFile, KeyError) as exc:
        parser.exit(1, f"Download failed: {exc}\n")

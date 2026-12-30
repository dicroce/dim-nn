#!/usr/bin/env python3
"""Downloads the CIFAR-10 dataset (binary version, about 170 MB) for dim-nn.

    python get_cifar10.py [directory]

The files go in "data" next to this script, unless you give another directory.
Each .bin file has 10000 images of 3073 bytes: a label (0-9), then 1024 bytes
each of red, green and blue. See https://www.cs.toronto.edu/~kriz/cifar.html
"""

import hashlib
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

URL = "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"
MD5 = "c32a1d4ab5d03f1284b67883e8d87530"  # Published on the CIFAR-10 page

BIN_FILES = [f"data_batch_{i}.bin" for i in range(1, 6)] + ["test_batch.bin"]
BIN_SIZE = 10000 * 3073
NAMES_FILE = "batches.meta.txt"  # The names of the 10 classes


def is_complete(directory):
    return (directory / NAMES_FILE).is_file() and all(
        (directory / name).is_file() and (directory / name).stat().st_size == BIN_SIZE
        for name in BIN_FILES
    )


def download(url, path):
    md5 = hashlib.md5()
    done = 0
    with urllib.request.urlopen(url, timeout=60) as response, open(path, "wb") as out:
        total = int(response.headers.get("Content-Length", 0))
        while chunk := response.read(1 << 20):
            out.write(chunk)
            md5.update(chunk)
            done += len(chunk)
            print(f"\r{done >> 20} of {total >> 20} MB", end="", flush=True)
    print()
    return md5.hexdigest()


def extract(archive, directory):
    # Only take the files we want, and drop the folder they are in
    wanted = set(BIN_FILES + [NAMES_FILE])
    with tarfile.open(archive) as tar:
        for member in tar:
            name = Path(member.name).name
            if member.isfile() and name in wanted:
                with tar.extractfile(member) as src, open(directory / name, "wb") as dst:
                    shutil.copyfileobj(src, dst)


def main():
    directory = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "data"

    if is_complete(directory):
        print(f"CIFAR-10 is already in {directory}")
        return

    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / "cifar-10-binary.tar.gz.part"
    try:
        print(f"Downloading {URL}")
        if download(URL, archive) != MD5:
            sys.exit("The download is damaged (wrong checksum), please try again.")
        extract(archive, directory)
    except OSError as error:
        sys.exit(f"Could not get CIFAR-10: {error}")
    finally:
        archive.unlink(missing_ok=True)

    if not is_complete(directory):
        sys.exit("Some files are missing from the download.")
    print(f"CIFAR-10 is ready in {directory}")


if __name__ == "__main__":
    main()

"""Download the pinned official Qwen checkpoint into the requested model directory."""
import argparse
import hashlib
import os
import shutil
import subprocess
import time
from pathlib import Path
from urllib.request import urlopen

REV = "c1899de289a04d12100db370d81485cdf75e47ca"
FILES = {
    "config.json": "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
    "generation_config.json": "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "model.safetensors": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
}


def check(path, expected):
    if not path.is_file():
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == expected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    a = p.parse_args()
    a.destination.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        path = a.destination / name
        if path.exists():
            if not check(path, expected):
                raise ValueError(f"Existing {path} has a different hash; choose a new directory")
            print(f"Verified existing {name}", flush=True)
            continue
        url = f"https://huggingface.co/Qwen/Qwen3-0.6B/resolve/{REV}/{name}?download=true"
        temp = path.with_name(path.name+".part")
        print(f"Downloading {name}", flush=True)
        curl = shutil.which("curl.exe" if os.name == "nt" else "curl")
        if check(temp, expected):
            temp.replace(path)
            continue
        if curl:
            cmd = [curl, "-fsSL", "--retry", "2", "--connect-timeout", "15", "--max-time", "14400"]
            for attempt in range(12):
                offset = temp.stat().st_size if temp.is_file() else 0
                resume = ["--continue-at", "-"] if offset else []
                if offset:
                    print(f"Resuming {name} from {offset:,} bytes", flush=True)
                args = cmd + resume + ["--output", str(temp), url]
                result = subprocess.run(args)
                if result.returncode == 0:
                    break
                # Preserve partial bytes on disconnect; recompute the offset for each new request.
                if result.returncode not in (5, 6, 7, 18, 28, 35, 52, 55, 56, 92) or attempt == 11:
                    result.check_returncode()
                time.sleep(min(30, 2 ** (attempt + 1)))
        else:
            with urlopen(url, timeout=90) as response, temp.open("wb") as out:
                shutil.copyfileobj(response, out, 1 << 20)
        if not check(temp, expected):
            raise ValueError(f"Invalid SHA-256 for {temp}")
        temp.replace(path)
    print("PASS: all official artifacts verified")


if __name__ == "__main__":
    main()

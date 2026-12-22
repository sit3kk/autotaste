"""Build a benchmark dataset from Music Arena battles (CC-BY-4.0).

GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/datasets/music-arena/music-arena-dataset
git -C music-arena-dataset checkout 4dbe538410a1c14eb65270839c6fcd150c65c9fe
python examples/music_arena.py music-arena-dataset arena
music-eval benchmark --dataset arena -e tunejury,levels -j 4
"""

import json
import random
import sys
from pathlib import Path
from urllib.request import urlretrieve

REVISION = "4dbe538410a1c14eb65270839c6fcd150c65c9fe"
URL = f"https://huggingface.co/datasets/music-arena/music-arena-dataset/resolve/{REVISION}/"
PERIOD, SIZE = "12-2026JUL", 240


def usable(r: dict) -> bool:
    return (
        r["preference"] in ("A", "B")
        and bool(r["audio_a"] and r["audio_b"])
        and max(r["duration_a"], r["duration_b"]) <= 190
        and min(r["total_listening_time_a"], r["total_listening_time_b"]) > 3
    )


def main(source: Path, out: Path) -> None:
    files = sorted((source / "battle_data" / PERIOD).glob("*.json"))
    battles = [r for f in files if usable(r := json.loads(f.read_text("utf-8")))]
    random.Random(0).shuffle(battles)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "manifest.jsonl").open("w", encoding="utf-8") as manifest:
        for r in battles[:SIZE]:
            row = {
                "preference": r["preference"].lower(),
                "genre": "instrumental" if r["is_instrumental"] else "vocal",
                "track": r["battle_uuid"],
                "artist": r["user_pseudonym"],  # battles by one listener are resampled together
                "prompt": r["prompt"],
            }
            for side in ("audio_a", "audio_b"):
                row[side] = Path(r[side]).name
                if not (out / row[side]).exists():
                    urlretrieve(URL + r[side], out / row[side])
            manifest.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))

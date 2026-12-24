"""Archived dataset audit utility."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "oxford-iiit-pet"
IMAGE_DIR = DATA_DIR / "images"
ANNOTATION_DIR = DATA_DIR / "annotations"

def read_annotation(filename):
    with open(ANNOTATION_DIR / filename, "r") as f:
        return {
            line.split()[0]
            for line in f
            if line.strip()
        }

trainval = read_annotation("trainval.txt")
test = read_annotation("test.txt")

official = trainval | test

actual = {
    path.stem
    for path in IMAGE_DIR.glob("*.jpg")
}

print("Trainval images:", len(trainval))
print("Test images:", len(test))
print("Unique annotated images:", len(official))
print("Actual images:", len(actual))

missing = official - actual
extra = actual - official

print("\nMissing images:", len(missing))
print("Extra images:", len(extra))

if missing:
    print("\nMissing filenames:")
    print(sorted(missing)[:20])

if extra:
    print("\nExtra filenames:")
    print(sorted(extra)[:50])

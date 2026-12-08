
from pathlib import Path

root = Path(".")

print("Searching for leaf grouping directories...\n")

for path in root.rglob("*"):

    if path.is_dir() and "leaf_group" in path.name.lower():

        print(f"\nFOUND DIRECTORY: {path}")

        for item in path.rglob("*"):
            if item.is_file():
                print("  FILE:", item)

print("\n\nSearching for grouping-related filenames...\n")

extensions = {".csv", ".txt", ".json", ".xlsx", ".xml"}

for path in root.rglob("*"):
    if path.is_file():
        if (
            "group" in path.name.lower()
            or "leaf" in path.name.lower()
        ) and path.suffix.lower() in extensions:
            print(path)

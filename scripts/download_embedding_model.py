import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from starter.embedding import (
    EXPECTED_MODEL_IDENTITY,
    MODEL_CACHE_DIR,
    MODEL_REPOSITORY,
    MODEL_REVISION,
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=MODEL_CACHE_DIR)
    args = parser.parse_args(argv)
    output = args.output

    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=MODEL_REPOSITORY,
        revision=MODEL_REVISION,
        local_dir=output,
    )
    (output / "model_manifest.json").write_text(
        json.dumps(EXPECTED_MODEL_IDENTITY, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

"""Write the committed OpenAPI snapshot consumed by the frontend.

    python backend/scripts/dump_openapi.py      # from the repo root
    cd backend && python scripts/dump_openapi.py

The snapshot (`backend/openapi.json`) is the contract between this service and
`frontend/src/api/generated.ts`: `npm run gen:api` derives the TypeScript types
from it, and CI regenerates both and fails on any diff. Settings are pinned
without an env file so a developer's `.env` cannot leak into the snapshot (the
document carries ``info.version``, and a changed version is drift the diff
should show — the default is what CI writes).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
# `python backend/scripts/dump_openapi.py` puts ``backend/scripts`` on sys.path;
# the app package lives one level up.
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.config import Settings  # noqa: E402  (path set above)
from app.main import create_app  # noqa: E402

SNAPSHOT = BACKEND_ROOT / "openapi.json"


def build_snapshot() -> str:
    """The document as committed: sorted keys, 2-space indent, one trailing newline.

    Sorted keys make the diff a real change detector: FastAPI's own ordering is
    stable today, but nothing in the contract depends on insertion order.
    """
    app = create_app(Settings(_env_file=None, log_level="WARNING"))
    return json.dumps(app.openapi(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def main() -> None:
    SNAPSHOT.write_text(build_snapshot(), encoding="utf-8")
    print(f"wrote {SNAPSHOT.relative_to(BACKEND_ROOT)}")


if __name__ == "__main__":
    main()

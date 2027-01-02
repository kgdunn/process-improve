"""Write the index that a search of the design catalog reads: one line for each design, with what a search needs of it.

Working the index out from the designs takes 10 to 90 seconds, longer than a tool call may take. So it is made here and
kept in the package, and ``tests/test_design_catalog.py`` fails when it is no longer what the catalog gives: run this
again after a change to a case of the reference catalog, to a generated design or to how a design is described.

Run from the repository root::

    uv run python scripts/catalog_index.py
"""

from __future__ import annotations

import json

from process_improve.experiments.design_catalog import INDEX, search_fields

if __name__ == "__main__":
    lines = [json.dumps(fields, ensure_ascii=False, separators=(",", ":")) for fields in search_fields()]
    INDEX.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(lines)} designs to {INDEX}.")

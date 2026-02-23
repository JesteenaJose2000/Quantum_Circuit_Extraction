"""Build JSON metadata for all extracted circuit images.

Output structure (top-level JSON object):
{
  "<filename>.png": {
    "arxiv_id": "1234.56789",
    "page": 3,
    "figure_number": 14,
    "quantum_gates": ["h", "cx", ...],
    "quantum_problem": "Shor's algorithm",
    "descriptions": ["caption text...", "mention ctx 1...", ...],
    "text_positions": [
        [(page0, begin0), (page0, end0)],
        [(page1, begin1), (page1, end1)],
        ... (aligned with descriptions list)
    ]
  },
  ...
}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any, List, Tuple

import fitz  # PyMuPDF
import pandas as pd

from circuit_figure_extractor.config import PROJECT_ROOT, CSV_OUT


def build_metadata_json(
    csv_path: Path | str | None = None,
    output_path: Path | str | None = None,
) -> Path:
    """Build JSON metadata for all images in the CSV.

    Args:
        csv_path: Path to the CSV produced by `run_batch` (defaults to
                  `circuit_figure_extractor.config.CSV_OUT`).
        output_path: Path to output JSON file. If None, writes to
                     `outputs/images_metadata.json` under project root.

    Returns:
        Path to the written JSON file.
    """
    if csv_path is None:
        csv_path = CSV_OUT
    csv_path = Path(csv_path)

    if output_path is None:
        output_path = PROJECT_ROOT / "outputs" / "images_metadata.json"
    output_path = Path(output_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    # Optional: algorithm_name column may exist if Run_Full_Pipeline step 3 ran
    has_algo = "algorithm_name" in df.columns

    metadata: Dict[str, Dict[str, Any]] = {}

    for _, row in df.iterrows():
        arxiv_id = str(row.get("arxiv_id", "")).strip()
        if not arxiv_id:
            continue

        image_path = Path(str(row.get("image_path", "")).strip())
        if not image_path.name:
            continue

        filename = image_path.name
        page = int(row.get("page", 0))
        fig_no = int(row.get("fig_no", 0))

        # Gates list is stored as JSON string in column "gates"
        gates_raw = row.get("gates", "[]")
        try:
            gates = json.loads(gates_raw) if isinstance(gates_raw, str) else list(gates_raw)
        except Exception:
            gates = []

        quantum_problem = ""
        if has_algo:
            qp = row.get("algorithm_name", "")
            if isinstance(qp, str):
                quantum_problem = qp

        # Descriptions: caption + all mention contexts
        caption = str(row.get("caption", ""))
        mentions_raw = row.get("mention_contexts_json", "[]")
        try:
            mentions: List[str] = json.loads(mentions_raw) if isinstance(mentions_raw, str) else []
        except Exception:
            mentions = []

        descriptions: List[str] = []
        if caption:
            descriptions.append(caption)
        descriptions.extend([m for m in mentions if isinstance(m, str) and m.strip()])

        # Text positions are already computed and stored in CSV as JSON
        text_pos_raw = row.get("text_positions_json", "[]")
        try:
            text_positions = json.loads(text_pos_raw) if isinstance(text_pos_raw, str) else []
        except Exception:
            text_positions = []

        metadata[filename] = {
            "arxiv_id": arxiv_id,
            "page": page,
            "figure_number": fig_no,
            "quantum_gates": gates,
            "quantum_problem": quantum_problem,
            "descriptions": descriptions,
            "text_positions": text_positions,
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    return output_path


if __name__ == "__main__":
    out = build_metadata_json()
    print(f"Wrote image metadata JSON to: {out}")

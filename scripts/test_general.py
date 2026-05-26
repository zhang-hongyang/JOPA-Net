from pathlib import Path
import sys

PROJECT_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "src").exists())
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.eval_entry import default_eval_defaults, run_evaluation
from src.utils.project import ensure_runtime_ready


ensure_runtime_ready()


if __name__ == "__main__":
    run_evaluation(
        default_eval_defaults(
            "configs/data/megadepth_test_1500.py",
            "dump/jopa_full_megadepth",
        )
    )

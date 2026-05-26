from pathlib import Path
import sys


def _inject_project_root() -> None:
    for parent in Path(__file__).resolve().parents:
        if (parent / "src").exists():
            root = str(parent)
            if root not in sys.path:
                sys.path.insert(0, root)
            return


_inject_project_root()

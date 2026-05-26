from src.utils.eval_entry import default_eval_defaults, run_evaluation
from src.utils.project import ensure_runtime_ready


ensure_runtime_ready()


if __name__ == "__main__":
    run_evaluation(
        default_eval_defaults(
            "configs/data/scannet_test_1500.py",
            "dump/jopa_full_scannet",
            accelerator="gpu",
            strategy="ddp",
        )
    )

"""Entry point for full training, offline blending and independent CSV checks."""

import argparse
from pathlib import Path

from common import OUT, RAW, tasks
from v4 import submission

RESULT = Path("submissions/submission_v4.csv")
TRAIN_SIZE = (10185, 10046)


def full(device):
    import torch

    import features
    import prepare
    import train_round2
    import trees
    from v3 import pretrain, train
    from v4 import gat

    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA недоступна")
        torch.cuda.set_device(0)
    device = torch.device(device)
    torch.set_num_threads(1)
    train_rows, _ = tasks()
    assert (len(train_rows), train_rows["index"].nunique()) == TRAIN_SIZE
    submission.inputs(RAW)
    if RESULT.exists() or (OUT.exists() and any(OUT.iterdir())):
        raise FileExistsError("Для full нужны пустой artifacts/ и свободное имя " + str(RESULT))
    OUT.mkdir(exist_ok=True)
    prepare.run()
    features.main()
    trees.run()
    train_round2.run()
    pretrain.run(device)
    train.run(device)
    gat.run()
    submission.assemble(RAW, OUT, RESULT)


def main():
    parser = argparse.ArgumentParser(description="HW3 · V4")
    modes = parser.add_subparsers(dest="mode", required=True)
    fit = modes.add_parser("full", help="от исходных данных до CSV")
    fit.add_argument(
        "--device", choices=["cpu", "cuda"], default="cpu", help="устройство для SSL и M"
    )
    mix = modes.add_parser("blend", help="собрать CSV из прогнозов отдельных seed")
    verify = modes.add_parser("check", help="проверить CSV без обучения")
    for mode in (mix, verify):
        mode.add_argument("--data", type=Path, default=RAW)
        mode.add_argument("--output", type=Path, default=RESULT, help="путь к итоговому CSV")
    mix.add_argument("--artifacts", type=Path, default=OUT)
    verify.add_argument(
        "--artifacts", type=Path, help="дополнительно проверить формулу по прогнозам"
    )
    args = parser.parse_args()
    if args.mode == "full":
        import torch

        torch.set_num_interop_threads(1)
        full(args.device)
    elif args.mode == "blend":
        submission.assemble(args.data, args.artifacts, args.output)
    else:
        sample, test = submission.inputs(args.data)
        ref = None
        if args.artifacts:
            ref = submission.blend(*submission.components(args.artifacts, test))
        submission.check(args.output, sample, ref)


if __name__ == "__main__":
    main()

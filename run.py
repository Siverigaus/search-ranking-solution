import argparse
from pathlib import Path

from export import export_predictions
from prepare import prepare
from train import train_and_predict

INPUT_FILES = ('train.csv.gz', 'test.csv.gz', 'sample_submission.csv')


def main():
    parser = argparse.ArgumentParser(description='Train and score search listings.')
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=Path('run-output'))
    args = parser.parse_args()
    missing = [name for name in INPUT_FILES if not (args.data_dir / name).is_file()]
    if missing:
        parser.error('Missing input files: ' + ', '.join(missing))

    submission = args.output_dir / 'submission.csv'
    if submission.exists():
        parser.error(f'{submission} already exists. Choose a new output directory.')
    work_dir = args.output_dir / 'work'
    work_dir.mkdir(parents=True, exist_ok=True)
    prepare(args.data_dir, work_dir)
    train_and_predict(work_dir)
    export_predictions(work_dir, args.data_dir / 'sample_submission.csv', submission)


if __name__ == '__main__':
    main()

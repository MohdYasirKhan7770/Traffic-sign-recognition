from pathlib import Path
import shutil

import kagglehub


DATASET_HANDLE = "meowmeowmeowmeowmeow/gtsrb-german-traffic-sign"
PROJECT_DIR = Path(__file__).resolve().parent
TRAIN_DESTINATION = PROJECT_DIR / "dataset" / "Train"
EXPECTED_CLASSES = {str(class_id) for class_id in range(43)}


def find_training_directory(dataset_path):
    for candidate in dataset_path.rglob("Train"):
        if not candidate.is_dir():
            continue
        class_directories = {
            entry.name for entry in candidate.iterdir()
            if entry.is_dir() and entry.name.isdigit()
        }
        if EXPECTED_CLASSES.issubset(class_directories):
            return candidate

    raise FileNotFoundError(
        f"Could not find a Train directory containing classes 0 through 42 "
        f"under {dataset_path}."
    )


def main():
    dataset_path = Path(kagglehub.dataset_download(DATASET_HANDLE))
    training_directory = find_training_directory(dataset_path)

    if TRAIN_DESTINATION.exists():
        raise FileExistsError(
            f"{TRAIN_DESTINATION} already exists. Remove or rename it before "
            "downloading the dataset again."
        )

    TRAIN_DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(training_directory, TRAIN_DESTINATION)
    print(f"Training dataset copied to: {TRAIN_DESTINATION}")


if __name__ == "__main__":
    main()

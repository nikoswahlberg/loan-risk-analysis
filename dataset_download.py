import kagglehub

from config import DATASET_HANDLE, DATASET_VERSION

# Downloads the pinned version (see config.DATASET_VERSION). Run this manually with a
# bumped version number if you want to check for and switch to newer dataset releases.
path = kagglehub.dataset_download(f"{DATASET_HANDLE}/versions/{DATASET_VERSION}")

print("Path to dataset files:", path)

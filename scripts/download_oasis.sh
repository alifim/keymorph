#!/usr/bin/env bash
# Download the official Learn2Reg OASIS package and its evaluation reference.
# Run with nohup to keep downloading after disconnecting.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="$ROOT/dataset/oasis_l2r2021"
RAW_DIR="$DATA_DIR/raw"
METADATA_DIR="$DATA_DIR/metadata"
REFERENCE_DIR="$DATA_DIR/reference/L2R"
ARCHIVE="$RAW_DIR/OASIS.zip"
DATA_URL="https://cloud.imi.uni-luebeck.de/s/xcZrLSQYtK68em8/download"
EVALUATOR_URL="https://github.com/MDL-UzL/L2R.git"
PAIRS_2021_URL="https://cloud.imi.uni-luebeck.de/s/3QCzQ3PsrFxj8eA/download"
VALIDATION_2021_URL="https://cloud.imi.uni-luebeck.de/s/JB5z4ipT9CQXMDJ/download/L2R_2021_Task3_validation_skull_stripped.zip"
VALIDATION_2021_ARCHIVE="$RAW_DIR/learn2reg2021/L2R_2021_Task3_validation_skull_stripped.zip"

for dependency in curl git unzip sha256sum flock; do
    command -v "$dependency" >/dev/null || {
        printf 'Missing required command: %s\n' "$dependency" >&2
        exit 1
    }
done

mkdir -p "$RAW_DIR" "$METADATA_DIR" "$DATA_DIR/reference"
exec 9>"$DATA_DIR/.download.lock"
flock -n 9 || {
    printf 'An OASIS download is already running. Check download.log.\n' >&2
    exit 1
}

if [[ ! -f "$DATA_DIR/.gitignore" ]]; then
    printf 'raw/\nreference/\n*.log\n.download.lock\n' > "$DATA_DIR/.gitignore"
fi

trap 'printf "Download stopped before completion. Check the last error in download.log.\n" >&2' ERR

if [[ -f "$ARCHIVE" ]] && unzip -tq "$ARCHIVE" >/dev/null 2>&1; then
    printf 'An intact OASIS.zip already exists; using it.\n'
else
    printf 'Downloading OASIS.zip (about 1.35 GiB); partial downloads will resume.\n'
    # This header is required for the public Nextcloud redirect and range requests.
    curl --fail --location --show-error --no-progress-meter \
        --header 'X-Requested-With: XMLHttpRequest' \
        --continue-at - \
        --retry 20 --retry-all-errors --retry-delay 30 \
        --connect-timeout 30 --speed-time 120 --speed-limit 1024 \
        --output "$ARCHIVE" "$DATA_URL"
    printf 'Checking ZIP integrity.\n'
    unzip -tq "$ARCHIVE"
fi

printf 'Extracting the dataset.\n'
unzip -oq "$ARCHIVE" -d "$RAW_DIR"
test -f "$RAW_DIR/OASIS/OASIS_dataset.json"
cp "$RAW_DIR/OASIS/OASIS_dataset.json" "$METADATA_DIR/"
cp "$RAW_DIR/OASIS/README.txt" "$METADATA_DIR/"
cp "$RAW_DIR/OASIS/changelog.txt" "$METADATA_DIR/"

printf 'Saving official evaluation code and pair configurations.\n'
# A cancelled clone can leave an incomplete .git directory. Verify that Git
# identifies this exact directory, rather than finding the parent repository.
if [[ "$(git -C "$REFERENCE_DIR" rev-parse --show-toplevel 2>/dev/null || true)" != "$REFERENCE_DIR" ]] \
    || [[ ! -f "$REFERENCE_DIR/evaluation/evaluation_configs/OASIS_VAL_evaluation_config.json" ]] \
    || [[ ! -f "$REFERENCE_DIR/evaluation/evaluation_configs/OASIS_TEST_evaluation_config.json" ]]; then
    if [[ -e "$REFERENCE_DIR" ]]; then
        mv -- "$REFERENCE_DIR" "${REFERENCE_DIR}.incomplete_$(date +%s)_$$"
    fi
    git clone --depth 1 "$EVALUATOR_URL" "$REFERENCE_DIR"
fi
# Record the revision actually downloaded and reuse it on subsequent runs.
git -C "$REFERENCE_DIR" rev-parse HEAD > "$METADATA_DIR/evaluator_commit.txt"
cp "$REFERENCE_DIR/evaluation/evaluation_configs/OASIS_VAL_evaluation_config.json" "$METADATA_DIR/"
cp "$REFERENCE_DIR/evaluation/evaluation_configs/OASIS_TEST_evaluation_config.json" "$METADATA_DIR/"
printf '%s\n%s\n%s\n%s\n' "$DATA_URL" "$EVALUATOR_URL" "$PAIRS_2021_URL" "$VALIDATION_2021_URL" > "$METADATA_DIR/source_urls.txt"
sha256sum "$ARCHIVE" > "$METADATA_DIR/OASIS.zip.sha256"

printf 'Verifying the validation subjects against the original Learn2Reg 2021 release.\n'
mkdir -p "$RAW_DIR/learn2reg2021"
if [[ ! -s "$METADATA_DIR/learn2reg2021_pairs_val.csv" ]]; then
    curl --fail --location --show-error --no-progress-meter \
        --header 'X-Requested-With: XMLHttpRequest' \
        --retry 5 --retry-all-errors --retry-delay 5 --connect-timeout 30 \
        --output "$METADATA_DIR/learn2reg2021_pairs_val.csv.partial" "$PAIRS_2021_URL"
    mv -- "$METADATA_DIR/learn2reg2021_pairs_val.csv.partial" "$METADATA_DIR/learn2reg2021_pairs_val.csv"
fi
if [[ ! -f "$VALIDATION_2021_ARCHIVE" ]] || ! unzip -tq "$VALIDATION_2021_ARCHIVE" >/dev/null 2>&1; then
    curl --fail --location --show-error --no-progress-meter \
        --header 'X-Requested-With: XMLHttpRequest' \
        --continue-at - --retry 20 --retry-all-errors --retry-delay 30 \
        --connect-timeout 30 --speed-time 120 --speed-limit 1024 \
        --output "$VALIDATION_2021_ARCHIVE" "$VALIDATION_2021_URL"
    unzip -tq "$VALIDATION_2021_ARCHIVE"
fi
"$ROOT/.venv/bin/python" "$ROOT/scripts/verify_oasis_2021.py" --data-root "$DATA_DIR"
"$ROOT/.venv/bin/python" "$ROOT/scripts/download_oasis_evaluator.py" --data-root "$DATA_DIR"

printf 'COMPLETE: dataset downloaded, integrity checked, and extracted.\n'
printf 'Dataset: %s\n' "$RAW_DIR/OASIS"
printf 'Evaluation source: %s\n' "$REFERENCE_DIR/evaluation"
printf 'Metadata: %s\n' "$METADATA_DIR"

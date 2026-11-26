#!/usr/bin/env bash
# Download and preprocess all datasets into data/processed. Needs internet (on Kaggle: Settings -> Internet on).
#   bash scripts/download_data.sh            # ml-1m, beauty5, beauty, steam
#   bash scripts/download_data.sh --with-ts  # + ml-1m-ts (grouplens, real timestamps, for the temporal split)
#   bash scripts/download_data.sh --ml20m    # + ml-20m
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw data/processed
SASREC=https://raw.githubusercontent.com/kang205/SASRec/master/data

for f in ml-1m Beauty Steam; do
  [ -f data/raw/$f.txt ] || wget -q -O data/raw/$f.txt "$SASREC/$f.txt"
done
# SASRec files are already filtered and chronologically ordered per user (no timestamps).
python data/prepare.py --format txt --input data/raw/ml-1m.txt  --name ml-1m  --k_user 1 --k_item 1
python data/prepare.py --format txt --input data/raw/Beauty.txt --name beauty --k_user 1 --k_item 1
python data/prepare.py --format txt --input data/raw/Beauty.txt --name beauty5 --k_user 5 --k_item 5
python data/prepare.py --format txt --input data/raw/Steam.txt  --name steam  --k_user 1 --k_item 1

if [[ " $* " == *" --with-ts "* ]]; then
  [ -f data/raw/ml-1m/ratings.dat ] || (wget -q -O data/raw/ml-1m.zip https://files.grouplens.org/datasets/movielens/ml-1m.zip && unzip -q -o data/raw/ml-1m.zip -d data/raw)
  python data/prepare.py --format ml-1m --input data/raw/ml-1m/ratings.dat --name ml-1m-ts
fi
if [[ " $* " == *" --ml20m "* ]]; then
  [ -f data/raw/ml-20m/ratings.csv ] || (wget -q -O data/raw/ml-20m.zip https://files.grouplens.org/datasets/movielens/ml-20m.zip && unzip -q -o data/raw/ml-20m.zip -d data/raw)
  python data/prepare.py --format ml-20m --input data/raw/ml-20m/ratings.csv --name ml-20m
fi
ls -la data/processed

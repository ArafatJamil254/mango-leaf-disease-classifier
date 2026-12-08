# Where the dataset goes
#
# Download the MLDID v1 dataset from Mendeley Data
# (https://data.mendeley.com/datasets/jpwtpv2c4s/1,
# doi: 10.17632/jpwtpv2c4s.1, CC BY 4.0) and unzip it under data/raw/,
# then split it into train and val:
#
#   python scripts/split_data.py --data data/raw/mldid --out data
#
# That gives you this layout, one folder per class:
#
#   data/
#     train/
#       Anthracnose/   <- .jpg files
#       Healthy/
#       ...one folder per class
#     val/
#       Anthracnose/
#       Healthy/
#       ...
#
# data/train, data/val and data/raw are gitignored on purpose, the real
# dataset is too big to push. data/sample/ is the only folder with images
# in the repo, and those are synthetic test images, not real leaves.

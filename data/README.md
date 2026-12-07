# Where the dataset goes
#
# Download the MangoLeafBD dataset from Kaggle
# (https://www.kaggle.com/datasets/aryashah2k/mango-leaf-disease-dataset)
# and lay it out like this:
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

# Mango Leaf Disease Classifier

I am building this because mango is a big crop in Bangladesh and farmers often
lose a lot of yield to leaf diseases. The idea is simple: take a photo of a
mango leaf and let a small CNN tell you if it looks healthy or diseased.

This started as my CNN assignment (the notebook in my Mango_Leaf_CNN_Assignment
repo). That was just a notebook, so here I am turning it into a small web app
that someone can actually use.

## Dataset

I am using the MangoLeafBD dataset (Ali et al., 2022). It has 4000 images,
500 in each of 8 classes: Anthracnose, Bacterial Canker, Cutting Weevil,
Die Back, Gall Midge, Powdery Mildew, Sooty Mould, and Healthy. The photos
were taken in mango orchards in Bangladesh.

- Kaggle: https://www.kaggle.com/datasets/aryashah2k/mango-leaf-disease-dataset
- Original data: Mendeley Data, doi: 10.17632/hxsnvwty3r.1

The dataset is not in this repo (it is too big for git). Download it from
Kaggle and put the images under `data/` like this:

```
data/
  train/
    Anthracnose/...
    Healthy/...
    ...
  val/
    Anthracnose/...
    ...
```

One folder per class, images inside. `scripts/prepare_data.py` checks that
the folders look right and prints how many images are in each class.

For now the repo only has a small sample set under `data/sample/` so the
scripts can run without the real data. Those images are synthetic (just
generated with PIL), not real leaves — they are only there to test the
pipeline. Do not use them to judge the model.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# check the dataset folders
python scripts/prepare_data.py --data data/train

# train the baseline model (2 epochs, 64x64 images, small CNN)
python model/train.py --data data/sample --epochs 2 --out model/saved_model.keras

# start the web app
python app/main.py
```

Then open http://127.0.0.1:5000 in your browser. Step 1 is just the home
page — uploading a photo and getting a prediction comes in step 2.

## What I learned so far

- A small CNN can learn something even from tiny images, but the data matters
  a lot more than the model. Bad or unbalanced data gives a bad model.
- Keeping the training script simple made it much easier to debug when
  something broke.

## TODO

- [ ] Train on the real MangoLeafBD data and check accuracy per class
- [ ] Add the upload + prediction page (step 2)
- [ ] Try a bigger image size and a bit of augmentation
- [ ] Show the top 3 predictions with confidence, not just one label

# Mango Leaf Disease Classifier

I am building this because mango is a big crop in Bangladesh and farmers often
lose a lot of yield to leaf diseases. The idea is simple: take a photo of a
mango leaf and let a small CNN tell you if it looks healthy or diseased.

This started as my CNN assignment (the notebook in my Mango_Leaf_CNN_Assignment
repo). That was just a notebook, so here I am turning it into a small web app
that someone can actually use.

## Dataset

I am using the MLDID v1 dataset. It has 3,000 images in 5 classes:
Anthracnose, Bacterial Canker, Die Back, Gall Midge, and Healthy. The photos
were taken in mango orchards in Bangladesh.

- Mendeley Data, doi: 10.17632/jpwtpv2c4s.1 (CC BY 4.0)

The dataset is not in this repo (it is too big for git). Download it from
Mendeley and put the images under `data/` like this:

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

## Model

The model is the same one from my assignment: a small PyTorch CNN with
3 conv blocks (16, 32, 64 filters), 64x64 images, Adam with lr 0.001.
The notebook got 81.67% test accuracy on the real data, but Anthracnose
was weak (about 51% recall), so that is the class to watch when I retrain.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# check the dataset folders
python scripts/prepare_data.py --data data/train

# train (2 epochs on the sample set, just to check the pipeline)
python model/train.py --data data/sample --epochs 2

# train properly on the real data (30 epochs, like the assignment)
python model/train.py --data data/train --epochs 30

# start the web app
python app/main.py
```

Then open http://127.0.0.1:5000 in your browser, upload a leaf photo,
and you get the predicted class with a confidence score, plus the scores
for all 5 classes.

## What I learned so far

- A small CNN can learn something even from tiny images, but the data matters
  a lot more than the model. Bad or unbalanced data gives a bad model.
- Keeping the training script simple made it much easier to debug when
  something broke.
- Moving the notebook model into a web app meant splitting things up: the
  model in one file, training in another, prediction in another. That made
  the Flask part much shorter.
- Per-class accuracy matters more than the overall number. The assignment
  model looked fine at 81.67% overall, but it was bad at Anthracnose, which
  is the one farmers would care about most.

## TODO

- [ ] Train on the real MLDID data and check accuracy per class
- [ ] Try a bigger image size and a bit of augmentation
- [ ] Look at why Anthracnose is hard and whether more data helps

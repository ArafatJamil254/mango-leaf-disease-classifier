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

The real data is now here (step 4): I downloaded the MLDID v1 zip from
Mendeley in my browser, unzipped it into `data/raw/` and split it with
`scripts/split_data.py` into 2,400 train / 600 val images. The zip had
two folder names that did not match the class list (`Gall_Mid` and
`healthy`), so they were renamed to `Gall_Midge` and `Healthy` while
extracting. The raw images, train/val folders and trained weights are
gitignored — the dataset is too big for git, and the weights can be
rebuilt by running `model/train.py` again.

## Model

The model started as the same one from my assignment: a small PyTorch
CNN with 3 conv blocks (16, 32, 64 filters), 64x64 images, Adam with
lr 0.001. The notebook got 81.67% test accuracy on the real data, but
Anthracnose was weak (about 51% recall), so that is the class to watch
when I retrain.

Step 7 replaced it with a pretrained ResNet18 (see the Step 7 section
below) because the small CNN failed on real photos from the web. The
old model is still in `model/model.py` for reference.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# check the dataset folders
python scripts/prepare_data.py --data data/train

# split a dataset into train and val (80/20 per class)
python scripts/split_data.py --data data/sample --out data

# train (5 epochs on the sample set, just to check the pipeline)
python model/train.py --data data/train --val data/val --epochs 5

# check accuracy per class on the val set
python scripts/evaluate.py --data data/val --weights model/mango_cnn.pth

# train properly on the real data (30 epochs, like the assignment)
python model/train.py --data data/train --val data/val --epochs 30

# start the web app
python app/main.py
```

Then open http://127.0.0.1:5000 in your browser, upload a leaf photo,
and you get the predicted class with a confidence score, plus the scores
for all 5 classes.

## Live demo

Try it here: https://mango-leaf-disease-arafat.streamlit.app/

Upload a leaf photo (JPG or PNG) and the result appears on its own,
or tap one of the sample leaves if you do not have a photo ready.
It runs on Streamlit Community Cloud (free plan), same model as
this repo.

## Screenshots

The home page, and a prediction on a real Anthracnose leaf from the
val set:

![Home page](docs/screenshots/home.png)

![A prediction](docs/screenshots/prediction.png)

The leaf above was predicted Anthracnose at 92.2% (Healthy second
at 5.9%).

## Results

On the val set (600 images, never trained on) the current model
(the fine-tuned ResNet18 from step 8) gets 584/600 = 97.3%.
Per class recall: Anthracnose 114/120 = 95.0%, Bacterial Canker
120/120 = 100%, Die Back 117/120 = 97.5%, Gall Midge 113/120 =
94.2%, Healthy 120/120 = 100%.

![Confusion matrix on the val set](docs/screenshots/confusion_matrix.png)

Most mistakes are Gall Midge mixed up with Die Back (5) or
Anthracnose (2), and Anthracnose mixed up with Gall Midge (4).

Real photos are still harder: 3 out of 4 on the held-out web photos
and 3 out of 8 on the second held-out set (6 out of 12 together).
Bacterial Canker from the web is still called Anthracnose, and the
model now over-calls Bacterial Canker on real photos. So the val
number looks good, but do not trust it on any random photo from an
orchard yet.

## How to deploy

Two ways, both start from this repo:

**Docker**

```bash
docker build -t mango-leaf .
docker run -p 5000:5000 mango-leaf
```

**Streamlit Community Cloud (free, best for this app)**

The same model with a Streamlit front end lives in
`streamlit_app.py` (same prediction code, just a different UI).
Deploy it from the Streamlit Cloud dashboard: pick this repo, set
the main file to `streamlit_app.py`. Free plan gives 1 GB RAM,
which is more than Render's 512 MB, so the PyTorch model loads
without trouble. Run it locally first with
`streamlit run streamlit_app.py`.

**Render (free web service)**

Connect the repo in the Render dashboard (or use `render.yaml` in this
repo) and it builds and starts the app with gunicorn. It reads the
`PORT` env var by itself.

**One thing to know: the weights file.** The model the app uses is
(`model/mango_resnet_v2.pth`, 45 MB) — the ResNet18 from step 7,
fine-tuned in step 8 (see below). It is committed in this repo, so
a fresh deploy from GitHub has the model and predictions work
straight away. The Colab weights (`model/mango_resnet_colab.pth`)
and the old small-CNN weights (`model/mango_cnn.pth`) are still in
the repo as backups, and so is my own interrupted CPU training run
(`model/mango_resnet.pth`, best 93.5% val). The fine-tune used the
same plain 0-1 preprocessing as the Colab run, so the prediction
code did not need to change. Anyone can also rebuild the transfer
model by running `model/train_transfer.py` on the real data — but
read the note in that file first: it normalises inputs and the
Colab weights did not, so the prediction code has to match
whichever weights you use.

The app itself is deploy-ready: it reads the port from the `PORT` env
var (default 5000), listens on 0.0.0.0, runs under gunicorn, and debug
mode is off unless `FLASK_DEBUG=1` is set.

## Step 3: split, augmentation and per-class evaluation

Step 3 added the missing pieces around training, but it is still on the
sample data only, because the real MLDID download is blocked from this
machine (see the Dataset section above).

- `scripts/split_data.py` splits a dataset into train and val, 80/20
  per class, with a fixed seed so the split is the same every time.
- Training now has a bit of augmentation: random horizontal flip and
  small rotations, only on the training images, never on val.
- `model/train.py` takes a `--val` folder now, so it can train on
  `data/train` and score on `data/val` instead of splitting at random
  inside the script.
- `scripts/evaluate.py` prints overall accuracy plus recall per class
  and which classes get mixed up with each other.

Results on the sample set (5 epochs, 100 train / 20 val images): overall
accuracy 9/20 = 45%. Per class: Anthracnose 4/4, Bacterial Canker 1/4,
Die Back 4/4, Gall Midge 0/4, Healthy 0/4. These numbers mean nothing
for real leaves — the sample images are synthetic, and 5 epochs on 100
images is barely training. They only prove the pipeline runs end to end.
The per-class table is the point: when the real data is here, this is
how I will see whether Anthracnose is still the weak class.

## Step 4: trained on the real MLDID data

- Downloaded the real MLDID v1 data: 3,000 images, 600 per class,
  all 512x512 JPGs. Split it with `scripts/split_data.py` into 2,400
  train / 600 val (480 train, 120 val per class, fixed seed 42).
- Trained the same MangoCNN for 30 epochs, like the assignment
  (Adam lr 0.001, 64x64, flip + small rotation on train only).
  It took about 16 minutes on CPU.
- The weights are saved to `model/mango_cnn.pth` and the web app now
  loads them. If the weights are missing, the app says so instead of
  crashing — you have to train first.
- Results on the val set (600 images): overall 529/600 = 88.2%.
  Per class recall: Anthracnose 105/120 = 87.5%, Bacterial Canker
  108/120 = 90.0%, Die Back 117/120 = 97.5%, Gall Midge 89/120 =
  74.2%, Healthy 110/120 = 91.7%.
- Anthracnose is much better this time (87.5% vs 64.2% in the first
  step 4 run). Gall Midge is now the weak class at 74.2% — most of
  its mistakes went to Anthracnose (22). The two classes look alike
  on the leaves, so that is the pair to watch.
- Val accuracy jumped around a bit during training (58.3% up to
  88.2%). The best was 88.2% at epoch 29, and the final epoch was
  88.0%.
- Step 4 fix: `model/train.py` now keeps the best weights instead
  of the last epoch's. Every time val accuracy beats the previous
  best, it saves the weights and prints "new best val acc ...".
  The best epoch and its val accuracy are written to
  `model/best_epoch.txt` (epoch 29, 0.882 this time). The first
  step 4 run saved the last epoch (83.5%) while the best was 86.0%,
  so this fix was worth about 5 points.
- Tested the web app with real val photos: an Anthracnose leaf was
  predicted Anthracnose at 95.2% confidence, and a healthy leaf was
  predicted Healthy. The no-file and wrong-file-type errors still
  work too.

## Step 7: transfer learning, so it works on real photos too

The old model looked good on paper (88.2% on the dataset val set)
but failed on real photos from the web: I tested it on 4 photos from
the internet (not from the dataset) and it only got 1 right — an
Anthracnose leaf was called Healthy with 100% confidence. The
dataset photos all look alike (one leaf, plain background), so the
model never learned what a leaf looks like in a real orchard photo.

What changed:

- The model is now a pretrained ResNet18 (see `model/transfer.py`)
  instead of the small CNN from the assignment. It already knows
  shapes and textures from ImageNet, so it only had to learn our 5
  leaf classes. The old MangoCNN is still in `model/model.py` and its
  weights in `model/mango_cnn.pth` for reference.
- Training ran on Colab (GPU), not my laptop. The weights the app
  uses are `model/mango_resnet_colab.pth`.
- I also collected 17 real leaf photos from the web (university and
  plant pathology pages — see `data/web/SOURCES.md` for every photo's
  source page) and mixed them into training, repeated so the model
  sees each one many ways. They never go into val.
- Augmentation is stronger now: random crops, flips, rotation and
  colour changes, so the model stops leaning on the dataset's
  plain-background look.

Results, honestly:

- Val set (600 images): overall 573/600 = 95.5% (was 88.2%).
  Per class recall: Anthracnose 111/120 = 92.5%, Bacterial Canker
  118/120 = 98.3%, Die Back 119/120 = 99.2%, Gall Midge 105/120 =
  87.5%, Healthy 120/120 = 100%. Gall Midge is still the weak class.
- Real web photos (the same 4 as before, never used for training):
  now 2 out of 4 right (was 1 out of 4). Anthracnose was called
  Anthracnose at 95.4% and Healthy at 100%. But Bacterial Canker was
  called Anthracnose at 80.9% and Die Back was called Anthracnose at
  90.9% — both wrong, both confused with Anthracnose. So it is
  better, but still not good on real photos. More varied real photos
  in training is the next thing to try.
- I also trained a ResNet18 on my own CPU (same setup, stopped at
  epoch 10 of 30 when the Colab weights arrived). It got 93.5% on val
  and the same 2 out of 4 on the web photos, so I kept the Colab
  weights — better val score and more confident on the right answers.
  Its weights are saved as `model/mango_resnet.pth` as a backup.
- One gotcha that cost me an hour: the Colab run trained on plain
  0-1 pixels with no ImageNet normalisation. When I first evaluated
  those weights with normalised inputs, val accuracy was only 55.5%
  and almost everything was called Healthy. With plain inputs it is
  95.5%. Preprocessing has to match training exactly, or the numbers
  mean nothing. `model/predict.py` now uses plain 0-1 preprocessing
  to match the Colab weights.
- Tested the web app again with the new model: a real val
  Anthracnose leaf was predicted Anthracnose at 81.2%, and a web
  Anthracnose photo at 95.4%. Flask home page 200, Streamlit page
  200.

## Step 8: fine-tuned for real photos

Step 7 got the web test from 1/4 to 2/4, but Bacterial Canker and
Die Back photos from the web were still called Anthracnose. So this
step added more real photos and fine-tuned the Colab model on them.

What changed:

- I collected 14 more real leaf photos from the web (31 in total
  now — see `data/web/SOURCES.md` for every photo's source page).
  Most of them are Bacterial Canker (4 new, 6 in total now) and Die
  Back (5 new, 7 in total now), the two classes that kept failing.
  Every photo was looked at to check it matches its label, and I
  left out the ones I could not verify — fruit photos (this is a
  leaf classifier), community questions with no confirmed diagnosis,
  and one photo that turned out to be the same as a test photo.
- 8 of the new photos are kept out of training as a second
  real-photo test set (2 each for Bacterial Canker, Die Back, Gall
  Midge and Healthy — see the held-out list in
  `data/web/SOURCES.md`). Anthracnose has no new photos, so it has
  none held out here. The first test set is still the same 4 web
  photos as before.
- Fine-tuning (`model/fine_tune.py`) starts from the Colab weights
  and trains 12 epochs at a low learning rate (0.0002) on the MLDID
  training split plus the web photos (training ones only, repeated
  20x with strong augmentation). Same plain 0-1 preprocessing as
  the Colab run, so the weights still work with `model/predict.py`.
  Best epoch was 9. It took about 21 minutes on CPU.

Results, honestly:

- Val set (600 images): overall 584/600 = 97.3% (was 95.5%).
  Per class recall: Anthracnose 114/120 = 95.0%, Bacterial Canker
  120/120 = 100%, Die Back 117/120 = 97.5%, Gall Midge 113/120 =
  94.2%, Healthy 120/120 = 100%. Gall Midge is much better now
  (was 87.5%) and is no longer the weak class. Die Back slipped a
  little (was 99.2%).
- The same 4 web photos as before: now 3 out of 4 right (was 2
  out of 4). Die Back is now called Die Back at 75.7% — that one
  is fixed. But Bacterial Canker is still called Anthracnose at
  94.1%. Anthracnose (97.0%) and Healthy (99.2%) are still right.
- The new held-out set (8 photos, never trained on): now 3 out of
  8 right (the Colab model only got 1 out of 8). Both Bacterial
  Canker photos are right now (63.6% and 99.8%), and one Healthy
  photo is right (87.6%). But both Die Back photos are still wrong
  (called Bacterial Canker), both Gall Midge photos are wrong, and
  one Healthy photo is wrong (called Bacterial Canker at 64.1%).
  The model now over-calls Bacterial Canker on real photos — 4 of
  the 5 wrong answers on this set are Bacterial Canker. So it is
  better, but real photos are still hard: 6 out of 12 right across
  both real-photo sets, up from 3 out of 12.
- The app now uses the fine-tuned weights
  (`model/mango_resnet_v2.pth`). Flask home page 200, a real val
  Anthracnose leaf predicted Anthracnose at 92.2%, Streamlit page
  200, and a web Die Back photo predicted Die Back at 75.7%.

## Step 10: nicer demo page

The live demo worked but looked very plain, so this step redesigns
the Streamlit page: a solid green header with the main facts as
small badges, white cards for the upload and the result, a big
verdict with the confidence, and animated bars for all five classes
instead of a plain list with progress bars.

It is also more dynamic now. There is no Predict button anymore —
upload a leaf photo and the result appears on its own. There are
also two sample leaves (diseased and healthy) in `samples/`, so
visitors can try the demo without having a mango leaf photo ready.
They are ordinary web photos from my held-out test set, shrunk
copies so the repo stays small — not dataset images, and the model
was not trained on them.

Honest limits: it is still Streamlit underneath, so the upload box
keeps Streamlit's own look, and on a phone the sample buttons stack
full-width instead of sitting in a row.

Checked before committing: page loads, diseased sample →
Anthracnose 96.7%, healthy sample → Healthy 99.2%, and the Flask
app still runs as before.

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
- Augmentation belongs only on the training set. If you also augment val,
  the val score stops meaning anything. I had to keep two copies of the
  data with different transforms to get that right.
- A random split inside the training script is hard to reuse. Splitting
  once into real train/val folders is simpler, and then training,
  evaluation and the web app all point at the same folders.
- Val accuracy going up and down between epochs is normal. One epoch's
  number is not the model, you have to look at the whole run.
- A high val score does not mean the model works on real photos. My
  model got 88.2% on the dataset but only 1 out of 4 on web photos,
  because the dataset photos all look alike. Test on photos from
  outside the dataset, or the number lies to you.
- Preprocessing has to match training exactly. The Colab weights
  scored 55.5% with normalised inputs and 95.5% with plain ones —
  same weights, same photos, only the preprocessing changed.
- Transfer learning beats training a small CNN from scratch when
  you do not have much data. A pretrained ResNet18 got 95.5% on val
  where the small CNN got 88.2%, and it did better on real photos
  too.
- Saving the last weights instead of the best ones can cost a couple of
  percent. I fixed that by keeping the best weights during training —
  it was worth about 5 points (83.5% to 88.2%).
- Real data changes everything. The same model that got 45% on the
  synthetic sample set got 88.2% on real leaves, with the same setup.
- The same training run can give different per-class numbers each
  time (Anthracnose went from 64.2% to 87.5% between two runs), so
  one run's numbers are not the final word.

## TODO

- [x] Download the real MLDID data and train 30 epochs, then check
  accuracy per class — done in step 4 (88.2% overall, Gall Midge
  weakest at 74.2% after the best-weights fix)
- [x] Save the best weights during training instead of the last ones
  — fixed, best epoch 29 at 88.2% val accuracy
- [ ] Try a bigger image size
- [ ] Look at why Anthracnose is hard and whether more data helps
- [x] Get the live demo URL — live at
  https://mango-leaf-disease-arafat.streamlit.app/ (Streamlit
  Community Cloud, free plan)
- [ ] Get more varied real leaf photos for training — step 7 got the
  web test from 1/4 to 2/4, but Bacterial Canker and Die Back photos
  from the web are still called Anthracnose. Step 8 added 14 more
  (31 web photos now) and fine-tuned on them: web test 3/4, new
  held-out set 3/8 — better, but Bacterial Canker is still wrong on
  the web test photo and the model now over-calls Bacterial Canker
  on real photos

## Real-world testing (Dec 2026)

I ran three improvement rounds (224px input, combined datasets,
field-photo training) plus crop-based inference. Dataset validation
reached 98.78%, but on 23 real online field photos the model got
only 6/23 (26%); best crop strategy 7/23. Dataset photos are mostly
single detached leaves, field photos are clusters with complex
backgrounds — domain shift. Full diary: [EXPERIMENTS.md](EXPERIMENTS.md).
This is a learning prototype, not a reliable diagnosis tool.

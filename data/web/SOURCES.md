# Web photos for training (Step 7)

These are real mango-leaf photos from the web, added in step 7 so the
model sees more than just the MLDID dataset style (plain background,
one leaf, same camera). Each photo's disease label comes from the page
it was taken from — I only kept photos where the page says what the
disease is. None of these are from the MLDID dataset, and none of them
are the 4 held-out test photos in `~/workspace/your_files/
test-leaf-photos/` (those are never used for training).

Counts: Anthracnose 6, Bacterial_Canker 2, Die_Back 2, Gall_Midge 4,
Healthy 3 — 17 photos in total. That is not a lot, so in training
they are repeated (see `model/train_transfer.py`), each time with
different augmentation, so the model sees each one many ways.

## Step 8 additions (14 more photos)

Step 8 added 14 more real photos, mostly for the two failing classes
(Bacterial Canker and Die Back — the Colab model called both of them
Anthracnose on the web test). Same rule as step 7: label only from the
source page, and every photo was looked at to check it matches its
label. Photos that were checked and rejected: fruit photos (the
classifier is for leaves, not fruit), community-question photos with
no confirmed diagnosis, and the Mangopedia dieback thumbnail (it
turned out to be the same photo as the held-out Die Back test photo).

Counts after step 8: Anthracnose 6, Bacterial_Canker 6, Die_Back 7,
Gall_Midge 6, Healthy 6 — 31 photos in total.

### Bacterial_Canker (4 new)

- `b5_vietnamlight.jpg` — https://vietnamlight.com.vn/benh-dom-den-tren-xoai/ (Vietnam Light, bacterial black spot article; page says the spots are caused by Xanthomonas bacteria, not anthracnose; photo is the leaf-symptoms image on that page)
- `b6_plantix.jpg` — https://plantix.net/en/library/plant-diseases/300013/bacterial-black-spot-of-mango/ (Plantix disease library, bacterial black spot main photo — leaf with angular dark spots and yellow halos)
- `b7_commons63931.jpg` — https://commons.wikimedia.org/wiki/File:Bacterial_black_spot_of_mango_caused_by_Xanthomonas_citri_pv._mangiferae_indicae_(35525563931).jpg (Wikimedia Commons, Scot Nelson photo, CC — leaf with black spots)
- `b8_commons65381.jpg` — https://commons.wikimedia.org/wiki/File:Bacterial_black_spot_of_mango_caused_by_Xanthomonas_citri_pv._mangiferae_indicae_(35525565381).jpg (Wikimedia Commons, Scot Nelson photo, CC — leaf with dark spots and yellow halos)

### Die_Back (5 new)

- `d2_biolasiodiplodia.png` — https://biologicalslatam.com/el-camino-para-frenar-los-hongos-de-la-madera-en-diferentes-cultivos-esta-en-el-manejo-integral/?et_blog (Biologicals Latam, Lasiodiplodia symptoms on mango — whole tree with dead brown canopy)
- `d4_preprints_a.jpg`, `d5_preprints_b.jpg` — https://www.preprints.org/manuscript/202405.2002/v1 (Preprints.org, mango dieback paper, Figure 1 panels (a) and (b) cropped out — branch with dead brown leaves, and dead curled leaves on a blackened stem)
- `d6_mdpi_b.jpg`, `d7_mdpi_d.jpg` — https://www.mdpi.com/2309-608X/8/11/1203 (Journal of Fungi 2022, mango dieback/gummosis, Figure 1 panels (B) and (D) cropped out — twig tip with wilted brown leaves, and a leaf with a grey-black marginal lesion)

### Gall_Midge (2 new)

- `g5_greenlife.jpg` — https://www.greenlife.co.ke/mango-gall-midge-and-all-you-need-to-know/ (Greenlife, mango gall midge article — leaves covered in small dark round galls)
- `g6_infonet.jpg` — https://rachel.worldpossible.org/mods/en-infonet/export/default$ct$124$crops.html (infonet-biovision mango page, "Mango gall fly" photo — leaf covered in small raised galls)

### Healthy (3 new)

- `h4_onlymyhealth.jpg` — https://www.onlymyhealth.com/english/amp-stories/healthy-diet/what-are-the-medical-uses-of-mango-leaves-ws-21087 (OnlyMyHealth, mango leaves article — healthy green mango leaves in an orchard, no disease visible)
- `h5_tomathouse.jpg` — https://tem.tomathouse.com/mango/index.html (TomatHouse mango page — healthy mango tree)
- `h6_vecteezy.jpg` — https://www.vecteezy.com/free-photos/mango-garden (Vecteezy, mango orchard photo — healthy green trees)

## Held-out real-photo test set (Step 8)

Two photos per class from the NEW step 8 photos are kept OUT of
training, as a second real-photo benchmark (the first one is the 4
photos in `~/workspace/your_files/test-leaf-photos/`). The fine-tune
script reads this list from `data/web/heldout.txt` and skips these
files. Anthracnose has no new photos, so it has no held-out photos
here.

- Bacterial_Canker: `b6_plantix.jpg`, `b8_commons65381.jpg`
- Die_Back: `d5_preprints_b.jpg`, `d7_mdpi_d.jpg`
- Gall_Midge: `g5_greenlife.jpg`, `g6_infonet.jpg`
- Healthy: `h4_onlymyhealth.jpg`, `h6_vecteezy.jpg`
- Anthracnose: none (no new photos in step 8)

## Anthracnose

- `a1_multiplex.jpg` — https://www.multiplexgroup.com/balancing-carbon-and-nitrogen (Multiplex Group, mango anthracnose thumbnail)
- `a2_growit.jpg` — https://growit.wiki/how-to-grow-mango-fruit-easy/ (Grow IT, diseased mango leaf photo)
- `a3_greenlife.jpg` — https://www.greenlife.co.ke/mango-anthracnose/ (Greenlife, mango anthracnose article)
- `a4_housedigest.webp` — https://www.housedigest.com/1545479/causes-mango-tree-turning-black-spotting-anthracnose-disease/ (House Digest, anthracnose infection photo)
- `a5_huerto.jpg` — https://huerto-en-casa.com/antracnosis-en-mango/ (Huerto en Casa, antracnosis en mango)
- `a6_blogger.jpg` — https://www.plantsdiseases.com/p/diseases-of-mango.html (Plants Diseases, mango anthracnose photo)

## Bacterial_Canker

- `b1_flickr.jpg` — https://rainyweathers.com/the-epidemiological-cycle-of-mango-bacterial-black-spot-mbbs-dotted- (Rainy Weathers, mango bacterial black spot leaf photo; bacterial black spot is the same disease as bacterial canker)
- `b4_flickr.jpg` — https://picmasa.com/explore/bacterial-black-spot (Picmasa, bacterial black spot collection)

Note: two more bacterial canker photos I tried (Universidad Nacional
de Asuncion canker page, plantdiseases.org) would not download from
this machine (server errors), so this class only has 2 web photos.

## Die_Back

- `d1_mangoes_au.jpg` — https://www.industry.mangoes.net.au/resources/resources-library/mttd/ (Australian Mango Industry Association, mango twig tip dieback photo)
- `d3_mangopedia.png` — https://mangopedia.org/mango-dieback-disease-history-causes-prevention/ (Mangopedia, mango dieback symptoms branch photo)

## Gall_Midge

- `g1_qld.jpg`, `g2_qld.jpg`, `g3_qld.jpg`, `g4_qld.jpg` — https://www.business.qld.gov.au/industries/farms-fishing-forestry/agriculture/biosecurity/plants/priority-pest-disease/mango-leaf-gall-midge (Business Queensland, mango leaf gall midge page, photos 1-4: young leaf infested, galls of different ages, mature galls upper and lower leaf surface)

## Healthy

- `h1_vecteezy.png` — https://www.vecteezy.com/free-png/mango-tree (Vecteezy, fresh green mango leaf)
- `h2_vecteezy.jpg` — https://www.vecteezy.com/free-photos/g-leaf (Vecteezy, one mango leaf on white background)
- `h3_myloview.jpg` — https://img.myloview.se/affischer/mango-green-leaf-isolated-on-white-background-700-162928628.jpg (Myloview, mango green leaf isolated on white background)

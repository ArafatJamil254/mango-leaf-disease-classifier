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

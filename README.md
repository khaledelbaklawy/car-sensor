# Car Sensor

Photo of a car in, make and model out.

```
python3 inference.py --image car.jpg
car.jpg
  -> BMW Z4 Convertible   80.4%
     also: Audi 4.6%
     also: Chevrolet 1.8%
```

One network, fine-tuned end to end on 16,582 car photos. It reports the make,
the model, the confidence, and the next two candidates. Below a calibrated
confidence it says "unknown make" instead of guessing.

Built for the Veyron / caronline car-rental app. Not wired into the app yet.

---

## Measured accuracy (held-out photos, never used for training)

Evaluation: the official Stanford Cars test split plus held-out photos of the
five extra makes, **8,121 photos**, none used in training or in any decision.

| Measurement | Result |
| --- | --- |
| Make, top-1 | **72.5%** |
| Make, top-3 | **87.0%** |
| Model, top-1 | **60.8%** |
| Model, top-3 | **78.5%** |

Split by where the photos come from:

| Source | Photos | Make top-1 | Model top-1 |
| --- | --- | --- | --- |
| Stanford Cars test split | 8,017 | 72.4% | 60.5% |
| The five extra makes (Wikimedia Commons) | 104 | 79.8% | 79.8% |

The Commons figure is optimistic: those photos come from the same source as
their training photos and there are only 11-32 test photos per make. Read it as
"the new makes work", not as a precise number.

### Per make (recall = share of that make's photos returned as the right make)

The 14 makes that matter for the Egyptian market:

| Make | Test photos | Recall | Source |
| --- | --- | --- | --- |
| Kia | 20 | 0.95 | Commons |
| Chery | 11 | 0.91 | Commons |
| MG | 27 | 0.85 | Commons |
| Audi | 580 | 0.82 | Stanford |
| Chevrolet | 894 | 0.79 | Stanford |
| FIAT | 60 | 0.77 | Stanford |
| BMW | 524 | 0.76 | Stanford |
| Skoda | 14 | 0.71 | Commons |
| Mercedes-Benz | 257 | 0.74 | Stanford |
| Hyundai | 409 | 0.69 | Stanford |
| Toyota | 164 | 0.67 | Stanford |
| Renault | 32 | 0.66 | Commons |
| Nissan | 170 | 0.64 | Stanford |
| Volkswagen | 131 | 0.60 | Stanford |

Weakest makes overall: Eagle 0.33, Porsche 0.42, Fisker 0.44, Daewoo 0.44,
Jaguar 0.46, Mazda 0.47. Full table in `ft_report.json`.

## Coverage: 54 makes

Stanford Cars contributes 49 makes with real photos (AM General, Acura, Aston
Martin, Audi, BMW, Bentley, Bugatti, Buick, Cadillac, Chevrolet, Chrysler,
Daewoo, Dodge, Eagle, FIAT, Ferrari, Fisker, Ford, GMC, Geo, HUMMER, Honda,
Hyundai, Infiniti, Isuzu, Jaguar, Jeep, Lamborghini, Land Rover, Lincoln, MINI,
Maybach, Mazda, McLaren, Mercedes-Benz, Mitsubishi, Nissan, Plymouth, Porsche,
Ram, Rolls-Royce, Scion, Spyker, Suzuki, Tesla, Toyota, Volkswagen, Volvo,
smart). Five more were added from Wikimedia Commons because Egypt is full of
them and Stanford has none: **Kia (110 photos), Renault (95), MG (85), Chery
(60), Skoda (47)**.

The five extra makes are brand-only classes: the model can say "Kia", not "Kia
Sportage". Stanford's makes are model-level, so for those it names the model too.

Cost of adding them: about 1.5 points on the Stanford test split (make top-1
73.9% before, 72.4% after). Worth it for an Egyptian market.

## How it works

- **Backbone**: torchvision MobileNetV3-Small, ImageNet weights, the whole
  network fine-tuned (not frozen).
- **Labels**: 200 classes, e.g. "Mercedes-Benz C-Class Sedan 2012", plus one
  brand-only class per Commons make. The make is the class's make, and
  make-level confidence is the sum of that make's model probabilities, so one
  forward pass gives both answers.
- **Preprocessing**: full-frame resize (the whole photo squashed to 192x192), no
  centre crop. Training adds random resized crops and horizontal flips.
- **Training**: 12 epochs on Stanford, then 6 more warm-started epochs with the
  five extra makes. AdamW, cosine schedule, label smoothing 0.1, batch 32.
  80 images/second on one CPU core; about 30 minutes total.
- **Unknown-make gate**: the 10th percentile of validation make-confidence
  (0.244). Below that the answer is "unknown make".
- **Cost**: 7 MB model file, ~5 ms per photo on one CPU core (about 200 photos per second).

## Where it fails

- **Same-body, badge-engineered cars.** Biggest confusions: Dodge → Chevrolet
  (42 photos), GMC → Chevrolet (34), Chevrolet → Dodge (31), Ford → Chevrolet
  (25), BMW → Audi (22), Dodge → Ford (20).
- **Convertibles and rare shapes.** The one wrong demo photo is a Mercedes SL
  convertible returned as an Aston Martin V8 Vantage convertible at 34%, with
  Mercedes second at 22%. Two 1990s soft-tops.
- **Rear views and low light** are underrepresented in training (mostly press
  and street shots, front three-quarter). Expect worse there.
- **US-market photos for the Stanford makes.** European/Asian-spec versions,
  local assembly, and older model years common in Egypt are underrepresented.
  The five Commons makes are the opposite: real-world photos from many
  countries, but few of them.
- **Brands outside the 54** get forced into a known make. Only about 10% of
  validation photos fall below the unknown threshold, so an unlisted brand will
  often come back as something plausible.
- **One car, filling the frame.** No detection step: several cars in one photo,
  or a close-up of a badge, is not handled.

## Rebuild from scratch

```bash
python3 prepare_data.py             # Stanford parquet -> images/ + manifest.csv (~2 GB, ~90 s)
python3 fetch_commons.py Kia 110 commons/Kia "Kia car|Kia sedan|Kia SUV"   # extra makes
python3 build_commons_manifest.py   # -> manifest_all.csv
python3 finetune.py --manifest manifest.csv --backbone mobilenet_v3_small --size 192 \
        --epochs 12 --budget 90     # re-run until it prints FINAL; it resumes where it stopped
python3 finetune.py --manifest manifest_all.csv --backbone mobilenet_v3_small --size 192 \
        --epochs 6 --lr 3e-4 --tag v2 \
        --init-from work/ft_mobilenet_v3_small_192_model.pt
python3 evaluate.py --ckpt work/ft_v2.pt --manifest manifest_all.csv --out work/ft_report_v2.json
python3 export_model.py --ckpt work/ft_v2.pt --manifest manifest_all.csv \
        --report work/ft_report_v2.json --out work/car_model.pt
```

`finetune.py` stops itself every `--budget` seconds and checkpoints, so it
survives being interrupted. On a GPU the same scripts train in a couple of
minutes per epoch at 224 px, worth 3-5 points over the CPU settings.

## Calling it

```bash
python3 inference.py --image car.jpg
python3 inference.py --image a.jpg b.jpg --topk 3 --json
python3 inference.py --image car.jpg --save-annotated out.png
```

Needs `torch` and `torchvision` only. `car_model.pt` is the whole model:
weights, the 200 class names, the class-to-make map, the input size and the
threshold.

## Server API or on-device?

**Server API for now**: 7 MB model, ~5 ms per photo on one CPU core, and a fix
is a deploy instead of a Play Store release.

**On-device is realistic with this model size** (7 MB, MobileNetV3-Small): export
to TFLite and run it in the app for offline use. That is an export-and-measure
job, not a new training run, but measure it on real phones before trusting it.

## Demo files

`demo/` holds six held-out photos with the model's own output printed on them.
Five are right, one is wrong, nothing cherry-picked: the list of brands was
fixed before training.

| Photo (true label) | Model said | Correct |
| --- | --- | --- |
| BMW Z4 Convertible | BMW Z4 Convertible 80% | yes |
| Toyota Corolla Sedan | Toyota Corolla Sedan 88% | yes |
| Hyundai Sonata Hybrid | Hyundai Sonata Hybrid 65% | yes |
| Volkswagen Beetle Hatchback | Volkswagen Beetle Hatchback 91% | yes |
| FIAT 500 Convertible | FIAT 500 Convertible 99% | yes |
| Mercedes-Benz SL convertible | Aston Martin V8 Vantage Convertible 34% | no |

## Data and licence

Stanford Cars (Krause et al. 2013), downloaded from the public HuggingFace
mirror `tanganke/stanford_cars`; the original Stanford link is dead.
Non-commercial research use.

The five extra makes come from Wikimedia Commons, downloaded with
`fetch_commons.py`. Each photo's author and licence are recorded in
`commons/<make>/meta.json`; most are CC BY-SA, so check attribution before
shipping this commercially.

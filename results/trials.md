# Stage 4 trials

Written by `kanaformer.train.trials`. Every model trained on the same graphics card (RTX 4060
Laptop, 8 GB), but the card was held back during round 1 (t1): compare trials of one round
with each other. Web loss is the average surprise per character at text from web sites never
trained on (lower is better); the rest is the percent of first answers with every word right.

| trial | what it asks | size | hours | card, TFLOP/s | examples seen | web loss | web pieces | dev | everyday | heldout |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| t1-base | The starting point: encoder 5 layers, decoder 2 | 26.6M | 1.25 | 10 | 3.7M | 0.077 | 83.5 | 90.8 | 92.0 | 91.2 |
| t1-prefix | One stack of 8 layers instead of an encoder and a decoder | 27.7M | 1.25 | 10 | 2.5M | 0.080 | 82.0 | 90.8 | 91.9 | 90.6 |
| t1-deeper-decoder | Encoder 4 layers, decoder 3 | 27.7M | 1.25 | 10 | 3.6M | 0.077 | 83.2 | 90.5 | 91.6 | 91.3 |
| t1-web-only | No Tatoeba or Claude sentences | 26.6M | 1.25 | 10 | 3.5M | 0.076 | 83.0 | 89.4 | 90.3 | 88.7 |
| t1-more-checked | 30% Tatoeba and Claude sentences | 26.6M | 1.25 | 10 | 4.2M | 0.080 | 82.3 | 92.5 | 93.0 | 92.3 |
| t1-large | Four times the size: encoder 9, decoder 3, width 832 | 111.9M | 1.25 | 10 | 0.8M | 0.102 | 77.8 | 87.7 | 85.7 | 87.4 |
| t2-small | The starting point for 4 hours at full speed | 26.6M | 4 | 25–26 | 24.0M | 0.059 | 87.5 | 95.0 | 95.7 | 94.3 |
| t2-large | The large model for 4 hours at full speed | 111.9M | 4 | 25 | 6.0M | 0.066 | 85.7 | 93.3 | 94.6 | 93.0 |
| t3-base | The starting point for 1 hour at full speed | 26.6M | 1 | 25 | 6.0M | 0.071 | 84.2 | 92.3 | 92.8 | 92.1 |
| t3-more-checked | 30% Tatoeba and Claude sentences | 26.6M | 1 | 26 | 6.8M | 0.073 | 84.5 | 93.4 | 93.6 | 93.1 |
| t3-checked-last | None of them at first, half of the last fifth | 26.6M | 1 | 25 | 6.1M | 0.074 | 84.5 | 92.8 | 93.3 | 92.6 |
| t3-rate-4e-3 | Twice the learning rate | 26.6M | 1 | 25 | 6.0M | 0.073 | 84.3 | 92.3 | 93.2 | 91.5 |
| t3-larger | Eight times the size: encoder 12, decoder 4, width 1024 | 223.2M | 1 | 25 | 0.8M | 0.102 | 78.0 | 87.7 | 86.5 | 87.7 |
| t2-larger | Eight times the size for 4 hours at full speed | 223.2M | 4 | 25 | 3.0M | 0.074 | 83.8 | 91.7 | 91.7 | 91.9 |

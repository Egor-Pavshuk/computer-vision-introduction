# Computer Vision Introduction

Implementations of several computer vision approaches to explore the architectures and performance.

---

## Installation

Clone the repository

```bash
git clone https://github.com/Egor-Pavshuk/computer-vision-introduction.git
cd computer-vision-introduction
```

Install dependencies

```bash
poetry install
```

## Run the project

Run the train mode:

```bash
poetry run python -m semantic_segmentation.main --train
```

Run the instance mode:

```bash
poetry run python -m semantic_segmentation.main --predict
```

## WANDB Authentication

To authenticate into Weights & Biases follow the next steps:
- Generate API KEY
- Place API KEY into .env file with **WANDB_API_KEY** name

Place the .env file by folowing path:
```text
computer-vision-introduction/.env
```

---
## Dataset

```text
https://www.tensorflow.org/datasets/catalog/oxford_iiit_pet
```

---

## License
This repository is intended for educational and research purposes.
# MACO

Official implementation of **Multi-modal Alignment and Contribution Optimization for Sequential Recommendation**. 

## Repository

```text
code/
  maco/          Training, evaluation, and Beauty reproduction
    logs/beauty/ Archived logs for the five reference runs
  preprocess/    Interaction preparation and modality encoding
dataset/
  Amazon_Beauty/
    data.csv
    seq_processed.pkl
    text_features.npy
    img_features_AE_128.npy
README.md
```

## Reproduce Beauty

Use a CUDA-capable NVIDIA GPU. The reference experiments used Linux, Python 3.9.19, PyTorch 2.2.2 with CUDA 12.1, and an RTX 3090. In a Python 3.9 environment, install the CUDA build of PyTorch and the training dependencies:

```sh
python -m pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r code/maco/requirements.txt
```

From the repository root, run all five seeds:

```sh
python code/maco/reproduce_beauty.py --gpu 0 --output-dir ../maco-beauty-results
```

For a single run (the default seed is 2027):

```sh
python code/maco/main.py --seed 2027 --gpu 0 --metrics-json ../beauty-2027.json
```

To require deterministic PyTorch operations on the same CUDA stack, add `--deterministic`:

```sh
python code/maco/main.py --seed 2026 --gpu 0 --deterministic
python code/maco/reproduce_beauty.py --gpu 0 --deterministic --output-dir ../maco-beauty-deterministic
```

The recorded Beauty configuration is the default in `code/maco/parse.py`.

| Seed | Recall@5 | Recall@10 | Recall@20 | NDCG@5 | NDCG@10 | NDCG@20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2023 | 0.0375 | 0.0622 | 0.0959 | 0.0239 | 0.0318 | 0.0403 |
| 2024 | 0.0348 | 0.0586 | 0.0925 | 0.0218 | 0.0294 | 0.0379 |
| 2025 | 0.0359 | 0.0581 | 0.0923 | 0.0227 | 0.0299 | 0.0385 |
| 2026 | 0.0377 | 0.0633 | 0.0942 | 0.0228 | 0.0311 | 0.0389 |
| 2027 | 0.0372 | 0.0615 | 0.0936 | 0.0235 | 0.0313 | 0.0393 |
| Mean | **0.0366** | **0.0607** | **0.0937** | **0.0229** | **0.0307** | **0.0390** |
| Sample SD | 0.0012 | 0.0023 | 0.0015 | 0.0008 | 0.0010 | 0.0009 |

The [five reference training logs](code/maco/logs/beauty/) are the archived runs used for paper table3.

## Optional preprocessing

The preprocessing scripts adapt the original Beauty preparation, T5 text encoder, ResNet-50 image encoder, and 128-dimensional image autoencoder to portable paths. This is optional and should use a **separate** output directory. Use your own authorized copies of the Amazon Beauty 5-core review and metadata files, item images (named by ASIN), and the T5-base checkpoint. 

```sh
python -m pip install torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r code/preprocess/requirements.txt

python code/preprocess/prepare_beauty.py \
  --reviews /path/to/reviews_Amazon_Beauty_5.json \
  --metadata /path/to/meta_Amazon_Beauty.json \
  --reference-order dataset/Amazon_Beauty/data.csv \
  --output-dir ../rebuilt/Amazon_Beauty

python code/preprocess/encode_text.py \
  --titles ../rebuilt/Amazon_Beauty/titles.csv \
  --model-dir /path/to/t5-base \
  --output-dir ../rebuilt/Amazon_Beauty

python code/preprocess/encode_images.py \
  --item-map ../rebuilt/Amazon_Beauty/i2id.json \
  --images-dir /path/to/beauty_images \
  --output-dir ../rebuilt/Amazon_Beauty
```


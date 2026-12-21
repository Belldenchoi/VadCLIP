# VadCLIP

This fork extends the [original VadCLIP implementation](https://github.com/nwpu-zxr/VadCLIP) with three groups of experiments on UCF-Crime. The baseline in [`src/`](src/) supports both UCF-Crime and XD-Violence.

**Original paper** — [VadCLIP: Adapting Vision-Language Models for Weakly Supervised Video Anomaly Detection](https://arxiv.org/abs/2308.11681), AAAI 2024.

> <a href="https://scholar.google.com.hk/citations?user=QkNqUH4AAAAJ" target="_blank">Peng Wu</a>, <a href="https://scholar.google.com/citations?user=ljzQLv4AAAAJ" target="_blank">Xuerong Zhou</a>, <a href="https://scholar.google.com.hk/citations?hl=zh-CN&user=1ZO7pHkAAAAJ" target="_blank">Guansong Pang</a>, <a href="https://paperswithcode.com/search?q=author%3ALingru+Zhou" target="_blank">Lingru Zhou</a>,  <a href="https://scholar.google.com/citations?user=BSGy3foAAAAJ" target="_blank">Qingsen Yan</a>, <a href="https://scholar.google.com.au/citations?user=aPLp7pAAAAAJ" target="_blank">Peng Wang</a>, <a href="https://teacher.nwpu.edu.cn/m/en/1999000059.html" target="_blank">Yanning Zhang</a>

## How VadCLIP works

During training, VadCLIP uses labels for whole videos to learn when an anomaly occurs. The LGT-Adapter combines local and global temporal information from precomputed CLIP features. The classifier (C) branch estimates how likely each time step is to contain an anomaly. The alignment (A) branch compares the video features with text prompts for each event class.

![VadCLIP architecture with the classification and vision-language alignment branches](data/framework.png)

## Experiments

| Directory | What changes | Example commands |
| --- | --- | --- |
| [`topk_variants`](experiments/topk_variants/) | Compares mean and weighted Top-K, multiple values of K, adaptive selection, temporal smoothing and contiguous segments. | [Temporal-A and margin experiments](experiments/topk_variants/tests/fixtures/kaggle_commands.txt) |
| [`cnn_l1_branch`](experiments/cnn_l1_branch/) | Adds a separate multiscale temporal CNN after the LGT-Adapter and tests L1 regularization. | [Training and evaluation](experiments/cnn_l1_branch/tests/fixtures/kaggle_commands.txt) |
| [`cnn_memory`](experiments/cnn_memory/) | Uses a gated residual connection to add temporal CNN features to the C branch. The A branch keeps the original video features. | [Gated fusion and matched baseline](experiments/cnn_memory/tests/fixtures/kaggle_commands.txt) |

The example commands use Kaggle paths. Adjust the input and output paths for your environment. The three directories also contain their own tests.

## Data and pretrained models

The original authors provide CLIP features and pretrained models for both datasets.

| Benchmark | CLIP[Baidu]    | CLIP | Model[Baidu]  | Model |
|--------|----------|-----------|-------------|------------|
| UCF-Crime   | [Code: 7yzp](https://pan.baidu.com/s/1OKRIxoLcxt-7RYxWpylgLQ) | [OneDrive](https://stuxidianeducn-my.sharepoint.com/:u:/g/personal/pengwu_stu_xidian_edu_cn/Ea86YOcp5z9KhRFDQm9a8zwBcGiGGg5BuBJtgmCVByazBQ?e=tqHLHt)     | [Code: kq5u](https://pan.baidu.com/s/1_9bTC99FklrZRnkmYMuJQw)         | [OneDrive](https://stuxidianeducn-my.sharepoint.com/:u:/g/personal/pengwu_stu_xidian_edu_cn/Eaz6sn40RmlFmjELcNHW1IkBV7C0U5OrOaHcuLFzH2S0-Q?e=x8wtVe)           |
| XD-Violence | [Code: v8tw](https://pan.baidu.com/s/1q8DiYHcPJtrBQiiJMI7aJw)| [OneDrive](https://stuxidianeducn-my.sharepoint.com/:f:/g/personal/pengwu_stu_xidian_edu_cn/Et5dWQZb2cBDs7zsrp90SrQBL_52vTRNYTdjQW6SMl0ZVA?e=foX4ph)      | [Code: apw6](https://pan.baidu.com/s/1O0uwVS3ZyDA1soWUv2VasQ) | [OneDrive](https://stuxidianeducn-my.sharepoint.com/:u:/g/personal/pengwu_stu_xidian_edu_cn/EYlNnn_xfVxBtQZuQgngrMsBHY-i8QHTVOs7PmryzQ2MyA?e=99nxnR)           |

Run the commands below from the repository root. The training scripts read precomputed `.npy` features. Update the `path` column of each CSV to match your feature directory, keeping the labels and row order intact.

| Dataset | Training list | Test list | Configuration |
| --- | --- | --- | --- |
| UCF-Crime | [`ucf_CLIP_rgb.csv`](list/ucf_CLIP_rgb.csv) | [`ucf_CLIP_rgbtest.csv`](list/ucf_CLIP_rgbtest.csv) | [`ucf_option.py`](src/ucf_option.py) |
| XD-Violence | [`xd_CLIP_rgb.csv`](list/xd_CLIP_rgb.csv) | [`xd_CLIP_rgbtest.csv`](list/xd_CLIP_rgbtest.csv) | [`xd_option.py`](src/xd_option.py) |

## Train and evaluate

Create a directory for model weights and checkpoints. Use a separate checkpoint path for each dataset.

```bash
python -c "from pathlib import Path; Path('outputs').mkdir(exist_ok=True)"
```

### UCF-Crime

```bash
python src/ucf_train.py --model-path outputs/model_ucf.pth --checkpoint-path outputs/checkpoint_ucf.pth
python src/ucf_test.py --model-path outputs/model_ucf.pth
```

### XD-Violence

```bash
python src/xd_train.py --model-path outputs/model_xd.pth --checkpoint-path outputs/checkpoint_xd.pth
python src/xd_test.py --model-path outputs/model_xd.pth
```

To evaluate an existing model, run the corresponding test command with `--model-path` pointing to its weights.

### UCF-Crime with weighted Top-K

```bash
python experiments/topk_variants/train_ucf.py --topk-pooling soft --model-path outputs/soft/model.pth --checkpoint-path outputs/soft/checkpoint.pth --log-path outputs/soft/train.log
```

See [the Top-K options](experiments/topk_variants/options.py) for the available pooling modes and temporal settings. Training logs, model outputs, notebooks and reports stay local.

## References

The original implementation builds on [XDVioDet](https://github.com/Roc-Ng/XDVioDet) and [DeepMIL](https://github.com/Roc-Ng/DeepMIL). See the [Apache 2.0 license](LICENSE) for terms of use.

## Citation

```bibtex
@inproceedings{wu2023vadclip,
  title={{VadCLIP}: Adapting Vision-Language Models for Weakly Supervised Video Anomaly Detection},
  author={Wu, Peng and Zhou, Xuerong and Pang, Guansong and Zhou, Lingru and Yan, Qingsen and Wang, Peng and Zhang, Yanning},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year={2024}
}

@article{wu2023open,
  title={Open-Vocabulary Video Anomaly Detection},
  author={Wu, Peng and Zhou, Xuerong and Pang, Guansong and Sun, Yujia and Liu, Jing and Wang, Peng and Zhang, Yanning},
  journal={arXiv preprint arXiv:2311.07042},
  year={2023}
}

```

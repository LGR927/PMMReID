# Multi-Modal Object Re-Identification under Partial Modality Missingness

Guorong Lin, Shunzhi Yang, Jiachen Luo, Zuoyong Li, Jianping Gou, Zhenhua Huang, and Björn W. Schuller

PMMReID trains on complete RGB, near-infrared (NIR), and thermal-infrared (TIR) observations and supports retrieval when individual samples have different modalities available. It compares modality-shared features for every query–gallery pair and uses modality-specific features when both samples have the corresponding modality.

## Installation

Run the commands from the repository root in an environment with an NVIDIA GPU and CUDA support. The paper experiments used a single NVIDIA A100. The setup below uses Python 3.8, PyTorch 1.13.1, and torchvision 0.14.1 with CUDA 11.7. [PyTorch installation reference](https://pytorch.org/get-started/previous-versions/#v1131)

```bash
conda create -n pmmreid python=3.8.12 -y
conda activate pmmreid
python -m pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
python -m pip install -r requirements.txt
```

Download the OpenAI CLIP ViT-B/16 checkpoint and save it as `weights/ViT-B-16.pt`. Both training and evaluation use this file to initialize the backbone. Set `MODEL.PRETRAIN_PATH_T` if your copy is elsewhere. [OpenAI CLIP](https://github.com/openai/CLIP) · [ViT-B/16 checkpoint](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt)

## Datasets

The supplied configurations look for the layouts below under `./datasets`. To use another location, set `DATASETS.ROOT_DIR` to the parent directory of the dataset folder. Keep the original splits and filenames. The loaders expect all three modalities on disk and apply missingness during evaluation.

| Dataset | Configuration | Layout relative to `DATASETS.ROOT_DIR` |
| --- | --- | --- |
| RGBNT201 | [Configuration](configs/RGBNT201/DeMo.yml) | `RGBNT201/{train_171,test}/{RGB,NI,TI}/*.jpg` |
| RGBNT100 | [Configuration](configs/RGBNT100/DeMo.yml) | `RGBNT100/rgbir/{bounding_box_train,query,bounding_box_test}/*.jpg` |
| MSVR310 | [Configuration](configs/MSVR310/DeMo.yml) | `MSVR310/{bounding_box_train,query3,bounding_box_test}/<vehicle_id>/{vis,ni,th}/<image>` |
| Market1501-MM | [Configuration](configs/Market1501-MM/DeMo.yml) | `Market1501-MM/{train,query,gallery}/{RGB,NI,TI}/*.jpg` |

RGBNT201 uses `test` as both query and gallery. RGBNT100 stores an aligned RGB–NIR–TIR triplet side by side in each JPEG. RGBNT201, MSVR310, and Market1501-MM use corresponding filenames across their modality folders.

For RGBNT201, RGBNT100, and MSVR310, see the benchmark download instructions. RGBNT100 uses access code `rjin`. The dataset authors also list the multispectral Market1501-MM release. [TOP-ReID dataset links](https://github.com/924973292/TOP-ReID#datasets) · [Market1501-MM dataset source](https://ziwang1121.github.io/publication.html)

## Training

Train on complete RGB, NIR, and TIR inputs. The examples use RGBNT201. Select the corresponding configuration to train on another benchmark.

```bash
python train_net.py --config_file configs/RGBNT201/DeMo.yml
```

Training writes checkpoints under `OUTPUT_DIR` and saves the best validation model as `OpenReIDbest.pth`. To use custom paths or select a GPU, put configuration overrides after the command options.

```bash
python train_net.py --config_file configs/RGBNT201/DeMo.yml \
  DATASETS.ROOT_DIR /path/to/datasets \
  MODEL.PRETRAIN_PATH_T /path/to/ViT-B-16.pt \
  MODEL.DEVICE_ID "'0'" \
  OUTPUT_DIR ./logs/my_rgbnt201_run
```

The manuscript specifies 40 training epochs. The supplied experiment configurations use 50 epochs. For an exact rerun, use the configuration and checkpoint selection recorded for the original experiment. To use the manuscript's training duration, append `SOLVER.MAX_EPOCHS 40` to the training command. The manuscript lists a backbone learning rate of `3.5e-4`. The supplied YAMLs set that value as the base learning rate, and the [optimizer](solver/make_optimizer.py) assigns `5e-6` to trainable CLIP visual backbone parameters outside adapters. `SOLVER.SEED` controls the training seed. Preserve the dataset enumeration order and `TEST.MISSING_SEED` when comparing per-sample missing masks against a prior run.

## Evaluation

Use a trained PMMReID checkpoint for the same dataset and model settings. The commands below use the checkpoint from the default RGBNT201 training run. Set `TEST.WEIGHT /path/to/checkpoint.pth` after the command options to evaluate a different checkpoint. The repository contains the implementation and configurations. Trained PMMReID weights and datasets are separate inputs.

### Complete modalities

```bash
python test_net.py --config_file configs/RGBNT201/DeMo.yml --protocol full
```

### Sample-level missingness

The paper evaluates 25%, 50%, and 75% affected samples in each partition. At each rate the code selects query and gallery samples independently using seeded masks. Each selected sample is assigned one of the six possible incomplete RGB, NIR, and TIR subsets, keeping at least one modality. The number of affected samples in each partition is rounded down. The log reports realized rates, mAP, and Rank-1, Rank-5, and Rank-10.

```bash
python test_net.py --config_file configs/RGBNT201/DeMo.yml \
  --query_missing_ratios 0.25 0.50 0.75 \
  --gallery_missing_ratios 0.25 0.50 0.75 \
  --protocol samplewise
```

`samplewise` is the default evaluation protocol. The sweep evaluates rates that occur in both argument lists. For a single rate, pass the same value to both options. `TEST.MISSING_SEED` defaults to `0`. The paper uses `TEST.MISSING_PATTERN random`, which samples from all six incomplete subsets. The `one` and `two` settings remove exactly one or two modalities per affected sample.

### Global and camera-level missingness

`global` applies each of the six incomplete modality subsets to all query and gallery samples in turn. `camera` assigns a fixed modality subset to each camera on RGBNT100 or MSVR310, following the camera-level experiment.

```bash
python test_net.py --config_file configs/RGBNT201/DeMo.yml --protocol global
python test_net.py --config_file configs/RGBNT100/DeMo.yml --protocol camera
```

## Results reported in the manuscript

Each entry gives mAP / Rank-1 in percent. The sample-level columns use equal affected-sample rates in query and gallery.

| Dataset | Complete | Sample-level 25% | Sample-level 50% | Sample-level 75% |
| --- | ---: | ---: | ---: | ---: |
| RGBNT201 | 87.7 / 90.9 | 68.7 / 79.5 | 50.0 / 68.2 | 34.6 / 58.6 |
| RGBNT100 | 89.8 / 99.1 | 72.8 / 86.9 | 61.7 / 85.1 | 52.9 / 83.4 |
| MSVR310 | 58.9 / 75.6 | 49.9 / 66.3 | 42.3 / 64.5 | 34.9 / 56.2 |
| Market1501-MM | 86.8 / 94.7 | 76.2 / 89.2 | 66.1 / 84.2 | 54.5 / 79.9 |

## Implementation

| Paper component | Code |
| --- | --- |
| Modality-Adaptive Semantic Disentanglement (MASD) | [MASD](modeling/masd.py) separates visual features into modality-shared and modality-specific representations. The checkpoint prefix `distan_head` keeps existing weights loadable. |
| Semantic-Guided Disentanglement Enhancement (SGDE) | [PMMReID](modeling/make_model.py) contains the conditional prompt learner and calls SGFE and SG-VIB from the forward path. |
| Semantic-Guided Feature Enhancement (SGFE) | [PMMReID.sgfe](modeling/make_model.py) uses text features to refine patch and global visual features. |
| Semantic-Guided Variational Information Bottleneck (SG-VIB) | The KL-based semantic compression term is in [the model](modeling/make_model.py). The text-prototype classification term for semantic preservation is in [the training loss](layers/make_loss.py). |
| Pair-adaptive similarity | [The evaluation metrics](utils/metrics.py) combine shared features with modality-specific features available in both samples. |

## Citation

```bibtex
@unpublished{lin_pmmreid,
  title  = {Multi-Modal Object Re-Identification under Partial Modality Missingness},
  author = {Lin, Guorong and Yang, Shunzhi and Luo, Jiachen and Li, Zuoyong
            and Gou, Jianping and Huang, Zhenhua and Schuller, Bj{\"o}rn W.},
  note   = {Manuscript}
}
```

## Acknowledgments

The implementation builds on DeMo and uses OpenAI CLIP. [DeMo](https://github.com/924973292/DeMo) · [CLIP](https://github.com/openai/CLIP)

The upstream code notice is included in the [license](LICENSE).

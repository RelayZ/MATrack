<h1 align="center">MATrack</h1>

<p align="center">
  <b>Visual Object Tracking with Mutual Affinity Aligned to Human Intuition</b>
  <br>
  <i>IEEE Transactions on Multimedia, 2024</i>
</p>

<p align="center">
  <a href="https://doi.org/10.1109/TMM.2024.3405654"><img src="https://img.shields.io/badge/Paper-IEEE%20TMM%202024-00629B.svg?logo=ieee&logoColor=white" alt="Paper"></a>
  <a href="https://doi.org/10.1109/TMM.2024.3405654"><img src="https://img.shields.io/badge/DOI-10.1109%2FTMM.2024.3405654-blue.svg" alt="DOI"></a>
</p>

<p align="center">
  <a href="#sparkles-highlights">Highlights</a> •
  <a href="#package-models">Models</a> •
  <a href="#hammer_and_wrench-installation">Installation</a> •
  <a href="#file_folder-data-preparation">Data</a> •
  <a href="#rocket-training">Training</a> •
  <a href="#bar_chart-evaluation">Evaluation</a> •
  <a href="#scroll-citation">Citation</a>
</p>

<p align="center">
  <img src="assets/framework.jpg" alt="MATrack framework" width="100%">
</p>

![-----------------------------------------------------](https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png)

## :sparkles: Highlights

MATrack (Mutual Affinity Tracker) strengthens the weak template information and reduces background clutter.

- **Mutual affinity** between multiple templates (static, dynamic and elastic) and the search region.
- **Coarse-to-fine localization head** that combines the benefits of corner-based and center-based prediction.

![-----------------------------------------------------](https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png)

## :package: Models

> [!NOTE]
> The trained checkpoints and training logs of MATrack are no longer available. The models can be retrained with the configs below.

| Model | Config | Training data |
|---|---|---|
| MATrack-256 | `vitb_256_mae_ce_32x4_ep300` | LaSOT, GOT-10k, COCO, TrackingNet |
| MATrack-320 | `vitb_320_mae_ce_32x4_ep300` | LaSOT, GOT-10k, COCO, TrackingNet |
| MATrack-256-GOT | `vitb_256_mae_ce_32x4_got10k_ep100` | GOT-10k |
| MATrack-320-GOT | `vitb_320_mae_ce_32x4_got10k_ep100` | GOT-10k |

The configs are in `experiments/ostrack/`. The code keeps the script name `ostrack` of the OSTrack codebase it is built on.

![-----------------------------------------------------](https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png)

## :hammer_and_wrench: Installation

```bash
conda env create -n matrack -f ostrack_cuda113_env.yaml
conda activate matrack
```

![-----------------------------------------------------](https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png)

## :file_folder: Data Preparation

Run the following command to set paths for this project:

```bash
python tracking/create_default_local_file.py --workspace_dir . --data_dir ./data --save_dir ./output
```

After running this command, you can also modify paths by editing these two files:

```
lib/train/admin/local.py       # paths about training
lib/test/evaluation/local.py   # paths about testing
```

Put the tracking datasets in `./data`.

<details>
<summary>Expected layout of <code>./data</code></summary>

```
${PROJECT_ROOT}
 -- data
     -- lasot
         |-- airplane
         |-- basketball
         |-- bear
         ...
     -- got10k
         |-- test
         |-- train
         |-- val
     -- coco
         |-- annotations
         |-- images
     -- trackingnet
         |-- TRAIN_0
         |-- TRAIN_1
         ...
         |-- TRAIN_11
         |-- TEST
```

</details>

![-----------------------------------------------------](https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png)

## :rocket: Training

Download the pre-trained [MAE ViT-Base weights](https://dl.fbaipublicfiles.com/mae/pretrain/mae_pretrain_vit_base.pth) and put it under `$PROJECT_ROOT$/pretrained_models`.

```bash
python tracking/train.py --script ostrack --config vitb_256_mae_ce_32x4_ep300 --save_dir ./output --mode multiple --nproc_per_node 2 --use_wandb 0
```

Replace `--config` with the desired model config from the [table above](#package-models). Set `--use_wandb 1` to record the training logs with [wandb](https://github.com/wandb/client).

![-----------------------------------------------------](https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png)

## :bar_chart: Evaluation

Put the trained checkpoint (e.g. `OSTrack_ep0300.pth.tar`) in `$PROJECT_ROOT$/output/checkpoints/train/ostrack/<config>/`, and change the corresponding values of `lib/test/evaluation/local.py` to the actual benchmark saving paths.

**LaSOT** or other off-line evaluated benchmarks (modify `--dataset` correspondingly):

```bash
python tracking/test.py ostrack vitb_256_mae_ce_32x4_ep300 --dataset lasot --threads 16 --num_gpus 2
python tracking/analysis_results.py # need to modify tracker configs and names
```

**GOT-10k test:**

```bash
python tracking/test.py ostrack vitb_256_mae_ce_32x4_got10k_ep100 --dataset got10k_test --threads 16 --num_gpus 2
python lib/test/utils/transform_got10k.py --tracker_name ostrack --cfg_name vitb_256_mae_ce_32x4_got10k_ep100
```

**TrackingNet:**

```bash
python tracking/test.py ostrack vitb_256_mae_ce_32x4_ep300 --dataset trackingnet --threads 16 --num_gpus 2
python lib/test/utils/transform_trackingnet.py --tracker_name ostrack --cfg_name vitb_256_mae_ce_32x4_ep300
```

<details>
<summary>Visualization or debug</summary>

[Visdom](https://github.com/fossasia/visdom) is used for visualization.

1. Alive visdom in the server by running `visdom`.
2. Simply set `--debug 1` during inference for visualization, e.g.:
   ```bash
   python tracking/test.py ostrack vitb_256_mae_ce_32x4_ep300 --dataset lasot --threads 1 --num_gpus 1 --debug 1
   ```
3. Open `http://localhost:8097` in your browser (remember to change the ip address and port according to the actual situation).

</details>

![-----------------------------------------------------](https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png)

## :stopwatch: FLOPs and Speed

> [!NOTE]
> The speeds reported in our paper were tested on a single RTX 3060 Ti GPU.

```bash
# Profiling vitb_256_mae_ce_32x4_ep300
python tracking/profile_model.py --script ostrack --config vitb_256_mae_ce_32x4_ep300
# Profiling vitb_320_mae_ce_32x4_ep300
python tracking/profile_model.py --script ostrack --config vitb_320_mae_ce_32x4_ep300
```

![-----------------------------------------------------](https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png)

## :pray: Acknowledgments

- This code is built on [OSTrack](https://github.com/botaoye/OSTrack).
- Thanks for the [STARK](https://github.com/researchmm/Stark) and [PyTracking](https://github.com/visionml/pytracking) library, which helps us to quickly implement our ideas.
- We use the implementation of the ViT from the [Timm](https://github.com/rwightman/pytorch-image-models) repo.

![-----------------------------------------------------](https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/rainbow.png)

## :scroll: Citation

If our work is useful for your research, please consider citing:

```bibtex
@article{zeng2024matrack,
  title   = {Visual Object Tracking with Mutual Affinity Aligned to Human Intuition},
  author  = {Zeng, Guotian and Zeng, Bi and Wei, Qingmao and Hu, Huiting and Zhang, Hong},
  journal = {IEEE Transactions on Multimedia},
  volume  = {26},
  pages   = {10055--10068},
  year    = {2024},
  doi     = {10.1109/TMM.2024.3405654}
}
```

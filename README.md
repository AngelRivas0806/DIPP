# SocialDIPP (Social Navigation for Mobile Robots with Differentiable Integrated Motion Prediction and Planning)
This repo is a fork of the original repo based in the following paper:

**Differentiable Integrated Motion Prediction and Planning with Learnable Cost Function for Autonomous Driving**
<br> [Zhiyu Huang](https://mczhi.github.io/), [Haochen Liu](https://scholar.google.com/citations?user=iizqKUsAAAAJ&hl=en), [Jingda Wu](https://wujingda.github.io/), [Chen Lv](https://scholar.google.com/citations?user=UKVs2CEAAAAJ&hl=en) 
<br> [AutoMan Research Lab, Nanyang Technological University](https://lvchen.wixsite.com/automan)
<br> **[[Paper]](https://ieeexplore.ieee.org/document/10154577/)**&nbsp;**[[arXiv]](https://arxiv.org/abs/2207.10422)**&nbsp;**[[Project Website]](https://mczhi.github.io/DIPP/)**

And it is adapted from the context of autonomous vehicles to that of a mobile robot among pedestrians.

## 1. Dataset

if you want to preprocess the data yourself, download both datasets; ETH-UCY and THOR-Magni (Scenario 3)
and use 3.1

LINK ------------------. 

However, we share a link to drive with the maps and dates already preprocessed.

https://drive.google.com/drive/folders/1Bf2ZwVq3aufS4Lj2NB7uTw7OBVZCp2r1?usp=sharing

In this case skip 3.1. You need to save the datesets in DIPP/DIPP_model and mapas in DIPP/


## 2. Installation
### 2.1 Install dependency
```bash
sudo apt-get install libsuitesparse-dev
```

### 2.2 Create conda env
```bash
conda env create -f environment.yml
conda activate DIPP
```

### 2.3 Install Theseus
Install the [Theseus library](https://github.com/facebookresearch/theseus), follow the guidelines.

## 3. Usage
We have implemented two models:

The first one: We used a determinisitc and multimodal architecture like the one used in the original DIPP.

The second one: A generative model that handles uncertainty better. 

Both implementations support training with different combinations for ablation studies. You can configure the flags according to your needs; by default, we use maps and the planning module.

You can download the pre-processed data and maps here. (skip section 3.1)

https://drive.google.com/drive/folders/179UR5_MXVMquEWQ-zCiE4911lrSoFGrB?usp=drive_link

### 3.1 Data Processing
Process the data in joint scenes without considering the robot, you can configure the flags
```shell
python process_eth_ucy.py \
  --datasets_dir datasets \
  --out_dir DIPP_model/data \
  --leave_out ucy-zara02 \
  --split \
  --k_neighbors 10 \
  --neighbor_radius 7.0

```
Posteriormente si quieres visualizar tus datos ejecuta: y agrega --show_obstacles si quieres visualizar mapa and add --hist to download a histogram plot. You can visualize train, val, or test sets. 

For example:
```shell
python vis.py --npz DIPP_model/data/eth-ucy/train/data.npz --random --ego_frame --rotate
```
### 3.2 DIPP_model train (Without planning)
If you want to use planning module use the flag --use_planning, in another case omit it.
If you want to use maps use the flag --use_map, in another case omit it.

And if you want to train with the predictorVAE use the flag -- predictor PredictorVAE.

 To use the standard predictor use the flag --predictor Predictor or simply omit it.
```shell
python DIPP_model/train.py \
  --name Exp1_noplan \
  --train_set DIPP_model/data/train/data.npz \
  --valid_set DIPP_model/data/val/data.npz \
  --device cuda \
  --batch_size 32 \
  --train_epochs 10
```


### 3.4 Test and Visualization
If you are realizing the train without planning so you should not use the flag --use_planning, in another case use it. Same for maps.

Also used the same predictor you used for training.

```shell
python DIPP_model/test_eth_ucy.py \
  --model_path DIPP_model/training_log/Exp1_plan/model_10_0.2293.pth \
  --name Exp1_plan_vis \
  --test_set DIPP_model/data/test/data.npz \
  --device cuda \
  --use_planning \
  --min_neighbors 5
  --predictor PredictorVAE
  --save_vis
```
## Citation
If you find the repo or the paper useful, please use the following citation:
```
@article{huang2023differentiable,
  title={Differentiable integrated motion prediction and planning with learnable cost function for autonomous driving},
  author={Huang, Zhiyu and Liu, Haochen and Wu, Jingda and Lv, Chen},
  journal={IEEE Transactions on Neural Networks and Learning Systems},
  year={2023},
  publisher={IEEE}
}
```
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
## Model flags

Choose the predictor and task with these flags in both training and test:

- **Predictor:** `--predictor Predictor` (this is the default).
- **PredictorVAE:** `--predictor PredictorVAE`.
- **Task:** `--task prediction`, `--task vanilla`, or `--task joint`.
- **Ego kinematics for Vanilla/Joint:** `--kinematic_model ddr` (the default).

For PredictorVAE, training and test have additional options:

- **Learned prior:** add `--use_prior` during training and pass `--vae_prior learned` during test. Otherwise use the fixed prior with `--vae_prior fixed`.
- **Number of test samples:** `--vae_num_samples 20`.
- **Sample selection at test:** `--vae_select_mode mean_of_k` (default) or `first`. `best_of_k` is an oracle option because it chooses using ground truth.
- **Scene pooling during training:** `--vae_pooling gmp` (default) or `--vae_pooling gap`.

For Vanilla and Joint, add `--use_planning` to enable planning and `--use_map` to enable map inputs. Prediction does not use either option.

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
Los siguientes ejemplos usan `Predictor` y datos ETH/UCY en `step10`. Ejecútalos desde la raíz del repositorio. La única flag `--all_scenes` procesa todas las escenas disponibles para la tarea: Prediction recorre las cinco escenas ETH/UCY, y Vanilla/Joint recorren ETH/UCY y THOR-MAGNI. Para Vanilla y Joint se activa planificación y mapa tanto en entrenamiento como en test; mantén esas flags iguales entre ambas etapas. Al usar `--use_map`, el test dibuja automáticamente el radio del mapa en las visualizaciones.

### 3.2 Prediction

Prediction predice a todos los peatones y no utiliza planner ni mapa.

**Entrenamiento (10 épocas):**

```bash
python DIPP_model/train.py \
  --name prediction_step10 \
  --task prediction \
  --predictor Predictor \
  --train_set DIPP_model/data/data_prediction/step10/eth-hotel/train/data.npz \
  --valid_set DIPP_model/data/data_prediction/step10/eth-hotel/val/data.npz \
  --pretrain_epochs 2 \
  --train_epochs 10 \
  --batch_size 32 \
  --all_scenes
```

**Test con visualizaciones de trayectorias y video ETH/UCY:**

```bash
python DIPP_model/test.py \
  --model_path DIPP_model/training_log/prediction_step10_all_scenes \
  --test_set DIPP_model/data/data_prediction/step10/eth-hotel/test/data.npz \
  --name prediction_step10_test \
  --task prediction \
  --predictor Predictor \
  --all_scenes \
  --vis_mode both \
  --num_vis_samples 20
```

### 3.3 Vanilla

Vanilla genera el futuro del ego con contexto observado de peatones. Este ejemplo activa Theseus y el mapa.

**Entrenamiento (10 épocas):**

```bash
python DIPP_model/train.py \
  --name vanilla_step10 \
  --task vanilla \
  --predictor Predictor \
  --train_set DIPP_model/data/data_ego/step10/eth-hotel/train/data.npz \
  --valid_set DIPP_model/data/data_ego/step10/eth-hotel/val/data.npz \
  --pretrain_epochs 2 \
  --train_epochs 10 \
  --batch_size 32 \
  --use_planning \
  --use_map \
  --map_root /home/rivas0806/Documentos/DIPP/mapa \
  --all_scenes
```

**Test con visualizaciones:**

```bash
python DIPP_model/test.py \
  --model_path DIPP_model/training_log/vanilla_step10_all_scenes \
  --test_set DIPP_model/data/data_ego/step10/eth-hotel/test/data.npz \
  --name vanilla_step10_test \
  --task vanilla \
  --predictor Predictor \
  --use_planning \
  --use_map \
  --map_root /home/rivas0806/Documentos/DIPP/mapa \
  --all_scenes \
  --vis_mode both \
  --num_vis_samples 20
```

### 3.4 Joint

Joint predice peatones y genera el plan del ego. Este ejemplo también usa Theseus y mapa.

**Entrenamiento (10 épocas):**

```bash
python DIPP_model/train.py \
  --name joint_step10 \
  --task joint \
  --predictor Predictor \
  --train_set DIPP_model/data/data_ego/step10/eth-hotel/train/data.npz \
  --valid_set DIPP_model/data/data_ego/step10/eth-hotel/val/data.npz \
  --pretrain_epochs 2 \
  --train_epochs 10 \
  --batch_size 32 \
  --use_planning \
  --use_map \
  --map_root /home/rivas0806/Documentos/DIPP/mapa \
  --all_scenes
```

**Test con visualizaciones:**

```bash
python DIPP_model/test.py \
  --model_path DIPP_model/training_log/joint_step10_all_scenes \
  --test_set DIPP_model/data/data_ego/step10/eth-hotel/test/data.npz \
  --name joint_step10_test \
  --task joint \
  --predictor Predictor \
  --use_planning \
  --use_map \
  --map_root /home/rivas0806/Documentos/DIPP/mapa \
  --all_scenes \
  --vis_mode both \
  --num_vis_samples 20
```

Los directorios pasados a `--model_path` son las raíces creadas por entrenamiento con `--all_scenes`; contienen `all_scenes_manifest.json`. Si entrenas con `PredictorVAE`, cambia `--predictor` en entrenamiento y test al mismo valor y configura sus opciones VAE de forma consistente.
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

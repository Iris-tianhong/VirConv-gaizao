
# Virtual Sparse Convolution for Multimodal 3D Object Detection
This is a official code release of [VirConv](https://arxiv.org/abs/2303.02314) (Virtual Sparse Convolution for 3D Object Detection). 
This code is mainly based on [OpenPCDet](https://github.com/open-mmlab/OpenPCDet), some codes are from [TED](https://github.com/hailanyi/TED), 
[CasA](https://github.com/hailanyi/CasA), [PENet](https://github.com/JUGGHM/PENet_ICRA2021) and [SFD](https://github.com/LittlePey/SFD).

## Detection Framework
* VirConv-L: A light-weight multimodal 3D detector based on Virtual Sparse Convolution.
* VirConv-T: A improved multimodal 3D detector based on Virtual Sparse Convolution and transformed refinement scheme.
* VirConv-S: A semi-supervised VirConv-T based on pseudo labels and fine-tuning.

The detection frameworks are shown below.

![](./tools/image/framework.png)

## Model Zoo
We release three models: VirConv-L, VirConv-T and VirConv-S.

* The VirConv-L and VirConv-T are trained with train split (3712 samples) of KITTI dataset.

* The VirConv-S is trained with train split (3712 samples) and unlabeled odometry split (semi split 10888 sample) of KITTI dataset.

* The results are the 3D AP(R40) of Car on the *val* set of KITTI dataset.

**Important notes:**
* **The input voxel discard has been changed to [input point discard](https://github.com/hailanyi/VirConv/blob/master/pcdet/datasets/dataset.py) for faster voxelization.**
* **The convergence of VirConv-T is somewhat unstable ( AP~\[89.5,90.3\]), if you cannot achieve similar AP, please try multiple times. We recommend VirConv-S, which can achieve 90.5+ AP easily.**
* **These models are not suitable to directly report results on KITTI *test* set, please train the models on all or 80% training data and choose a good score threshold to achieve a desirable performance.**

Train multiple times on 8xV100 and choose the best:

Environment|              Detector                   | GPU (train)| Easy | Mod. | Hard  | download | 
|------|---------------------------------------------|:----------:|:-------:|:-------:|:-------:|:---------:|
|Spconv1.2 | [VirConv-L](tools/cfgs/models/kitti/VirConv-L.yaml)|~7 GB | 93.08 |88.51 |86.69 | [google](https://drive.google.com/file/d/1UwH4ArmKCAPlFV6XjRmVrqClgrvc1M1q/view?usp=sharing) / [baidu(05u2)](https://pan.baidu.com/s/1Q-hvk-u6bA72EFhcc5IIwA) / 51M| 
|Spconv1.2 | [VirConv-T](tools/cfgs/models/kitti/VirConv-T.yaml)|~13 GB| 94.58 |89.87 |87.78 | [google](https://drive.google.com/file/d/1Y3Q0x0pDran0Bqqg1CulL0geYwIkDQvu/view?usp=sharing) / [baidu(or81)](https://pan.baidu.com/s/1CkMi5YYKjBfi4sgnx20fIw) / 55M|
|Spconv1.2 | [VirConv-S](tools/cfgs/models/kitti/VirConv-S.yaml)|~13 GB| 95.67 |91.09 |89.09 | [google](https://drive.google.com/file/d/1_IUkMzGlPdZTiCyiBn1GaCMYKVbi9Oh2/view?usp=sharing) / [baidu(ak74)](https://pan.baidu.com/s/1PZURrn97OoFQyBGb0hJX3A) / 62M|

Train multiple times on 8xV100 and choose the best:

Environment|              Detector                   |GPU (train) | Easy | Mod. | Hard  | download | 
|------|---------------------------------------------|:----------:|:-------:|:-------:|:-------:|:---------:|
|Spconv2.1 | [VirConv-L](tools/cfgs/models/kitti/VirConv-L.yaml)|~7 GB | 93.18 |88.23 |85.48 | [google](https://drive.google.com/file/d/1MRRgMX8l5FFaFZb81YjqfcjCFgYYDMak/view?usp=sharing) / [baidu(k2dp)](https://pan.baidu.com/s/1fOSbDup5x2pootf3dtPb8Q) / 51M| 
|Spconv2.1 | [VirConv-T](tools/cfgs/models/kitti/VirConv-T.yaml)|~13 GB| 94.91 |90.36 |88.10 | [google](https://drive.google.com/file/d/123ndzJIwo01DvQIBzy_GnussuuXkhwji/view?usp=sharing) / [baidu(a4r4)](https://pan.baidu.com/s/1ueAUwj57DIEgF7NBKtgCmA) / 56M|
|Spconv2.1 | [VirConv-S](tools/cfgs/models/kitti/VirConv-S.yaml)|~13 GB| 95.76 |90.91 |88.61 | [google](https://drive.google.com/file/d/1-ztIQdhAi2MnTI6pBKxUeqWZnwlDxDH3/view?usp=sharing) / [baidu(j3mi)](https://pan.baidu.com/s/1iJUjR7IehRBk1WSacvd2Yg) / 56M|


## Getting Started
```
conda create -n spconv2 python=3.9
conda activate spconv2
pip install torch==1.8.1+cu111 torchvision==0.9.1+cu111 torchaudio==0.8.1 -f https://download.pytorch.org/whl/torch_stable.html
pip install numpy==1.19.5 protobuf==3.19.4 scikit-image==0.19.2 waymo-open-dataset-tf-2-5-0 nuscenes-devkit==1.0.5 spconv-cu111 numba scipy pyyaml easydict fire tqdm shapely matplotlib opencv-python addict pyquaternion awscli open3d pandas future pybind11 tensorboardX tensorboard Cython prefetch-generator
```
### Dependency
Our released implementation is tested on.
+ Ubuntu 18.04
+ Python 3.6.9 
+ PyTorch 1.8.1
+ Numba 0.53.1
+ Spconv 1.2.1
+ NVIDIA CUDA 11.1
+ 8x Tesla V100 GPUs


We also tested on.
+ Ubuntu 18.04
+ Python 3.9.13 
+ PyTorch 1.8.1
+ Numba 0.53.1
+ Spconv 2.1.22 # pip install spconv-cu111
+ NVIDIA CUDA 11.1 
+ 8x Tesla V100 GPUs

We also tested on.
+ Ubuntu 18.04
+ Python 3.9.13 
+ PyTorch 1.8.1
+ Numba 0.53.1
+ Spconv 2.1.22 # pip install spconv-cu111
+ NVIDIA CUDA 11.1 
+ 2x 3090 GPUs


### Prepare dataset

You must creat additional ```semi``` dataset and ```velodyne_depth``` dataset to run our multimodal and semi-supervised detectors.

* You can download all the preprocessed data from
[baidu (japc)](https://pan.baidu.com/s/1idoCSVndT2mImcGN4lFSNQ) \[74GB\],
or partial data (not include ```semi``` due to disk space limit )
from [google (13GB)](https://drive.google.com/file/d/1xki9v_zsQMM8vMVNo0ENi1Mh_GNMjHUg/view?usp=sharing).


* Or you can generate the dataset by yourself as follows:

Please download the official [KITTI 3D object detection](http://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d) 
dataset, [KITTI odometry dataset](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) and organize the downloaded files as follows (the road planes could be downloaded 
from [[road plane]](https://drive.google.com/file/d/1d5mq0RXRnvHPVeKx6Q612z0YRO1t2wAp/view?usp=sharing), 
which are optional for data augmentation in the training):

```
VirConv
├── data
│   ├── odometry
│   │   │── 00
│   │   │── 01
│   │   │   │── image_2
│   │   │   │── velodyne
│   │   │   │── calib.txt
│   │   │── ...
│   │   │── 21
│   ├── kitti
│   │   │── ImageSets
│   │   │── training
│   │   │   ├──calib & velodyne & label_2 & image_2 & (optional: planes)
│   │   │── testing
│   │   │   ├──calib & velodyne & image_2
├── pcdet
├── tools
```

(1) Creat ```semi``` dataset from odometry dataset.
```
cd tools
python3 creat_semi_dataset.py ../data/odometry ../data/kitti/semi
```
(2) Download the pseudo labels generated by VirConv-T from [here](https://drive.google.com/file/d/1wyMgqUjhdXUEDiY8NYO_doFMfKtAn0X8/view?usp=sharing) (fuse detections from last 10 checkpoints by WBF and filter low quality detections by a 0.9 score threshold) and put it into ```kitti/semi```.

(3) Download the PENet depth completion model from [google (500M)](https://drive.google.com/file/d/1RDdKlKJcas-G5OA49x8OoqcUDiYYZgeM/view?usp=sharing) or [baidu (gp68)](https://pan.baidu.com/s/1tBVuqvBZ0ns79ARmNpgwWw), and put it into ```tools/PENet```.

(4) Then run the following code to generate RGB virtual points.

```
cd tools/PENet
python3 main.py --detpath ../../data/kitti/training
python3 main.py --detpath ../../data/kitti/testing
python3 main.py --detpath ../../data/kitti/semi
```
(5) After that, run following command to creat dataset infos:
```
python3 -m pcdet.datasets.kitti.kitti_dataset_mm create_kitti_infos tools/cfgs/dataset_configs/kitti_dataset.yaml
python3 -m pcdet.datasets.kitti.kitti_datasetsemi create_kitti_infos tools/cfgs/dataset_configs/kitti_dataset.yaml
```

Anyway, the data structure should be: 
```
VirConv
├── data
│   ├── kitti
│   │   │── ImageSets
│   │   │── training
│   │   │   ├──calib & velodyne & label_2 & image_2 & (optional: planes) & velodyne_depth
│   │   │── testing
│   │   │   ├──calib & velodyne & image_2 & velodyne_depth
│   │   │── semi (optional)
│   │   │   ├──calib & velodyne & label_2(pseudo label) & image_2 & velodyne_depth
│   │   │── gt_database_mm
│   │   │── gt_databasesemi
│   │   │── kitti_dbinfos_trainsemi.pkl
│   │   │── kitti_dbinfos_train_mm.pkl
│   │   │── kitti_infos_test.pkl
│   │   │── kitti_infos_train.pkl
│   │   │── kitti_infos_trainsemi.pkl
│   │   │── kitti_infos_trainval.pkl
│   │   │── kitti_infos_val.pkl
├── pcdet
├── tools
```

### Setup

```
cd VirConv
python setup.py develop
```

### Training.

**For training the VirConv-L and VirConv-T:**

Single GPU train:
```
cd tools
python3 train.py --cfg_file ${CONFIG_FILE}
```
For example, if you train the VirConv-L model:
```
cd tools
python3 train.py --cfg_file cfgs/models/kitti/VirConv-L.yaml
```

Multiple GPU train: 

You can modify the gpu number in the dist_train.sh and run
```
cd tools
sh dist_train.sh
```
The log infos are saved into log.txt
You can run ```cat log.txt``` to view the training process.

**For training the VirConv-S:**

You should firstly train a VirConv-T:
```
cd tools
python3 train.py --cfg_file cfgs/models/kitti/VirConv-T.yaml
```
Then train the VirConv-S:
```
cd tools
python3 train.py --cfg_file cfgs/models/kitti/VirConv-S.yaml --pretrained_model ../output/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_40.pth
```

### Evaluation.

```
cd tools
python3 test.py --cfg_file ${CONFIG_FILE} --batch_size ${BATCH_SIZE} --ckpt ${CKPT}
```

For example, if you test the VirConv-S model:

```
cd tools
python3 test.py --cfg_file cfgs/models/kitti/VirConv-S.yaml --ckpt VirConv-S.pth
```

Multiple GPU test: you should modify the gpu number in the dist_test.sh and run
```
sh dist_test.sh 
```
The log infos are saved into log-test.txt
You can run ```cat log-test.txt``` to view the test results.
## License

This code is released under the [Apache 2.0 license](LICENSE).

## Acknowledgement
[TED](https://github.com/hailanyi/TED)

[CasA](https://github.com/hailanyi/CasA)

[OpenPCDet](https://github.com/open-mmlab/OpenPCDet)

[PENet](https://github.com/JUGGHM/PENet_ICRA2021)

[SFD](https://github.com/LittlePey/SFD)

## Citation

```
@inproceedings{VirConv,
    title={Virtual Sparse Convolution for Multimodal 3D Object Detection},
    author={Wu, Hai and Wen,Chenglu and Shi, Shaoshuai and Wang, Cheng},
    booktitle={CVPR},
    year={2023}
}
```

# 用于多模态 3D 目标检测的虚拟稀疏卷积 (Virtual Sparse Convolution)

这是 [VirConv](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fabs%2F2303.02314) (Virtual Sparse Convolution for 3D Object Detection，用于 3D 目标检测的虚拟稀疏卷积) 的官方代码发布。
本代码主要基于 [OpenPCDet](https://www.google.com/url?sa=E&q=https%3A%2F%2Fgithub.com%2Fopen-mmlab%2FOpenPCDet)，部分代码来自 [TED](https://www.google.com/url?sa=E&q=https%3A%2F%2Fgithub.com%2Fhailanyi%2FTED)、[CasA](https://www.google.com/url?sa=E&q=https%3A%2F%2Fgithub.com%2Fhailanyi%2FCasA)、[PENet](https://www.google.com/url?sa=E&q=https%3A%2F%2Fgithub.com%2FJUGGHM%2FPENet_ICRA2021) 和 [SFD](https://www.google.com/url?sa=E&q=https%3A%2F%2Fgithub.com%2FLittlePey%2FSFD)。

## 检测框架

- **VirConv-L**：基于虚拟稀疏卷积的轻量级多模态 3D 检测器。
- **VirConv-T**：基于虚拟稀疏卷积和变换细化方案（transformed refinement scheme）的改进型多模态 3D 检测器。
- **VirConv-S**：基于伪标签和微调的半监督版 VirConv-T。

检测框架如下图所示。

![](./tools/image/framework.png)

## 模型库 (Model Zoo)

我们发布了三个模型：VirConv-L、VirConv-T 和 VirConv-S。

- VirConv-L 和 VirConv-T 使用 KITTI 数据集的 train 划分（3712 个样本）进行训练。
- VirConv-S 使用 KITTI 数据集的 train 划分（3712 个样本）和无标签的 odometry（里程计）划分（semi 划分 10888 个样本）进行训练。
- 结果为 KITTI 数据集 *val* 验证集上 Car（汽车）类别的 3D AP(R40)。

**重要提示：**

- **为了加快体素化速度，输入体素丢弃（input voxel discard）已更改为[输入点丢弃（input point discard）](https://www.google.com/url?sa=E&q=https%3A%2F%2Fgithub.com%2Fhailanyi%2FVirConv%2Fblob%2Fmaster%2Fpcdet%2Fdatasets%2Fdataset.py)。**
- **VirConv-T 的收敛性有些不稳定 (AP~[89.5,90.3])，如果您无法达到类似的 AP，请尝试多次。我们推荐 VirConv-S，它可以轻松达到 90.5+ 的 AP。**
- **这些模型不适合直接用于报告 KITTI \*test\*测试集的结果，请使用全部或 80% 的训练数据训练模型，并选择合适的分数阈值以获得理想的性能。**

在 8xV100 上多次训练并选择最佳模型：

| 环境      | 检测器                                                       | GPU (训练) | Easy  | Mod.  | Hard  | 下载                                                         |
| --------- | ------------------------------------------------------------ | ---------- | ----- | ----- | ----- | ------------------------------------------------------------ |
| Spconv1.2 | [VirConv-L](https://www.google.com/url?sa=E&q=tools/cfgs/models/kitti/VirConv-L.yaml) | ~7 GB      | 93.08 | 88.51 | 86.69 | [谷歌网盘](https://www.google.com/url?sa=E&q=https%3A%2F%2Fdrive.google.com%2Ffile%2Fd%2F1UwH4ArmKCAPlFV6XjRmVrqClgrvc1M1q%2Fview%3Fusp%3Dsharing) / [百度网盘(05u2)](https://www.google.com/url?sa=E&q=https%3A%2F%2Fpan.baidu.com%2Fs%2F1Q-hvk-u6bA72EFhcc5IIwA) / 51M |
| Spconv1.2 | [VirConv-T](https://www.google.com/url?sa=E&q=tools/cfgs/models/kitti/VirConv-T.yaml) | ~13 GB     | 94.58 | 89.87 | 87.78 | [谷歌网盘](https://www.google.com/url?sa=E&q=https%3A%2F%2Fdrive.google.com%2Ffile%2Fd%2F1Y3Q0x0pDran0Bqqg1CulL0geYwIkDQvu%2Fview%3Fusp%3Dsharing) / [百度网盘(or81)](https://www.google.com/url?sa=E&q=https%3A%2F%2Fpan.baidu.com%2Fs%2F1CkMi5YYKjBfi4sgnx20fIw) / 55M |
| Spconv1.2 | [VirConv-S](https://www.google.com/url?sa=E&q=tools/cfgs/models/kitti/VirConv-S.yaml) | ~13 GB     | 95.67 | 91.09 | 89.09 | [谷歌网盘](https://www.google.com/url?sa=E&q=https%3A%2F%2Fdrive.google.com%2Ffile%2Fd%2F1_IUkMzGlPdZTiCyiBn1GaCMYKVbi9Oh2%2Fview%3Fusp%3Dsharing) / [百度网盘(ak74)](https://www.google.com/url?sa=E&q=https%3A%2F%2Fpan.baidu.com%2Fs%2F1PZURrn97OoFQyBGb0hJX3A) / 62M |

在 8xV100 上多次训练并选择最佳模型：

| 环境      | 检测器                                                       | GPU (训练) | Easy  | Mod.  | Hard  | 下载                                                         |
| --------- | ------------------------------------------------------------ | ---------- | ----- | ----- | ----- | ------------------------------------------------------------ |
| Spconv2.1 | [VirConv-L](https://www.google.com/url?sa=E&q=tools/cfgs/models/kitti/VirConv-L.yaml) | ~7 GB      | 93.18 | 88.23 | 85.48 | [谷歌网盘](https://www.google.com/url?sa=E&q=https%3A%2F%2Fdrive.google.com%2Ffile%2Fd%2F1MRRgMX8l5FFaFZb81YjqfcjCFgYYDMak%2Fview%3Fusp%3Dsharing) / [百度网盘(k2dp)](https://www.google.com/url?sa=E&q=https%3A%2F%2Fpan.baidu.com%2Fs%2F1fOSbDup5x2pootf3dtPb8Q) / 51M |
| Spconv2.1 | [VirConv-T](https://www.google.com/url?sa=E&q=tools/cfgs/models/kitti/VirConv-T.yaml) | ~13 GB     | 94.91 | 90.36 | 88.10 | [谷歌网盘](https://www.google.com/url?sa=E&q=https%3A%2F%2Fdrive.google.com%2Ffile%2Fd%2F123ndzJIwo01DvQIBzy_GnussuuXkhwji%2Fview%3Fusp%3Dsharing) / [百度网盘(a4r4)](https://www.google.com/url?sa=E&q=https%3A%2F%2Fpan.baidu.com%2Fs%2F1ueAUwj57DIEgF7NBKtgCmA) / 56M |
| Spconv2.1 | [VirConv-S](https://www.google.com/url?sa=E&q=tools/cfgs/models/kitti/VirConv-S.yaml) | ~13 GB     | 95.76 | 90.91 | 88.61 | [谷歌网盘](https://www.google.com/url?sa=E&q=https%3A%2F%2Fdrive.google.com%2Ffile%2Fd%2F1-ztIQdhAi2MnTI6pBKxUeqWZnwlDxDH3%2Fview%3Fusp%3Dsharing) / [百度网盘(j3mi)](https://www.google.com/url?sa=E&q=https%3A%2F%2Fpan.baidu.com%2Fs%2F1iJUjR7IehRBk1WSacvd2Yg) / 56M |

## 开始使用

```bash
conda create -n spconv2 python=3.9
conda activate spconv2
pip install torch==1.8.1+cu111 torchvision==0.9.1+cu111 torchaudio==0.8.1 -f https://download.pytorch.org/whl/torch_stable.html
pip install numpy==1.19.5 protobuf==3.19.4 scikit-image==0.19.2 waymo-open-dataset-tf-2-5-0 nuscenes-devkit==1.0.5 spconv-cu111 numba scipy pyyaml easydict fire tqdm shapely matplotlib opencv-python addict pyquaternion awscli open3d pandas future pybind11 tensorboardX tensorboard Cython prefetch-generator
```

### 依赖项

我们发布的代码在以下环境中进行了测试：

- Ubuntu 18.04
- Python 3.6.9
- PyTorch 1.8.1
- Numba 0.53.1
- Spconv 1.2.1
- NVIDIA CUDA 11.1
- 8x Tesla V100 GPUs

我们还在以下环境中进行了测试：

- Ubuntu 18.04
- Python 3.9.13
- PyTorch 1.8.1
- Numba 0.53.1
- Spconv 2.1.22 # pip install spconv-cu111
- NVIDIA CUDA 11.1
- 8x Tesla V100 GPUs

我们还在以下环境中进行了测试：

- Ubuntu 18.04
- Python 3.9.13
- PyTorch 1.8.1
- Numba 0.53.1
- Spconv 2.1.22 # pip install spconv-cu111
- NVIDIA CUDA 11.1
- 2x 3090 GPUs

### 准备数据集

您必须创建额外的 semi 数据集和 velodyne_depth 数据集来运行我们的多模态和半监督检测器。

- 您可以从 [百度网盘 (japc)](https://www.google.com/url?sa=E&q=https%3A%2F%2Fpan.baidu.com%2Fs%2F1idoCSVndT2mImcGN4lFSNQ) [74GB] 下载所有预处理数据，或者由于磁盘空间限制从 [谷歌网盘 (13GB)](https://www.google.com/url?sa=E&q=https%3A%2F%2Fdrive.google.com%2Ffile%2Fd%2F1xki9v_zsQMM8vMVNo0ENi1Mh_GNMjHUg%2Fview%3Fusp%3Dsharing) 下载部分数据（不包含 semi）。
- 或者您可以按照以下步骤自行生成数据集：

请下载官方 [KITTI 3D 目标检测](https://www.google.com/url?sa=E&q=http%3A%2F%2Fwww.cvlibs.net%2Fdatasets%2Fkitti%2Feval_object.php%3Fobj_benchmark%3D3d) 数据集、[KITTI 里程计数据集](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.cvlibs.net%2Fdatasets%2Fkitti%2Feval_odometry.php) 并按如下方式组织下载的文件（路面平面（road planes）可以从 [[这里\]](https://www.google.com/url?sa=E&q=https%3A%2F%2Fdrive.google.com%2Ffile%2Fd%2F1d5mq0RXRnvHPVeKx6Q612z0YRO1t2wAp%2Fview%3Fusp%3Dsharing) 下载，这对于训练中的数据增强是可选的）：

```Code
VirConv
├── data
│   ├── odometry
│   │   │── 00
│   │   │── 01
│   │   │   │── image_2
│   │   │   │── velodyne
│   │   │   │── calib.txt
│   │   │── ...
│   │   │── 21
│   ├── kitti
│   │   │── ImageSets
│   │   │── training
│   │   │   ├──calib & velodyne & label_2 & image_2 & (可选: planes)
│   │   │── testing
│   │   │   ├──calib & velodyne & image_2
├── pcdet
├── tools
```

(1) 从里程计数据集创建 semi 数据集。

```Bash
cd tools
python3 creat_semi_dataset.py ../data/odometry ../data/kitti/semi
```

(2) 从[这里](https://www.google.com/url?sa=E&q=https%3A%2F%2Fdrive.google.com%2Ffile%2Fd%2F1wyMgqUjhdXUEDiY8NYO_doFMfKtAn0X8%2Fview%3Fusp%3Dsharing)下载由 VirConv-T 生成的伪标签（通过 WBF 融合最后 10 个检查点的检测结果，并通过 0.9 的分数阈值过滤低质量检测结果），并将其放入 kitti/semi 中。

(3) 从 [谷歌网盘 (500M)](https://www.google.com/url?sa=E&q=https%3A%2F%2Fdrive.google.com%2Ffile%2Fd%2F1RDdKlKJcas-G5OA49x8OoqcUDiYYZgeM%2Fview%3Fusp%3Dsharing) 或 [百度网盘 (gp68)](https://www.google.com/url?sa=E&q=https%3A%2F%2Fpan.baidu.com%2Fs%2F1tBVuqvBZ0ns79ARmNpgwWw) 下载 PENet 深度补全模型，并将其放入 tools/PENet 中。

(4) 然后运行以下代码生成 RGB 虚拟点。

```Bash
cd tools/PENet
python3 main.py --detpath ../../data/kitti/training
python3 main.py --detpath ../../data/kitti/testing
python3 main.py --detpath ../../data/kitti/semi
```

(5) 之后，运行以下命令创建数据集信息（infos）：

```Bash
python3 -m pcdet.datasets.kitti.kitti_dataset_mm create_kitti_infos tools/cfgs/dataset_configs/kitti_dataset.yaml
python3 -m pcdet.datasets.kitti.kitti_datasetsemi create_kitti_infos tools/cfgs/dataset_configs/kitti_dataset.yaml
```

总之，数据结构应该是：

```Code
VirConv
├── data
│   ├── kitti
│   │   │── ImageSets
│   │   │── training
│   │   │   ├──calib & velodyne & label_2 & image_2 & (可选: planes) & velodyne_depth
│   │   │── testing
│   │   │   ├──calib & velodyne & image_2 & velodyne_depth
│   │   │── semi (可选)
│   │   │   ├──calib & velodyne & label_2(伪标签) & image_2 & velodyne_depth
│   │   │── gt_database_mm
│   │   │── gt_databasesemi
│   │   │── kitti_dbinfos_trainsemi.pkl
│   │   │── kitti_dbinfos_train_mm.pkl
│   │   │── kitti_infos_test.pkl
│   │   │── kitti_infos_train.pkl
│   │   │── kitti_infos_trainsemi.pkl
│   │   │── kitti_infos_trainval.pkl
│   │   │── kitti_infos_val.pkl
├── pcdet
├── tools
```

### 安装/设置

```Bash
cd VirConv
python setup.py develop
```

### 训练

**训练 VirConv-L 和 VirConv-T：**

单 GPU 训练：

```Bash
cd tools
python3 train.py --cfg_file ${CONFIG_FILE}
```

例如，如果您训练 VirConv-L 模型：

```Bash
cd tools
python3 train.py --cfg_file cfgs/models/kitti/VirConv-L.yaml
```

多 GPU 训练：

您可以在 dist_train.sh 中修改 GPU 数量并运行：

```Bash
cd tools
sh dist_train.sh
```

日志信息保存在 log.txt 中。
您可以运行 cat log.txt 来查看训练过程。

**训练 VirConv-S：**

您应该首先训练一个 VirConv-T：

```Bash
cd tools
python3 train.py --cfg_file cfgs/models/kitti/VirConv-T.yaml
```

然后训练 VirConv-S：

```Bash
cd tools
python3 train.py --cfg_file cfgs/models/kitti/VirConv-S.yaml --pretrained_model ../output/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_40.pth
```

### 评估

```Bash
cd tools
python3 test.py --cfg_file ${CONFIG_FILE} --batch_size ${BATCH_SIZE} --ckpt ${CKPT}
```

例如，如果您测试 VirConv-S 模型：

```Bash
cd tools
python3 test.py --cfg_file cfgs/models/kitti/VirConv-S.yaml --ckpt VirConv-S.pth
```

多 GPU 测试：您应该在 dist_test.sh 中修改 gpu 数量并运行：

```Bash
sh dist_test.sh
```

日志信息保存在 log-test.txt 中。
您可以运行 cat log-test.txt 查看测试结果。

## 许可证

本代码在 [Apache 2.0 许可证](https://www.google.com/url?sa=E&q=LICENSE)下发布。

## 致谢

[TED](https://www.google.com/url?sa=E&q=https%3A%2F%2Fgithub.com%2Fhailanyi%2FTED)

[CasA](https://www.google.com/url?sa=E&q=https%3A%2F%2Fgithub.com%2Fhailanyi%2FCasA)

[OpenPCDet](https://www.google.com/url?sa=E&q=https%3A%2F%2Fgithub.com%2Fopen-mmlab%2FOpenPCDet)

[PENet](https://www.google.com/url?sa=E&q=https%3A%2F%2Fgithub.com%2FJUGGHM%2FPENet_ICRA2021)

[SFD](https://www.google.com/url?sa=E&q=https%3A%2F%2Fgithub.com%2FLittlePey%2FSFD)

## 引用

```Bibtex
@inproceedings{VirConv,
    title={Virtual Sparse Convolution for Multimodal 3D Object Detection},
    author={Wu, Hai and Wen,Chenglu and Shi, Shaoshuai and Wang, Cheng},
    booktitle={CVPR},
    year={2023}
}
```

# 代码结构

**VirConv** 是在 OpenPCDet 的基础上增加了多模态（图像+点云）和虚拟点生成（Virtual Points）的功能。

## 1、核心算法库：pcdet/

整个项目的核心代码库，所有的模型定义、数据处理和底层算子都在这里。

- **pcdet/datasets/**：**数据加载器**。
  - 这里定义了如何读取 KITTI 数据（kitti_dataset.py）。
  - 数据增强（Augmentation）和数据预处理的代码也在这里。如果你遇到数据读取报错，或者想修改数据增强策略，看这里。
- **pcdet/models/**：**模型架构定义**。
  - 这是最重要的地方。VirConv 的网络结构（Backbone, Head, Voxelization）都在这里定义。
  - 如果你想修改网络层数、卷积核大小，或者查看 VirConv 是如何融合图像和点云特征的，就要深入这个文件夹。
- **pcdet/ops/**：**底层算子 (C++/CUDA)**。
  - 包含像 IoU 计算、NMS（非极大值抑制）、RoI Align 等需要 GPU 加速的底层代码。
  - **注意**：你运行 python setup.py develop 时，就是在编译这个文件夹里的 C++ 代码。Windows 下报错通常也是因为这里。
- **pcdet/utils/**：**工具函数**。
  - 包含处理 3D 框几何变换、日志记录、常用数学计算等通用函数。

## 2、执行与配置：tools/

日常操作最多的文件夹，包含了训练脚本、测试脚本和配置文件。

- **tools/cfgs/**：**配置文件 (Configuration)**。
  - 这里面存放着 .yaml 文件（例如 VirConv-L.yaml）。
  - **极其重要**：你不需要改代码就能调整 batch_size、学习率、训练轮数（epochs）等参数，全都在这里改。
- **tools/PENet/**：**VirConv 独有的深度补全模块**。
  - 这是 VirConv 论文的核心贡献之一。这个文件夹里的代码用于利用 RGB 图像生成“虚拟点”（Virtual Points），从而增强稀疏的激光雷达点云。
  - 你之前下载数据时运行的 main.py 就在这里。
- **tools/train.py**：**训练入口**。
  - 你开始训练时运行的脚本。它会读取 cfgs 里的配置，调用 pcdet 里的模型，读取 data 里的数据进行训练。
- **tools/test.py**：**测试/推理入口**。
  - 训练完后，用来评估模型在验证集上的效果，计算 AP（平均精度）。
- **tools/dist_train.sh & dist_test.sh**：
  - 用于 Linux 下的多 GPU 分布式训练脚本（Shell 脚本）。
- **tools/creat_semi_dataset.py**：
  - 用于创建半监督数据集的脚本（对应 VirConv-S）。

## 3、项目根目录 (地基)

- **data/**：**数据存放区**。
  - 按照 OpenPCDet 的标准结构存放 KITTI 数据集。代码运行时会去这里找数据。
- **setup.py**：**安装脚本**。
  - 负责将 pcdet 安装到你的 Python 环境中，并编译 pcdet/ops 下的 CUDA 代码。
- **requirements.txt**：
  - 列出了项目依赖的 Python 包列表。

# 运行步骤

1. **准备数据**：把下载并解压好的 KITTI 数据放入 **data/** 目录。
2. **生成虚拟点**：进入 **tools/PENet/** 运行生成脚本（你可能已经通过下载预处理包跳过了这一步）。
3. **配置环境**：在根目录运行 python setup.py develop 编译 **pcdet/ops/**。
4. **修改配置**：打开 **tools/cfgs/models/kitti/VirConv-L.yaml** 修改 batch_size 以适应你的显存。
5. **开始训练**：运行 **tools/train.py**。

# 第一次训练遇到的问题

### 1) `tools/__init__.py`（新增）

**你做了：**在 `tools/` 目录下新增了一个空文件 `__init__.py`。
**原因：**原来 `tools` 不是 Python 包，`import tools` 时 Python 导入到的并不是你项目里的 `/root/VirConv/tools`，而是一个“非文件形式/命名空间”的 `tools`（`tools module path: None`）。
把 `tools/` 变成包之后，`python -m tools.train` 才能可靠工作，并且相对导入（`.xxx`）才成立。

------

### 2) `tools/train.py`（修改了若干 import）

你至少改了这些：

- `from test import repeat_eval_ckpt`
  → `from .test import repeat_eval_ckpt`
- `from train_utils.optimization import ...`
  → `from .train_utils.optimization import ...`
- `from train_utils.train_utils import ...`
  → `from .train_utils.train_utils import ...`

**原因：**

- `from test import ...` 会撞到 Python 标准库的 `test` 包（你就报过：从 `/root/miniconda3/.../lib/python3.9/test/__init__.py` 导入失败）。
- `from train_utils...` 在 `-m tools.train` 模式下需要作为 `tools` 包的子模块导入，否则找不到 `train_utils`。

总结一句：**把所有“本地模块导入”改成相对导入，避免撞名和 sys.path 不稳定。**

------

### 3) `tools/test.py`（修改 import）

你改了：

- `from eval_utils import eval_utils`
  → `from .eval_utils import eval_utils`

**原因：**同上，保证在 `python -m tools.train`/`python -m tools.test` 的包模式下导入稳定，不依赖当前工作目录。

------

### 4) `tools/cfgs/models/kitti/VirConv-S.yaml`、`VirConv-T.yaml`（以及你自己的 L 也改过/需要改）

你把（S/T 的）：

- `_BASE_CONFIG_: cfgs/dataset_configs/kitti_dataset.yaml`
  改成：
- `_BASE_CONFIG_: tools/cfgs/dataset_configs/kitti_dataset.yaml`

（VirConv-L.yaml 也需要同样修改，否则从仓库根目录跑时会找不到 base config。）

**原因：**你现在是从仓库根目录 `/root/VirConv` 用 `python -m tools.train ...` 启动，yaml 里的相对路径就以根目录为基准；原写法会去找 `/root/VirConv/cfgs/...`（不存在），正确位置在 `/root/VirConv/tools/cfgs/...`。

------

### 5) `tools/cfgs/dataset_configs/kitti_dataset.yaml`（你改了 DATA_PATH）

你把 `DATA_PATH` 改成了你真实数据所在的绝对路径（因为 `/autodl-tmp/kitti` 在你的容器里根本不存在，`ls` 已验证报 No such file）。

**原因：**训练报 `kitti_dbinfos_train_mm.pkl` 找不到，本质是 **DATA_PATH 指错/目录不存在**，所以它拼出来的路径也就不存在。

## 如何运行

```bash
conda activate spconv2
export PYTHONPATH=/root/VirConv:$PYTHONPATH

cd /root/VirConv
python tools/train.py --cfg_file tools/cfgs/models/kitti/VirConv-T-Gated-SA.yaml

#继续训练
python tools/train.py \
  --cfg_file tools/cfgs/models/kitti/VirConv-L.yaml \
  --workers 14 \
  --ckpt /root/VirConv/output/cfgs/models/kitti/VirConv-L/default/ckpt/checkpoint_epoch_10.pth
```

以3090为例，L模型：batch_size=8, workers=14

T模型：batch_size=4, workers=14

## 文件输出结果

- **ckpt/**：模型权重（checkpoint）
- **tensorboard/**：TensorBoard 事件文件（训练曲线）
- **log_train_\*.txt**：训练日志
- **VirConv-L.yaml**：当次训练实际使用的配置快照（方便复现实验）

## 使用tensorboard

点击AutoPanel

```bash
ps -ef | grep tensorboard | awk '{print $2}' | xargs kill -9
tensorboard --port 6007 --logdir /root/VirConv/output/cfgs/models/kitti/VirConv-L/default/tensorboard

tensorboard --port 6007 --logdir /root/VirConv/output/cfgs/models/kitti/VirConv-T-SA/default/eval/eval_with_train/tensorboard_val
```

刷新一下AutoPanel页面

## 评估

### 1) 评估单个 checkpoint（最常用）

假设你要测 epoch 10：

```bash
cd /root/VirConv

python tools/test.py \
  --cfg_file tools/cfgs/models/kitti/VirConv-L.yaml \
  --ckpt /root/VirConv/output/cfgs/models/kitti/VirConv-L/default/ckpt/checkpoint_epoch_15.pth \
  --batch_size 8 \
  --workers 8 \
  --extra_tag default
  --save_to_file
```

运行完你会在终端看到 KITTI 的 AP 表（通常是 Car 的 3D/BEV AP，Easy/Moderate/Hard）。

> 注意：test 的 `--batch_size` / `--workers` 只影响评估速度，不影响模型精度。

------

### 2) 评估一个目录下的所有 ckpt（找 best epoch）

这会把 `ckpt_dir` 下所有 checkpoint 都跑一遍（很耗时，但能找到最佳 epoch）：

```bash
cd /root/VirConv
export PYTHONPATH=/root/VirConv:$PYTHONPATH

python tools/test.py \
  --cfg_file tools/cfgs/models/kitti/VirConv-L.yaml \
  --eval_all \
  --ckpt_dir /root/VirConv/output/root/VirConv/tools/cfgs/models/kitti/VirConv-T-YOLO/default/ckpt2 \
  --batch_size 8 \
  --workers 0 \
  --extra_tag default
```

如果你只想测最近几个 epoch，可以先把它们复制到一个临时目录再 `--eval_all`（省时间）。

------

### 3) 输出结果到文件（便于保存/提交）

加 `--save_to_file`，通常会把预测结果保存到 output 的某个目录（比如 result / final_result_data 等）：

```bash
python tools/test.py \
  --cfg_file tools/cfgs/models/kitti/VirConv-L.yaml \
  --ckpt ... \
  --save_to_file
```

------

测试集

打开该 `.yaml` 文件，找到 `DATA_CONFIG` 部分，将里面的 `DATA_SPLIT` 修改为测试集：

```yaml
DATA_CONFIG:
    _BASE_CONFIG_: cfgs/dataset_configs/kitti_dataset.yaml
    # 其他配置...
    
    # ==== 需要修改的地方 ====
    DATA_SPLIT: {
        'train': train,
        'test': test  # <--- 把这里的 val 改成 test
    }
    INFO_PATH: {
        'train': [kitti_infos_train.pkl],
        'test': [kitti_infos_val.pkl], # <--- val 改成 test
    }
```

```bash
python tools/test.py \
    --cfg_file output/cfgs/models/kitti/VirConv-T-SE-SA/default/VirConv-T-SE-SA.yaml \
    --batch_size 4 \
    --ckpt /root/VirConv/output/cfgs/models/kitti/VirConv-T-SE-SA/default/ckpt/checkpoint_epoch_60.pth \
    --save_to_file
```

### 4) “怎么看训练出来的模型精度”具体看哪些数？

KITTI（Car）最常用看法是：

- **3D AP @ IoU=0.7**（Moderate 通常最具代表性）
- 同时参考 **BEV AP @ 0.7**（一般会更高）
- Easy/Moderate/Hard 三档都会给

你只训练 `Car`（日志里 `CLASS_NAMES: ['Car']`），所以重点看 **Car** 对应那行/那块表格。

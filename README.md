# InterNeg 多模态学习期末项目

本项目复现 Xu 等人在 CVPR 2026 发表的 InterNeg，采用论文表 1 的 CLIP ViT-B/16 和 Four-OOD 设置
[论文](https://arxiv.org/html/2603.02618v3#S5) · [代码说明](./InterNeg/README.md)

## 复现方法

复现使用 Python 3.8.2，Windows 在准备好的 Python 环境中，从大作业仓库根目录执行下面的安装命令，Linux 的依赖安装步骤见上游文档 
[依赖清单](./requirements.txt) · [上游安装说明](./InterNeg/README.md#dependencies-and-installation)

```bash
python -m pip install -r requirements.txt
```


### 准备数据

下载 ImageNet 2012 验证集、 OOD 数据集，ImageNet 验证集解压后，把 `ILSVRC2012_val_*.JPEG` 平铺在 `InterNeg/data/datasets/Imagenet/val/`
[ImageNet 验证集](https://www.image-net.org/challenges/LSVRC/2012/2012-downloads.php) · [SUN](https://pages.cs.wisc.edu/~huangrui/imagenet_ood_dataset/SUN.tar.gz) · [Places](https://pages.cs.wisc.edu/~huangrui/imagenet_ood_dataset/Places.tar.gz) · [iNaturalist](https://pages.cs.wisc.edu/~huangrui/imagenet_ood_dataset/iNaturalist.tar.gz) · [Textures](https://www.robots.ox.ac.uk/~vgg/data/dtd/)

下载作者的预计算文件，放到 `InterNeg/data/txtfiles_output/ViT-B/16_wordnet_imagenet_cossim_dedup.pth`，使用这个文件时只需准备 ImageNet 验证图像。CLIP 权重会由代码下载
[预计算文件下载](https://drive.google.com/file/d/1BCRNXvZTlEwLE1UCcKuuTUGEmfZtUwlg/view)

`InterNeg/configs/datasets/imagenet/imagenet_traditional_four_ood.yml` 已填写数据路径，按下表放图像，再到同一份配置选择对应组别

| YAML 字段 | `data_dir` 值 | 相对 `data_dir` 的图像路径 |
|---|---|---|
| `dataset.test.data_dir` | `./data/datasets` | `Imagenet/val/ILSVRC2012_val_*.JPEG` |
| `ood_dataset.ood.sun.data_dir` | `./data/datasets/SUN` | `images/*.jpg` |
| `ood_dataset.ood.places.data_dir` | `./data/datasets/Places` | `images/*.jpg` |
| `ood_dataset.ood.inaturalist.data_dir` | `./data/datasets/iNaturalist` | `images/*.jpg` |
| `ood_dataset.ood.textures.data_dir` | `./data/datasets/dtd/images` | `<类别目录>/*.jpg` |

### 运行

在同一份 YAML 里修改 `ood_dataset.ood` 下的 `datasets` 列表，一次跑完整 Four-OOD 时使用 `datasets: [sun, places, inaturalist, textures]`

装好依赖后，从大作业仓库根目录执行下面两条命令

```bash
cd InterNeg
bash scripts/ood/interneg/imagenet_four.sh
```

跑完后，从 `InterNeg/Ours_result/` 的本次运行目录取出 `ood.csv`，汇总时对四个数据集的 AUROC 和 FPR95 分别取平均

## Four-OOD 结果

| 数据集 | AUROC ↑ | FPR95 ↓ |
| --- | ---: | ---: |
| SUN | 98.74% | 6.66% |
| Places | 95.05% | 25.94% |
| iNaturalist | 99.82% | 0.37% |
| Textures | 96.54% | 20.13% |
| **四项平均** | **97.54%** | **13.28%** |

论文表 1 中 InterNeg 的四项平均 AUROC 为 97.43%，FPR95 为 14.04%

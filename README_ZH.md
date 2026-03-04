# PHC BVH 重定向工具

本项目已精简为仅保留 **BVH → 机器人关节角** 重定向功能。

原始项目文档见 [README.MD](README.MD)，机器人配置 YAML 编写说明见 [docs/retargeting.md](docs/retargeting.md)。

---

## 1. 项目结构

```
PHC/
├── scripts/
│   ├── data_process/
│   │   ├── fit_bvh_shape_json.py   # 体型拟合（Scale）
│   │   └── fit_bvh_motion_json.py  # 动作拟合（DOF）
│   └── vis/
│       └── vis_q_mj_json.py        # MuJoCo 可视化
├── phc/
│   ├── utils/
│   │   ├── torch_humanoid_batch.py # 核心 FK 批处理
│   │   ├── bvh_utils.py            # BVH 解析
│   │   └── rotation_conversions.py # 旋转转换
│   └── data/
│       ├── cfg/
│       │   ├── config.yaml         # Hydra 根配置（含 BVH 参数）
│       │   └── robot/              # 机器人配置 YAML
│       └── assets/robot/           # 机器人 MJCF / Mesh
├── data/bvh/                       # 输入 BVH 文件
├── output/                         # 所有输出（体型 JSON、动作 JSON）
├── docs/retargeting.md
└── requirement.txt
```

---

## 2. 环境安装

```bash
conda create -n phc python=3.10
conda activate phc
```

安装 PyTorch（根据 GPU 架构选择 CUDA 版本，见下表）：

```bash
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia
```

| GPU 系列 | 最低 CUDA |
|----------|----------|
| RTX 20 系列 (Turing) | 10.0 |
| RTX 30 系列 (Ampere) | 11.0 |
| RTX 40 系列 / L20 (Ada Lovelace) | **11.8** |
| RTX 50 系列 (Blackwell) | 12.x |

确认驱动支持的最高 CUDA：`nvidia-smi`（右上角 `CUDA Version`）。

安装其余依赖：

```bash
pip install -r requirement.txt
```

---

## 3. BVH 重定向使用

### Unitree G1

```bash
# 第 1 步：拟合体型（Scale），输出 output/g1/shape_optimized.json
python scripts/data_process/fit_bvh_shape_json.py \
    robot=unitree_g1_fitting \
    bvh_file=data/bvh/dance_martial_art/disco1-dance.bvh

# 第 2 步：拟合动作，输出 output/g1/v1/singles/<bvh_name>.json
python scripts/data_process/fit_bvh_motion_json.py \
    robot=unitree_g1_fitting \
    bvh_file=data/bvh/dance_martial_art/disco1-dance.bvh \
    shape_json=output/g1/shape_optimized.json

# 第 3 步：MuJoCo 可视化
python scripts/vis/vis_q_mj_json.py \
    robot=unitree_g1_fitting \
    motion_name=disco1-dance
```

### CR1B1PRO

```bash
python scripts/data_process/fit_bvh_shape_json.py \
    robot=cr1_fitting \
    bvh_file=data/bvh/dance_martial_art/disco1-dance.bvh

python scripts/data_process/fit_bvh_motion_json.py \
    robot=cr1_fitting \
    bvh_file=data/bvh/dance_martial_art/disco1-dance.bvh \
    shape_json=output/cr1/shape_optimized.json

python scripts/vis/vis_q_mj_json.py \
    robot=cr1_fitting \
    motion_name=disco1-dance
```

---

## 4. 参数说明

所有参数均在 `phc/data/cfg/config.yaml` 中声明，可直接在命令行覆盖，Hydra 会将覆盖值记录到 `output/HumanoidIm/humanoid_smpl/.hydra/overrides.yaml`。

| 参数 | 默认值 | 适用脚本 | 说明 |
|------|--------|----------|------|
| `robot` | `smpl_humanoid` | 全部 | 机器人配置名（`phc/data/cfg/robot/` 下的 YAML） |
| `bvh_file` | `null` | shape / motion | BVH 文件路径（必填） |
| `bvh_format` | `auto` | shape / motion | BVH 骨架格式，自动检测脚趾关节名 |
| `ref_frame` | `0` | shape | 用于体型拟合的参考帧索引 |
| `train_iterations` | `3000` | shape | 体型拟合迭代次数 |
| `vis` | `false` | shape | 体型拟合后是否显示 3D 对比图 |
| `shape_json` | `null` | motion | 第 1 步输出的体型 JSON 路径 |
| `motion_fps` | `50` | motion | 输出帧率（从 BVH 源帧率降采样） |
| `fitting_iterations` | `500` | motion | 动作拟合迭代次数 |
| `motion_name` | `null` | vis | 可视化的动作名（不含 `.json` 后缀，必填） |
| `output` | `null` | shape / motion | 自定义输出路径（不填则使用默认路径） |

---

## 5. 输出文件

```
output/
├── <robot_type>/
│   ├── shape_optimized.json        # 体型拟合结果（scale 值）
│   └── v1/singles/<name>.json      # 动作拟合结果
└── HumanoidIm/humanoid_smpl/
    └── .hydra/
        ├── config.yaml             # 完整合并配置（调试用）
        └── overrides.yaml          # 本次运行的 CLI 覆盖参数
```

`data/` 目录仅用于存放输入 BVH 文件（`data/bvh/`）。

---

## 6. 机器人配置

机器人配置 YAML 位于 `phc/data/cfg/robot/`，已内置：

| 文件 | 机器人 |
|------|--------|
| `unitree_g1_fitting.yaml` | Unitree G1 |
| `unitree_h1_fitting.yaml` | Unitree H1 |
| `cr1_fitting.yaml` | CR1B1PRO |

新增机器人需编写 YAML，配置 `joint_matches`（关节映射）、`extend_config`（虚拟关节）和 `smpl_pose_modifier`（T-pose 对齐），详见 [docs/retargeting.md](docs/retargeting.md)。

## 7. BVH数据下载

Motion capture data is stored [here](https://drive.google.com/drive/folders/1UdlRQps4_5M879j2A1xfPWHTx0tyoPfV?usp=sharing).

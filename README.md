# Go2W SuperMimic

基于 mjlab 和 MuJoCo Warp 的 Go2W 轮足机器人强化学习项目。通过仿真数据训练世界模型，再利用世界模型生成想象轨迹来优化速度控制策略，支持平地、楼梯、平台、斜坡和碎石地形。

## 演示视频

- [盲狗演示](https://www.bilibili.com/video/BV1SjxE6eE6c/)
- [深度图演示](https://www.bilibili.com/video/BV1Bi1kzmEr2/)

## 世界模型

世界模型是带残差预测的前馈多层感知机（MLP），默认使用三层 512 维隐藏层和 SiLU 激活函数。它根据当前状态和动作预测下一时刻的状态变化，以及机身平面位移和偏航角变化。输入和输出使用运行统计量进行归一化。

| 输入 | 维度 | 内容 |
| --- | ---: | --- |
| 机器人状态 | 38 | 高度 1、投影重力 3、机身线速度 3、角速度 3、腿关节位置 12、腿关节速度 12、轮速 4 |
| 当前动作 | 16 | 12 维腿部位置控制和 4 维轮速控制 |
| 上一动作 | 16 | 上一控制周期的动作 |
| 物理参数 | 7 | 四个轮子的摩擦系数和机身质心偏移 |
| 地形扫描 | 273 | 复杂地形模型使用的 21 × 13 高度采样网格 |

平地世界模型输入为 **77 维**；复杂地形世界模型加入高度扫描后为 **350 维**。两者的动力学输出均为 **41 维**：38 维状态变化和 3 维平面位姿变化。地形 v7 还使用接触与接触力预测头，以及非轮部位碰撞预测头。世界模型仍使用真实轮速作为训练时的特权状态，这与策略观测不同。

训练时从仿真回放中采样连续片段，世界模型按时间自回归预测并拟合实际轨迹；默认训练窗口为 8 步。随后使用世界模型展开想象轨迹，并结合奖励和 critic 更新策略。

## Actor：策略网络

Actor 根据机器人自身观测和速度指令输出控制动作。当前训练的 Actor 每帧接收 **49 维**观测：

| 观测 | 每帧维度 |
| --- | ---: |
| 机身角速度 | 3 |
| 投影重力 | 3 |
| 腿关节位置 | 12 |
| 腿关节速度 | 12 |
| 上一动作 | 16 |
| 速度指令（前后、横移、转向） | 3 |

默认保留 **5 帧**历史，因此 Actor 输入为 **245 维**；各观测项分别按时间从旧到新排列。控制周期为 0.02 秒，5 帧覆盖 5 个控制时刻。

当前策略不接收轮速观测，但上一动作中的 16 维仍包含轮子控制动作。旧模型可能使用每帧 53 维、5 帧共 265 维的观测，其中包含 4 维轮速；播放脚本会根据模型权重识别对应的观测格式。

Actor 是默认隐藏层为 **256 → 128 → 64** 的 MLP，使用输入归一化和 ELU 激活，最后通过 tanh 输出 **16 维动作**：12 维腿部位置控制和 4 维轮速控制。Actor 不接收地形扫描，实现盲走控制；演示时使用 Actor 生成动作。

## Critic：价值网络

Critic 在训练中估计当前状态的未来回报，输出一个标量价值。它使用训练时可获得的特权信息，输入不需要堆叠 Actor 的历史帧：

| 输入 | 维度 | 内容 |
| --- | ---: | --- |
| 机器人状态 | 38 | 包含机身高度、线速度、角速度、关节状态和轮速 |
| 速度指令 | 3 | 前后、横移和转向指令 |
| 物理参数 | 7 | 四个轮子摩擦系数和机身质心偏移 |
| 上一动作 | 16 | 上一控制周期的动作 |
| 地形扫描 | 273 | 复杂地形的 21 × 13 高度采样网格 |

平地 Critic 输入为 **64 维**，复杂地形 Critic 输入为 **337 维**。Critic 默认同样使用 **256 → 128 → 64** 的 MLP、输入归一化和 ELU 激活，输出 **1 维**价值估计。Critic 和地形扫描只用于训练；运行策略时不需要 Critic。

训练时，世界模型生成想象轨迹，Actor 通过轨迹中的奖励和目标 Critic 的末端价值优化动作；Critic 使用想象轨迹计算的 TD(λ) 回报作为目标进行拟合。Actor 的 5 帧历史与世界模型默认的 8 步训练窗口是不同的参数，分别由 `--history` 和 `--wm-window` 设置。

## 训练

在已配置 mjlab、PyTorch 和 CUDA 的 Python 环境中，从项目根目录启动。例如，复杂地形 v7 训练：

```bash
OMP_NUM_THREADS=1 MUJOCO_GL=egl python scripts/train.py \
  --terrain --terrain-revision 7 --num-envs 4096 --iterations 40000 \
  --num-steps-per-env 1 --buffer-len 512 \
  --wm-batch 2048 --wm-window 8 --wm-updates 4 \
  --imag-batch 8192 --horizon 32 \
  --critic-epochs 5 --critic-minibatches 4 \
  --compile-imagination --prioritized-replay --command-curriculum \
  --actor-hold-iterations 20000 --lr-decay-iterations 20000 --lr-final-frac 0.2 \
  --save-interval 500 --log-interval 50 --output logs/terrain_v7
```

该配置需要较大显存；可按硬件调整并行环境和批量大小。恢复训练使用 `--resume <model_N.pt>`，保留原地形版本和调度配置；`--iterations` 是目标总轮数。其他参数见 `python scripts/train.py --help`。

高程图 Teacher 也通过 `scripts/train.py` 启动。训练高台用 `--teacher-task platform`，训练沟壑用 `--teacher-task gap`。

## 交互演示

```bash
python scripts/play_gui.py --model logs/go2w_terrain_v7_20000/model_20000.pt \
  --terrain-kind flat --device cuda:0
```

在浏览器打开终端输出的地址。默认从 `http://127.0.0.1:8765/` 开始，端口占用时自动尝试下一个。WASD 或方向键控制移动，Q/E 转向，空格停止；鼠标控制视角，界面中可切换地形与难度。按 `Ctrl+C` 退出。

回放高台 Teacher 时，用同一个入口指定对应的 PT 权重，并加 `--terrain-kind platform`。

## 深度视觉任务

视觉 Actor 输入 **245 维本体观测历史**和 **32 × 18 深度图**，输出 16 维动作。世界模型根据机器人状态、动作、物理参数和地形扫描预测下一步状态、位姿与接触。在想象轨迹中，相机渲染器用预测位姿和场景几何生成下一张深度图，再交给 Actor 选动作。默认相机安装参数尚未针对实物标定。

### 从零训练

以下命令在已配置 MJLab、PyTorch 和 CUDA 的环境里，从项目根目录执行。当前视觉地形包含平地、上下楼梯、上下高台、斜坡和碎石。楼梯最高 25 cm，高台从 10 cm 到 60 cm，每档相差 5 cm，斜坡最高 20°。

```bash
python scripts/train_vision.py \
  --num-envs 4096 --iterations 40000 \
  --wm-batch 2048 --wm-window 8 --wm-updates 4 \
  --imag-batch 1024 --horizon 16 --warmup 300 \
  --prioritized-replay --save-interval 500 \
  --output logs/go2w_vision/vision-from-scratch
```

4096 并行需要较大的显存。可按机器配置调整 `--num-envs`、`--wm-batch` 和 `--imag-batch`。完整参数见 `python scripts/train_vision.py --help`。

### 二次训练

用 `--warm-start` 从已有视觉 PT 导入 **Actor 和世界模型**。新任务从第 0 轮计数，重新初始化 Critic、优化器和回放缓冲，并按当前地形课程迁移可用的难度等级。源模型的相机配置、观测历史和动作接口需要兼容。

下面是从 `vision-2/model_6000.pt` 启动 `vision-3` 所用的训练配置。前 250 轮冻结 Actor，并将四分之一的上高台环境初始化在 30、35 或 40 cm。

```bash
python scripts/train_vision.py \
  --warm-start logs/go2w_vision/vision-2/model_6000.pt \
  --warm-start-platform-focus 0.25 \
  --num-envs 4096 --iterations 8000 \
  --wm-batch 2048 --wm-window 8 --wm-updates 4 \
  --imag-batch 1024 --horizon 16 --warmup 150 \
  --actor-freeze 250 --actor-schedule-start 250 --actor-ramp-iterations 300 \
  --actor-lr-scale 0.1 --actor-hold-iterations 2500 \
  --lr-decay-iterations 5000 --lr-final-frac 0.2 \
  --prioritized-replay --save-interval 500 \
  --output logs/go2w_vision/vision-finetune
```

单独提高上高台能力时，可用 `--platform-only` 从视觉权重开新任务，并去掉 `--warm-start-platform-focus`。专训从 30、35 和 40 cm 分配起始环境，通过后逐档升到最高 60 cm。

### 混合训练

`--platform-mixed` 给上高台、平地和其他地形分别分配约 **60%、20%、20%** 的环境。其他地形包括上下楼梯、下高台、斜坡和碎石。上高台使用 0.5–1.0 m/s 的直行指令，并在 35 和 40 cm 各固定保留约 15% 的上高台环境，其余上高台环境通过后逐档升级。

- `--warm-start` 用高台专训的视觉 checkpoint 初始化 Actor 和世界模型。
- `--retention-teacher` 用冻结的视觉 Actor，在非上高台的回放样本上提供动作参照。上高台样本的 Actor 更新使用世界模型的想象回报。模仿损失权重由 `--retention-weight` 设置。

下例使用本地保留的高台专训 `model_3500.pt` 开新任务。最终混合任务当时用同一专训的 `model_4000.pt` 起步，后来从混合任务的 `model_1500.pt` 续训得到最终 `model_2500.pt`。 [视觉模型索引](logs/go2w_vision/视觉模型索引.md)

```bash
python scripts/train_vision.py \
  --platform-mixed \
  --warm-start logs/go2w_vision/platform-treacher/model_3500.pt \
  --retention-teacher logs/go2w_vision/vision-3/model_7500.pt --retention-weight 2 \
  --num-envs 4096 --iterations 8000 \
  --wm-batch 2048 --wm-window 8 --wm-updates 4 \
  --imag-batch 1024 --horizon 16 --warmup 150 \
  --actor-freeze 250 --actor-schedule-start 250 --actor-ramp-iterations 300 \
  --actor-lr-scale 0.1 --actor-hold-iterations 2500 \
  --lr-decay-iterations 5000 --lr-final-frac 0.2 \
  --prioritized-replay --save-interval 500 \
  --output logs/go2w_vision/vision-mixed
```


### 视觉模型回放

在 MJLab 的浏览器界面查看最终 PT 模型。下例选择 40 cm 高台，地形和高度也可在界面切换。

```bash
python scripts/play_vision_gui.py \
  --model logs/go2w_vision/vision-finally/model_2500.pt \
  --terrain-kind platform --terrain-level 6
```

同一个入口也可以用 `--onnx` 指定视觉 ONNX 模型。`--device cpu` 可用 CPU 回放。

## ONNX 导出与 sim2sim

```bash
python scripts/export_onnx.py --model logs/go2w_vision/vision-finally/model_2500.pt
python scripts/onnx/play_vision_gui.py \
  --onnx logs/go2w_vision/vision-finally/model_2500.onnx --gui
```

导出会在 PT 旁生成 ONNX 和 JSON 配置，回放时两个文件需放在同一目录。原生 MuJoCo sim2sim 用 `scripts/onnx/play_vision_gui.py` 回放视觉模型，用 `scripts/onnx/play_blind_gui.py` 回放盲狗模型。

## 代码结构

```text
go2w_supermimic/
├── core/    # 世界模型、策略、想象训练、经验回放与演示界面
├── env/     # 平地及复杂地形环境
├── vision/  # 深度视觉任务、网络、训练及演示
└── robot/   # Go2W 机器人配置与模型资产
scripts/     # 训练与演示入口
assert/      # 演示视频
```


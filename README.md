# Cosmos3-Edge-Policy-DROID — Mac (Apple Silicon / MPS) 移植

目标:在无 NVIDIA GPU 的 Mac 上运行 `nvidia/Cosmos3-Edge-Policy-DROID`(4B,
Mixture-of-Transformers)做 DROID 机器人策略推理。复用 cosmos-policy 移植的
经验,但这次走 **diffusers 路线**,不需要 cosmos-framework 的 CUDA 栈。

## 为什么可行

- 模型仓库是 **diffusers 格式**(`model_index.json` + transformer/vae/vision_encoder)
- `diffusers>=0.43.0` 稳定版已内置 `Cosmos3OmniPipeline`,官方文档明确支持
  `device_map="mps"`
- 策略相关参数在 `checkpoint.json`:`action_chunk_size=32`,
  `conditioning_fps=15.0`,domain `droid_lerobot`(DROID 8 维绝对关节位置动作)

## 模型结构(HF repo 实测)

| 组件 | 类 | 权重 |
|---|---|---|
| transformer | `Cosmos3OmniTransformer`(Nemotron dense:2048 hidden / 28 层 / GQA 16+8 / action_dim 64 / mrope 24-20-20) | 6.75 GB(2 shards) |
| vae | `AutoencoderKLWan`(Wan2.2 VAE,48 latent 通道) | 1.41 GB |
| vision_encoder | Cosmos3 Edge vision(16patch/2merge) | 0.98 GB |
| scheduler | `UniPCMultistepScheduler`(flow,shift 5.0) | - |
| 处理器 | `Cosmos3EdgeProcessor` | - |

## 环境搭建

```bash
conda create -n cosmos3 python=3.12 -y
conda activate cosmos3
pip install -r requirements-mac.txt
```

## 权重下载(~9.2 GB)

```bash
export HF_ENDPOINT=https://hf-mirror.com   # huggingface.co 直连不可达
hf download nvidia/Cosmos3-Edge-Policy-DROID \
  --local-dir ~/robot/Cosmos3-Edge-Policy/Cosmos3-Edge-Policy-DROID \
  --exclude "images/*"
```

(`hf` 命令在 mlx 环境里有;新环境装 requirements-mac.txt 后也有)

## 计划的脚本

1. `quickstart_mac.py` — 离线单步:给语言指令 + 一帧观测(零帧即可冒烟)→
   生成 32 步动作块(MPS、bf16、4 步去噪、CFG 3.0,均为发布参数)
   已写好,等权重到位即可跑
2. 实时/闭环评测 — 视 quickstart 结果决定(RoboLab 客户端需 CUDA 服务器,
   Mac 侧先做离线验证)

## 动作表示(重要)

diffusers 路径输出 **canonical 10 维** DROID 动作:9 维相对末端位姿
(3 平移 + 6D 旋转)+ 1 维夹爪;夹爪通道按官方惯例取反(`1 - x`)。
上真机需用当前末端位姿把相对位姿转绝对(参考官方 server 的
`pose_rel_to_abs`,rot6d、backward_framewise 约定)。
官方 RoboLab server 另有关节空间 8 维(7 关节 + 夹爪、state 条件化)变体,
仅 cosmos-framework(CUDA)支持。

## 注意

- 运行时设 `HF_HUB_OFFLINE=1` 避免联网重试(脚本里会设)
- MPS 上 4B 双塔去噪速度待实测;动作模式不需要 VAE 解码视频的话可跳过解码
- 本机不做任何图像识别(非多模态),输出验证交给人工目测或本地视觉服务

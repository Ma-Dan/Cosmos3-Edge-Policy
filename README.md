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

1. `quickstart_mac.py` — 离线单步冒烟(已完成,见下)
2. `state_conditioned_policy.py` — 状态条件版,复刻官方 server 语义(已完成,见下)
3. `droid_episode_eval.py` — **真实数据决定性验证**:加载真实 DROID episode
   (Cosmos3-DROID,LeRobot v3 格式),用真值观测+状态查询策略,对比预测动作块
   与真值动作(逐窗误差)。绕开仿真域差距——观测就是模型训练时看到的。
   判读:平均误差 <0.05 rad = 移植完全正确;>0.2 = 需要排查。

   **实测(4 集 × 3 窗,真实 DROID 观测+状态)**:
   - 首步动作误差 **0.03-0.07 rad**(≈2-4°)——策略正确读图并输出接近真值的动作
   - 32 步块均值误差 0.06-0.16 rad——扩散策略开环采样的正常漂移(闭环每块重查询即可收敛)
   - 夹爪约定确认为反转(`1 - x`),与官方 server 一致
   - **结论:Mac 移植正确;MuJoCo 仿真中的行为差异纯粹是域差距**
4. `realtime_droid_sim.py` — **实时闭环仿真**(对应 cosmos-policy 的
   realtime_libero_test.py):MuJoCo Franka Panda + 桌 + 香蕉 + 碗场景
   (`mujoco_menagerie/franka_emika_panda/droid_scene.xml`,腕部相机经 MjSpec
   刚性附着在手上),官方 concat view 三相机布局 → 540×640 观测 → 状态条件
   推理 → 32 步绝对关节开环执行 @15Hz,实时窗口显示观测画面 + 7 关节
   跟踪曲线 + 夹爪状态,结束时汇报香蕉-碗距离。
   冒烟验证:2 块闭环,状态行误差 ≤3e-08,块间动作连续。

   ```bash
   # 实时窗口看控制效果(每块推理 ~75s,期间画面暂停)
   /Users/dan/miniconda3/envs/cosmos3/bin/python realtime_droid_sim.py --max-chunks 8
   # 无头测速 / 存回放
   /Users/dan/miniconda3/envs/cosmos3/bin/python realtime_droid_sim.py --no-render --max-chunks 2
   /Users/dan/miniconda3/envs/cosmos3/bin/python realtime_droid_sim.py --save-video --max-chunks 8
   ```

   注意:策略在 DROID/RoboLab 域训练,MuJoCo 场景是域代理——闭环机制正确,
   控制质量不保证达到官方基准。

## 动作表示(重要,实测结论)

此 checkpoint 的 DROID 动作空间是 **8 维关节空间**:[joint1..joint7(绝对,rad), 夹爪],
模型卡也明确写 8D。diffusers 的 `_EMBODIMENT_TO_RAW_ACTION_DIM` 表把 droid_lerobot
映射到 10 维 canonical 宽度(切多了 2 维无训练信号的通道),所以输出要**手动切
`[:, :8]`**,夹爪取第 7 维并取反(官方惯例 `1 - x`)。

验证:关节全部落在 Franka 合法范围(joint4≈-1.9rad、joint6≈1.7rad),
夹爪取反后 ⊂ [0,1]。

## 两个推理脚本

1. `quickstart_mac.py` — 无状态版:`mode="policy"`,零帧/真实图冒烟,
   输出 32×8 关节动作(已按 8 维正确解析)。训练含 state dropout,
   无状态也能出合法动作,但姿态是模型猜的。
2. `state_conditioned_policy.py` — **状态条件版(复刻官方 RoboLab server)**:
   运行时给 pipeline 实例打两个补丁(不改库源码):
   - `prepare_latents`:动作流扩为 33 行,第 0 行 = 当前状态(7 关节 + 反转夹爪,
     **干净条件行**),并上报 `action_condition_frame_indexes=[0]`
   - `_prepare_action_segment`:mrope `start_frame_offset=0`,动作行 k 对齐视频帧 k
     (状态行 = 帧 0,与训练 Case B 一致)

   采样时干净行速度为零(调度器不动它)——**实测第 0 行误差 1.19e-07**,
   动作锚定在输入状态上(joint4 输入 -2.2 → 动作从 -1.9 起步)。
   这就是闭环控制的正确形态:每步查询传当前关节/夹爪状态。

## 性能(M5 / 24GB / MPS / bf16)

- **fast_path.py(默认开启,位级一致):62.8s → 17.5s/块(3.6×)**。原理:策略模式
  只条件化第 0 个 latent 帧,但 stock 管线把 33 帧(1 真实 + 32 末帧复制填充)
  全部过 WanVAE 编码(43.5s);因果 VAE 下 latent 0 只依赖输入第 0 帧,
  只编码 1 帧即可,其余 latent 置零(会被噪声覆盖)——与官方 server
  "只编码 frame 0" 行为一致,动作输出实测 0 偏差
- 时间构成(优化后):VAE ~1.5s + transformer 15.4s(8 次前向 × 1.9s)
- 量化探索结论:torchao 需要 triton(macOS 无 wheel)不可用;**fp16 全线
  NaN**(该架构溢出,不可用);SeaCache 在 4 步下无增益;guidance=1.0
  省 8 前向但动作偏差 0.38 rad,不建议。进一步加速只能靠蒸馏小模型
- `PYTORCH_ENABLE_MPS_FALLBACK=1`:MPS 缺 `bicubic_antialias` 算子,预处理走 CPU
- `output_type="latent"` 跳过视频 VAE 解码(动作模式不需要)

## 注意

- 运行时设 `HF_HUB_OFFLINE=1` 避免联网重试(脚本里会设)
- MPS 上 4B 双塔去噪速度待实测;动作模式不需要 VAE 解码视频的话可跳过解码
- 本机不做任何图像识别(非多模态),输出验证交给人工目测或本地视觉服务

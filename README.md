battery_fastcharge_rl/
│
├── README.md                         # 项目说明、运行方式、整体方法概览
├── requirements.txt                  # 依赖（numpy / gymnasium / torch / matplotlib …）
├── .gitignore
│
├── configs/
│   └── default.yaml                  # 所有实验参数集中配置（环境 / 奖励 / 训练 / 代理 / 先验）
│
├── data/
│   ├── real_traj/                    # 少量真实采样轨迹（用于自适应/校准）
│   ├── surrogate_dataset/            # 代理模型训练数据
│   └── logs/                         # 训练日志
│
├── runs/                             # 每次训练的输出（曲线图 / metrics.jsonl）
│
├── scripts/
│   ├── train.py                      # 主训练入口
│   ├── eval.py                       # 策略评估入口
│   └── collect_real_traj.py          # 从真实环境采样少量轨迹
│
└── src/
    │
    ├── envs/
    │   ├── __init__.py
    │   ├── battery_pack_env.py       # ToyBatteryPackEnv（后续换 liionpack）
    │   └── real_pack_wrapper.py      # 真实 liionpack/SPME 环境封装（预留）
    │
    ├── models/
    │   ├── __init__.py
    │   ├── surrogate.py              # base / residual 代理模型
    │   ├── soh_prior.py              # STAPINN / rule-based SOH prior
    │   └── calibration.py            # 带先验正则的参数校准模块
    │
    ├── rl/
    │   ├── __init__.py
    │   ├── policies.py               # 策略网络 / tanh policy
    │   ├── buffers.py                # replay buffer / trajectory buffer
    │   ├── algorithms.py             # REINFORCE / ActorCritic / SAC (后续)
    │   └── trainer.py                # Orchestrator（模型闭环 + 真实采样）
    │
    ├── utils/
    │   ├── __init__.py
    │   ├── logger.py                 # jsonl 日志
    │   ├── plotting.py               # SOC/V/T/I/dV 曲线图
    │   ├── types.py                  # Transition / Trajectory 数据结构
    │   └── config.py                 # yaml → dict → dataclass
    │
    └── common/
        ├── __init__.py
        └── constants.py              # 电压/温度/SOC 安全阈值等
"""
ToyBatteryPackEnv：一个用于快速充电控制的电池组（默认为 3P6S）的 Gym 环境，设计为一个“即插即用”的框架，以便日后用 liionpack + PyBaMM SPME 替换其动力学模型。

关键设计目标：
- Gym API：具有种子随机性的重置/步进
- 连续动作：封装当前电流（安培），裁剪至 [I_min， I_max]
- 观测：pack级聚合物 + 单体电池指标 + 健康状态（SOH）
- 安全约束：最大电压（V_max）≤ 电压限制（V_limit），最大温度（T_max）≤ 温度限制（T_limit）
- 简单但合理的动态：荷电状态（SOC）对电流进行积分；电压对荷电状态（SOC）和 I*R 做出响应；温度对 I^2 * R 损耗做出响应，并通过冷却进行调节；单体差异性随压力增大而增长。

观测向量（float32）：
[ 电池组荷电状态（SOC_pack），
最大电压（V_max）、最小电压（V_min）、电压差（dV），
最高温度（T_max）、最低温度（T_min）、温差（dT），
电池组健康状态（SOH_pack），
前一时刻电流（I_prev）]

信息字典包含用于绘图/调试的时间序列：
- t（时间）、dt（时间步长）、I（电流）、SOC_pack（电池组荷电状态）
- V_max（最大电压）、V_min（最小电压）、dV（电压变化）、T_max（最高温度）、T_min（最低温度）、dT（温度变化）
- 违规标志和终止原因
- 潜在的“真实”电池组参数（Q_eff_Ah（有效容量）、R_eff_ohm（有效电阻）、heterogeneity_scale（单体差异性比例）
"""

from dataclasses import dataclass
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Optional, Tuple, Dict, Any
# -----------------------------
# 工具
# -----------------------------

def _clip(x: float, lo: float, hi: float) -> float:
    #截断x至（lo, hi）之间：$$f(x) = \min(\max(x, lo), hi)$$
    return float(np.minimum(np.maximum(x, lo), hi))

def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))

@dataclass
class PackParams:
    # 电池组参数
    Q_eff_Ah: float    # 有效容量（安时）
    R_eff_ohm: float  # 有效电阻（欧姆）
    h_cool: float  # 冷却系数

    # 单体电池参数
    dv_scale: float  # 电压差异比例
    dT_scale: float  # 温度差异比例

    # 开路电压曲线参数
    ocv_base: float  # 单个电池在荷电状态约为 0 时的基础电压
    ocv_span: float  # 单个电池在荷电状态下的电压跨度

    # 噪声
    meas_noise_v: float  # 测量噪声电压标准差
    meas_noise_t: float  # 测量噪声时间常数


class ToyBatteryPackEnv:
    """
    一个代表 3P6S 电池组快速充电过程的玩具环境。
    - 动作：电池组电流（安培），持续。
    - 状态以离散时间 dt 秒为单位演变。
    终止条件：
    - 电池荷电状态（SOC）达到目标值 SOC_goal
    - 安全违规：最大电压 V_max 超过限制值 V_limit 或最大温度 T_max 超过限制值 T_limit
    - 时间限制：时间 t 达到最大值 t_max
    """
    def __init__(self,  
        # Pack structure (kept for semantics; toy model is aggregated)
        Ns: int = 6,
        Np: int = 3,
        # Simulation time
        dt: float = 1.0,                 # seconds per step
        t_max: float = 1800.0,           # maximum episode time (s)
        # Charge target
        SOC_init_range: Tuple[float, float] = (0.05, 0.25),
        SOC_goal: float = 0.90,
        # Action bounds
        I_min: float = 0.0,
        I_max: float = 200.0,
        # Safety limits (pack-level max cell constraints)
        V_limit: float = 4.20,           # per-cell max voltage limit
        T_limit: float = 60.0,           # max temperature (C)
        # Nominal parameters (before SOH & heterogeneity perturbations)
        Q_nom_Ah: float = 155.0,         # pack effective capacity proxy (Ah)
        R_nom_ohm: float = 0.010,        # pack effective ohmic proxy (Ohm)
        h_nom: float = 1.5e-3,           # cooling coefficient
        # SOH settings
        SOH_init_range: Tuple[float, float] = (0.75, 1.00),
        # Heterogeneity sampling (per-episode instance)
        hetero_level_range: Tuple[float, float] = (0.5, 1.5),
        # Reward weights
        k_soc: float = 10.0,             # reward per SOC progress
        k_time: float = 0.01,            # time penalty
        k_imbalance: float = 0.5,        # penalty on dV (heterogeneity indicator)
        safety_penalty: float = 200.0,   # big penalty if violated
        # Toy dynamics knobs
        coulombic_eff: float = 0.995,
        temp_ambient: float = 25.0,
        heat_capacity: float = 2000.0,   # larger -> slower heating in toy model
        # Randomness
        seed: Optional[int] = None):

        # 初始化电池组环境
        super().__init__()

        self.Ns = int(Ns)
        self.Np = int(Np)

        self.dt = float(dt)
        self.t_max = float(t_max)

        self.SOC_init_range = SOC_init_range
        self.SOC_goal = float(SOC_goal)

        self.I_min = float(I_min)
        self.I_max = float(I_max)

        self.V_limit = float(V_limit)
        self.T_limit = float(T_limit)

        self.Q_nom_Ah = float(Q_nom_Ah)
        self.R_nom_ohm = float(R_nom_ohm)
        self.h_nom = float(h_nom)

        self.SOH_init_range = SOH_init_range
        self.hetero_level_range = hetero_level_range

        self.k_soc = float(k_soc)
        self.k_time = float(k_time)
        self.k_imbalance = float(k_imbalance)
        self.safety_penalty = float(safety_penalty)

        self.coulombic_eff = float(coulombic_eff)
        self.temp_ambient = float(temp_ambient)
        self.heat_capacity = float(heat_capacity)

        self._rng = np.random.default_rng(seed)

        # Action space: continuous current
        self.action_space = spaces.Box(
            low=np.array([self.I_min], dtype=np.float32),
            high=np.array([self.I_max], dtype=np.float32),
            dtype=np.float32,
        )
         # Observation space:
        # [SOC_pack, Vmax, Vmin, dV, Tmax, Tmin, dT, SOH, I_prev]
        # Conservative bounds for stability.
        low = np.array(
            [
                0.0,          # SOC
                2.0,          # Vmax
                2.0,          # Vmin
                0.0,          # dV
                -10.0,        # Tmax
                -10.0,        # Tmin
                0.0,          # dT
                0.0,          # SOH
                self.I_min,   # I_prev
            ],
            dtype=np.float32,
        )
        high = np.array(
            [
                1.0,          # SOC
                5.0,          # Vmax
                5.0,          # Vmin
                2.0,          # dV
                120.0,        # Tmax
                120.0,        # Tmin
                80.0,         # dT
                1.2,          # SOH (allow >1 a bit)
                self.I_max,   # I_prev
            ],
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        # Internal state variables
        self._t = 0.0
        self._SOC = 0.1
        self._T_mean = self.temp_ambient
        self._dV = 0.02
        self._dT = 0.5
        self._SOH = 1.0
        self._I_prev = 0.0

        self._params: Optional[PackParams] = None
        self._terminated_reason: Optional[str] = None


   
    def reset(self, 
              *,
              seed: Optional[int] = None,
              options: Optional[Dict[str, Any]] = None
              ) -> Tuple[np.ndarray, Dict[str, Any]]:
        # 重置环境状态 gym API
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        options = options or {}

        # 取样每个episode的实例
        self._SOH = float(options.get("SOH", self._rng.uniform(*self.SOH_init_range)))
        hetero = float(options.get("hetero_level", self._rng.uniform(*self.hetero_level_range)))

        # 初始化soc
        self._SOC = float(options.get("SOC_init", self._rng.uniform(*self.SOC_init_range)))
        self._SOC = _clip(self._SOC, 0.0, 0.999)

        # 初始化温度
        self._T_mean = float(options.get("T_init", self.temp_ambient + self._rng.normal(0.0, 0.5)))

        # 初始化电池间的不均衡
        self._dV = float(options.get("dV_init", abs(self._rng.normal(0.015, 0.0005)) * hetero))
        self._dT = float(options.get("dT_init", abs(self._rng.normal(0.5, 0.2)) * hetero))

        self._I_prev = float(options.get("I_prev", 0.0))
        self._t = 0.0
        self._terminated_reason = None

        # 根据剩余容量（SOH）和不均匀性设定有效的参数。
        # - 容量会随着剩余容量的降低而减少 Q_eff
        # - 当剩余容量降低时，电阻会增加 R_eff
        # - 随着老化，冷却效果会稍有下降（可选） h_eff换热系数
        Q_eff = self.Q_nom_Ah * (0.75 + 0.25 * self._SOH)  # keep within a moderate range
        R_eff = self.R_nom_ohm * (1.0 + 2.0 * (1.0 - self._SOH))  # aging -> higher R
        h_eff = self.h_nom * (0.9 + 0.1 * self._SOH)

        # OCV 曲线参数
        ocv_base = 3.0 + 0.05 * self._rng.normal() #soc=0时的基础电压
        ocv_span = 1.2 + 0.05 * self._rng.normal() #soc从0到1的电压跨度

        # 随着老化和单体差异性，平衡系数变化
        dv_scale = (1.0 + 0.5 * (1.0 - self._SOH)) * 0.02* hetero
        dt_scale = (1.0 + 0.5 * (1.0 - self._SOH)) * 0.8 * hetero

        self._params = PackParams(
            Q_eff_Ah=Q_eff,
            R_eff_ohm=R_eff,
            h_cool=h_eff,
            dv_scale=dv_scale,
            dT_scale=dt_scale, 
            ocv_base=ocv_base,
            ocv_span=ocv_span,
            meas_noise_v=float(0.005),
            meas_noise_t=float(0.5),
        )
        obs = self._get_obs()
        info = self._get_info(violation=False)
        return obs, info
    def step(self, action):
        # 执行动作并返回新的状态、奖励、完成标志和信息字典
        assert self._params is not None, "Call reset() before step()."
        # Action -> scalar current
        I = float(np.asarray(action, dtype=np.float32).reshape(-1)[0])
        I = _clip(I, self.I_min, self.I_max)

        p = self._params
        dt = self.dt

        # 安时积分计算dsoc：SOC_{t+1} = SOC_t + eta * I * dt / (Q_eff * 3600)
        dSOC = (self.coulombic_eff * I * dt) / (p.Q_eff_Ah * 3600.0)
        # 这是模拟电池快充满时候充不进去电的现象
        taper = 0.5 + 0.5 * (1.0 - _sigmoid(np.array([(self._SOC - 0.85) / 0.03]))[0])
        dSOC *= float(taper)

        SOC_next = _clip(self._SOC + dSOC, 0.0, 1.0)

        # 使用了一个S形函数 (Sigmoid) 来近似模拟电池电压随电量变化的曲线
        # OCV_cell(SOC): smooth S-curve
        x = (SOC_next - 0.5) / 0.12  #把soc从0-1映射到以0为中心
        # ocv和soc的关系函数：
        ocv_cell = p.ocv_base + p.ocv_span * float(_sigmoid(np.array([x]))[0])

        pol = (1.0 + 0.6 * (SOC_next ** 2)) #模拟极化电阻
        v_charge = ocv_cell + (I * p.R_eff_ohm / max(self.Ns, 1)) * pol #每个单体电池的端电压
        
        # 模拟电池内部的不一致性
        stress = (I / max(self.I_max, 1e-6)) * (0.4 + 0.6 * SOC_next)
        relax = 0.02  # slow relaxation per step
        dV_next = self._dV + p.dv_scale * (stress ** 2) - relax * self._dV
        dV_next = float(_clip(dV_next, 0.0, 1.5))

        # --- Thermal model ---
        
        # Mean temperature increases with Joule losses I^2 * R, decreases with cooling to ambient.
        # Scale by a toy heat capacity.
        joule = (I ** 2) * p.R_eff_ohm  # 产热
        dT_heat = (joule * dt) / max(self.heat_capacity, 1e-6) # 升温
        dT_cool = -p.h_cool * (self._T_mean - self.temp_ambient) * dt # 散热
        T_mean_next = self._T_mean + dT_heat + dT_cool #温度更新 

        # Temperature imbalance increases with stress and dV (proxy for imbalance), relaxes slowly.
        dT_next = self._dT + p.dt_scale * stress * (0.2 + 0.8 * dV_next) - 0.03 * self._dT
        dT_next = float(_clip(dT_next, 0.0, 60.0))

        # --- Construct extremes (max/min) ---
        # Vmax/Vmin around v_charge with dV.
        # Add measurement noise.
        noise_v = self._rng.normal(0.0, p.meas_noise_v)
        V_max = float(v_charge + 0.5 * dV_next + noise_v)
        V_min = float(v_charge - 0.5 * dV_next + noise_v)

        # Tmax/Tmin around mean with dT.
        noise_t = self._rng.normal(0.0, p.meas_noise_t)
        T_max = float(T_mean_next + 0.5 * dT_next + noise_t)
        T_min = float(T_mean_next - 0.5 * dT_next + noise_t)

        # --- Safety checks ---
        violation_v = V_max > self.V_limit
        violation_t = T_max > self.T_limit
        violation = bool(violation_v or violation_t)

        # --- Reward ---
        # Encourage SOC progress, penalize time and imbalance, punish violations.
        r_soc = self.k_soc * (SOC_next - self._SOC)
        r_time = -self.k_time * dt
        r_imb = -self.k_imbalance * dV_next
        r_safe = -self.safety_penalty if violation else 0.0
        reward = float(r_soc + r_time + r_imb + r_safe)
        
        # --- Termination checks 结束检测---
        terminated = False
        truncated = False
        self._terminated_reason = None

        if violation:
            terminated = True
            self._terminated_reason = "safety_violation"
        elif SOC_next >= self.SOC_goal:
            terminated = True
            self._terminated_reason = "soc_goal_reached"
        elif (self._t + dt) >= self.t_max:
            truncated = True
            self._terminated_reason = "time_limit"
        
        # --- Commit state ---
        self._SOC = SOC_next
        self._T_mean = float(T_mean_next)
        self._dV = dV_next
        self._dT = dT_next
        self._I_prev = I
        self._t += dt

        obs = self._get_obs(V_max=V_max, V_min=V_min, T_max=T_max, T_min=T_min)
        info = self._get_info(violation=violation, V_max=V_max, V_min=V_min, T_max=T_max, T_min=T_min)

        return obs, reward, terminated, truncated, info
    
     # -------------------------
    # Helpers
    # -------------------------
    def _get_obs(
        self,
        *,
        V_max: Optional[float] = None,
        V_min: Optional[float] = None,
        T_max: Optional[float] = None,
        T_min: Optional[float] = None,
    ) -> np.ndarray:
        assert self._params is not None

        # If not provided (e.g. after reset), compute nominal extremes
        if V_max is None or V_min is None:
            v_charge = self._estimate_v_charge(self._SOC, self._I_prev)
            V_max = float(v_charge + 0.5 * self._dV)
            V_min = float(v_charge - 0.5 * self._dV)
        if T_max is None or T_min is None:
            T_max = float(self._T_mean + 0.5 * self._dT)
            T_min = float(self._T_mean - 0.5 * self._dT)

        dV = float(max(0.0, V_max - V_min))
        dT = float(max(0.0, T_max - T_min))

        obs = np.array(
            [
                self._SOC,
                V_max, V_min, dV,
                T_max, T_min, dT,
                self._SOH,
                self._I_prev,
            ],
            dtype=np.float32,
        )
        return obs
    
    def _estimate_v_charge(self, soc: float, I: float) -> float:
        """Nominal voltage estimate (per-cell) without measurement noise."""
        assert self._params is not None
        p = self._params
        x = (soc - 0.5) / 0.12
        ocv_cell = p.ocv_base + p.ocv_span * float(_sigmoid(np.array([x]))[0])
        pol = (1.0 + 0.6 * (soc ** 2))
        return float(ocv_cell + (I * p.R_eff_ohm / max(self.Ns, 1)) * pol)
    
    def _get_info(
        self,
        *,
        violation: bool,
        V_max: Optional[float] = None,
        V_min: Optional[float] = None,
        T_max: Optional[float] = None,
        T_min: Optional[float] = None,
    ) -> Dict[str, Any]:
        assert self._params is not None
        p = self._params

        if V_max is None or V_min is None or T_max is None or T_min is None:
            # Use current nominal estimates
            v_charge = self._estimate_v_charge(self._SOC, self._I_prev)
            V_max = float(v_charge + 0.5 * self._dV)
            V_min = float(v_charge - 0.5 * self._dV)
            T_max = float(self._T_mean + 0.5 * self._dT)
            T_min = float(self._T_mean - 0.5 * self._dT)

        dV = float(max(0.0, V_max - V_min))
        dT = float(max(0.0, T_max - T_min))

        info: Dict[str, Any] = {
            "t": float(self._t),
            "dt": float(self.dt),
            "I": float(self._I_prev),
            "SOC_pack": float(self._SOC),

            "V_max": float(V_max),
            "V_min": float(V_min),
            "dV": float(dV),

            "T_max": float(T_max),
            "T_min": float(T_min),
            "dT": float(dT),

            "SOH_pack": float(self._SOH),

            "violation": bool(violation),
            "violation_v": bool(float(V_max) > self.V_limit),
            "violation_t": bool(float(T_max) > self.T_limit),
            "terminated_reason": self._terminated_reason,

            # Latent instance params (for debugging/calibration development)
            "Q_eff_Ah": float(p.Q_eff_Ah),
            "R_eff_ohm": float(p.R_eff_ohm),
            "h_cool": float(p.h_cool),
            "dv_scale": float(p.dv_scale),
            "dt_scale": float(p.dt_scale),
        }
        return info

    def _compute_observation(self):
        # 计算当前观测值
        pass

    def _check_safety_constraints(self):
        # 检查安全约束
        pass

    def _update_dynamics(self, action):
        # 更新电池组动力学
        pass
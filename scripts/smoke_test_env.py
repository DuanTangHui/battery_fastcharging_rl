# scripts/smoke_test_env.py
"""
Smoke test for ToyBatteryPackEnv:
- Runs a single episode with random continuous actions
- Logs time series
- Plots SOC, Vmax, Tmax, I, dV
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Allow running from project root
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.envs.battery_pack_env import ToyBatteryPackEnv


def main():
    # Create env
    env = ToyBatteryPackEnv(
        dt=1.0,
        t_max=1800,
        I_min=0.0,
        I_max=200.0,
        V_limit=4.20,
        T_limit=60.0,
        SOC_goal=0.90,
        seed=42,
    )

    # Reset (you can pass options to fix a specific instance)
    obs, info = env.reset(options={
        # "SOH": 0.85,         # uncomment to fix SOH
        # "hetero_level": 1.2, # uncomment to fix heterogeneity
    })

    # Storage for plotting
    t_hist = []
    soc_hist = []
    vmax_hist = []
    tmax_hist = []
    i_hist = []
    dv_hist = []

    terminated = False
    truncated = False

    step = 0
    while not (terminated or truncated):
        # Random continuous action
        action = env.action_space.sample()

        obs, reward, terminated, truncated, info = env.step(action)

        # Collect logs
        t_hist.append(info["t"])
        soc_hist.append(info["SOC_pack"])
        vmax_hist.append(info["V_max"])
        tmax_hist.append(info["T_max"])
        i_hist.append(info["I"])
        dv_hist.append(info["dV"])

        if step % 50 == 0:
            print(
                f"[step {step:04d}] t={info['t']:.0f}s | "
                f"SOC={info['SOC_pack']:.3f} | "
                f"Vmax={info['V_max']:.3f} | "
                f"Tmax={info['T_max']:.2f}C | "
                f"I={info['I']:.1f}A | dV={info['dV']:.3f} | "
                f"reward={reward:.3f}"
            )
        step += 1

    print("\nEpisode finished.")
    print("Terminated reason:", info.get("terminated_reason"))

    # ---- Plot ----
    fig, axs = plt.subplots(5, 1, figsize=(10, 12), sharex=True)

    axs[0].plot(t_hist, soc_hist)
    axs[0].set_ylabel("SOC_pack")

    axs[1].plot(t_hist, vmax_hist)
    axs[1].axhline(env.V_limit, linestyle="--")
    axs[1].set_ylabel("V_max (V)")

    axs[2].plot(t_hist, tmax_hist)
    axs[2].axhline(env.T_limit, linestyle="--")
    axs[2].set_ylabel("T_max (C)")

    axs[3].plot(t_hist, i_hist)
    axs[3].set_ylabel("Current I (A)")

    axs[4].plot(t_hist, dv_hist)
    axs[4].set_ylabel("dV")
    axs[4].set_xlabel("Time (s)")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()

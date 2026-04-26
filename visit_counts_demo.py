import random

try:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Circle
except ImportError:
    plt = None
    Rectangle = None
    Circle = None

from grid_world import GridWorld


def count_state_visits(env, policy, epsilon=0.1, steps=1000, start_state=(0, 0), seed=42):
    """
    根据确定性策略和 epsilon-探索，统计从 start_state 出发在给定步数内每个格子的访问次数。

    规则：
    - 以 1 - epsilon 的概率执行策略动作
    - 以 epsilon 的概率随机选一个动作
    - 每走一步，记录当前所在格子一次访问
    """
    rng = random.Random(seed)
    current_state = (int(start_state[0]), int(start_state[1]))

    if not env.in_bounds(current_state):
        raise ValueError(f"Invalid start state {current_state}: out of grid bounds")

    visit_counts = {s: 0 for s in env.states}
    visit_counts[current_state] += 1

    for _ in range(steps):
        if rng.random() < epsilon:
            action = rng.choice(env.actions)
        else:
            action = policy[current_state]

        next_state, _ = env.get_next_state_and_reward(current_state, action)
        current_state = next_state
        visit_counts[current_state] += 1

    return visit_counts


def render_visit_counts_with_dots(
    env,
    visit_counts,
    folder_path="renders",
    title="State Visit Counts",
    file_name="state_visit_counts",
    dot_color="#0b6aa2",
    dot_min_radius=0.03,
    dot_max_radius=0.20,
):
    """
    访问次数图：数字显示在中部，数字下方加圆点，次数越多圆点越大。
    """
    if plt is None or Rectangle is None or Circle is None:
        raise RuntimeError("matplotlib is required for visualization. Please run: pip install matplotlib")

    w, h = env.width, env.height
    fig, ax = plt.subplots(figsize=(w * 1.2, h * 1.2))

    max_count = max(visit_counts.values()) if visit_counts else 0

    for x in range(w):
        for y in range(h):
            cell = (x, y)

            color = "white"
            if cell in env.forbidden:
                color = "orange"
            if cell == env.target:
                color = "#a6cee3"

            rect = Rectangle((x, y), 1, 1, facecolor=color, edgecolor="black")
            ax.add_patch(rect)

            count = int(visit_counts.get(cell, 0))
            ax.text(x + 0.5, y + 0.42, f"{count}", ha="center", va="center", fontsize=10)

            if max_count > 0:
                scale = count / max_count
                radius = dot_min_radius + (dot_max_radius - dot_min_radius) * scale
                dot = Circle((x + 0.5, y + 0.76), radius, edgecolor=dot_color, facecolor=dot_color, linewidth=0.8)
                ax.add_patch(dot)

    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_xticks([i for i in range(w + 1)])
    ax.set_yticks([i for i in range(h + 1)])
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_title(title)

    plt.tight_layout()

    from pathlib import Path

    out_dir = Path(folder_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{file_name}.png"
    fig.savefig(str(out_path), dpi=160, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def main():
    # 1) 定义一个和原版风格一致的 GridWorld
    env = GridWorld(
        width=5,
        height=5,
        target=(4, 4),
        forbidden=[],
        r_step=0.0,
        r_target=1.0,
        r_forbidden=-1.0,
        r_boundary=-1.0,
        r_stay=0.0,
    )

    # 2) 生成一个随机确定性策略
    policy = env.create_random_deterministic_policy(seed=2026)

    # 3) 先展示策略，方便和访问次数图对照
    env.render(
        Values=None,
        Actions=policy,
        folder_path="renders",
        title="Random Deterministic Policy",
        file_name="policy",
    )

    # 4) 从指定起点出发，用 epsilon-探索统计访问次数
    start_state = (0, 0)
    eps = 1
    visit_counts = count_state_visits(
        env=env,
        policy=policy,
        epsilon=eps,
        steps=10000,
        start_state=start_state,
        seed=2026,
    )

    # 5) 渲染访问次数图
    render_visit_counts_with_dots(
        env=env,
        visit_counts=visit_counts,
        folder_path="renders",
        title=f"State Visit Counts under Epsilon-Exploration (ε={eps})",
        file_name=f"state_visit_counts_{eps}",
        dot_color="#0b6aa2",
        dot_min_radius=0.03,
        dot_max_radius=0.20,
    )

if __name__ == "__main__":
    main()

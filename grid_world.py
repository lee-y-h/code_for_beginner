import random
from pathlib import Path

try:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Circle
except ImportError:
    plt = None
    Rectangle = None
    Circle = None


class GridWorld:
    """
    grid world:
    +----------> x
    |
    |
    |
    v y
    """

    ACTIONS = {
        1: (0, -1),   # up
        2: (0, 1),    # down
        3: (-1, 0),   # left
        4: (1, 0),    # right
        5: (0, 0),    # stay
    }

    def __init__(
        self,
        width: int,
        height: int,
        target,
        forbidden=None,
        start=None,
        r_target=1.0,
        r_boundary=-1.0,
        r_forbidden=-1.0,
        r_step=0.0,
        r_stay=0.0,
    ):
        """
        GridWorld constructor.
        """
        # 网格尺寸
        self.width = width
        self.height = height

        # 终点与障碍物坐标
        self.target = (int(target[0]), int(target[1]))
        self.forbidden = [(int(f[0]), int(f[1])) for f in (forbidden or [])]
        self.actions = list(self.ACTIONS.keys())

        # 各类奖励参数
        self.r_target = r_target
        self.r_boundary = r_boundary
        self.r_forbidden = r_forbidden
        self.r_step = r_step
        self.r_stay = r_stay

        # 全状态空间（所有网格坐标）
        self.states = [(x, y) for x in range(self.width) for y in range(self.height)]

    def in_bounds(self, state):
        # 判断候选状态是否仍在网格内
        return state in self.states

    def is_forbidden(self, state):
        # 判断是否是障碍格
        return state in self.forbidden

    def is_target(self, state):
        # 判断是否是终点
        return state == self.target

    def get_next_state_and_reward(self, state, action):
        """
        Compute the next state and reward for taking action in state.
        """

        if action not in self.ACTIONS:
            raise ValueError(f"Invalid action {action}. Valid actions: {self.actions}")

        # 根据动作得到候选下一状态
        dx, dy = self.ACTIONS[action]
        candidate = (state[0] + dx, state[1] + dy)

        # 撞墙：状态不变，给边界惩罚
        if not self.in_bounds(candidate):
            return state, self.r_boundary

        # 进入障碍：状态不变，给障碍惩罚
        if self.is_forbidden(candidate):
            return state, self.r_forbidden

        # 到达终点：状态变为终点，给终点奖励
        if self.is_target(candidate):
            return candidate, self.r_target

        # stay 动作单独给 r_stay
        if action == 5:
            return candidate, self.r_stay

        # 普通移动
        return candidate, self.r_step

    def create_random_deterministic_policy(self, seed=42):
        """
        随机生成确定性策略：每个状态都分配一个动作。
        """
        # 固定 seed 便于复现实验结果
        rng = random.Random(seed)
        policy = {}
        for s in self.states:
            policy[s] = rng.choice(list(self.ACTIONS.keys()))
        return policy

    def policy_evaluation(self, policy, gamma=0.95, threshold=1e-6, max_iterations=5000):
        """
        迭代法（Iterative Policy Evaluation）计算 V_pi(s)。

        公式：
        V_{k+1}(s) = R(s, pi(s)) + gamma * V_k(s')
        其中 s' 是在确定性环境下执行 pi(s) 后的唯一后继状态。
        """
        # 价值函数初始化：所有状态先设为 0
        v = {s: 0.0 for s in self.states}

        for _ in range(max_iterations):
            # 记录本轮迭代中最大的价值变化量，用于判断是否收敛
            delta = 0.0

            for s in self.states:
                old_v = v[s]
                # 确定性策略：每个状态只有一个动作
                a = policy[s]
                s_next, reward = self.get_next_state_and_reward(s, a)

                # Bellman 期望方程（确定性转移版本）
                new_v = reward + gamma * v[s_next]

                v[s] = new_v
                delta = max(delta, abs(old_v - new_v))

            # 若全状态变化都很小，认为已收敛，提前停止迭代
            if delta < threshold:
                break

        return v

    def render(self, Values, Actions, folder_path="renders", title="GridWorld", file_name=""):
        """
        Render the grid and save as a PNG file.

        - Values: dict[(x,y)] -> state value
        - Actions: dict[(x,y)] -> action (1..5)
        """
        if plt is None or Rectangle is None or Circle is None:
            raise RuntimeError("matplotlib is required for visualization. Please run: pip install matplotlib")

        # 画布大小按网格大小自适应
        w, h = self.width, self.height
        fig, ax = plt.subplots(figsize=(w * 1.2, h * 1.2))

        for x in range(w):
            for y in range(h):
                cell = (x, y)

                # 背景颜色：普通格白色，障碍橙色，终点浅蓝
                color = "white"
                if cell in self.forbidden:
                    color = "orange"
                if cell == self.target:
                    color = "#a6cee3"

                rect = Rectangle((x, y), 1, 1, facecolor=color, edgecolor="black")
                ax.add_patch(rect)

                if Values is not None:
                    v = Values.get(cell)
                    if v is not None:
                        # 在格子中心写状态价值
                        ax.text(x + 0.5, y + 0.5, f"{v:.2f}", ha="center", va="center", fontsize=10)

                if Actions is not None:
                    a = Actions.get(cell)
                    if a in self.ACTIONS and a != 5:
                        # 非 stay 动作画箭头
                        dx, dy = self.ACTIONS[a]
                        ax.arrow(
                            x + 0.5 - 0.15 * dx,
                            y + 0.5 - 0.15 * dy,
                            0.3 * dx,
                            0.3 * dy,
                            head_width=0.12,
                            head_length=0.12,
                            fc="green",
                            ec="green",
                        )
                    elif a == 5:
                        # stay 动作用圆圈表示
                        circ = Circle((x + 0.5, y + 0.5), 0.18, edgecolor="green", facecolor="none", linewidth=1.2)
                        ax.add_patch(circ)

        # 关闭刻度文字，仅保留网格线视觉
        ax.set_xlim(0, w)
        ax.set_ylim(0, h)
        ax.set_xticks([i for i in range(w + 1)])
        ax.set_yticks([i for i in range(h + 1)])
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_aspect("equal")
        # 将 (0,0) 放在左上角，便于和数组索引对应
        ax.invert_yaxis()
        ax.set_title(title)

        plt.tight_layout()

        out_dir = Path(folder_path)
        out_dir.mkdir(parents=True, exist_ok=True)
        if file_name:
            out_path = out_dir / f"{file_name}.png"
        else:
            out_path = out_dir / "grid_world.png"
        # 保存并关闭图像，避免多次运行时占用过多内存
        fig.savefig(str(out_path), dpi=160, bbox_inches="tight")
        plt.close(fig)
        return str(out_path)


def main():
    """
    1) 定义网格/动作/reward，并可视化
    2) 随机生成一个确定性策略并展示
    3) 迭代计算该策略下每个状态的 state-value 并展示
    """
    # 1) 定义环境（网格、目标、障碍、奖励）
    env = GridWorld(
        width=6,
        height=5,
        target=(5, 0),
        forbidden=[(2, 1), (2, 2), (2, 3), (4, 3)],
        r_step=0.0,
        r_target=1.0,
        r_forbidden=-1.0,
        r_boundary=-1.0,
        r_stay=0.0,
    )

    # 图1：仅展示网格属性（无策略、无价值）
    env.render(
        Values=None,
        Actions=None,
        title="Grid Attributes: normal / forbidden / terminal",
        folder_path="renders",
        file_name="grid_world_attributes",
    )

    # 2) 生成随机确定性策略

    # ACTIONS = {
    #     1: (0, -1),   # up
    #     2: (0, 1),    # down
    #     3: (-1, 0),   # left
    #     4: (1, 0),    # right
    #     5: (0, 0),    # stay
    # }
    
    policy = env.create_random_deterministic_policy(seed=2026)

    # policy = {
    #     (0, 0): 4, (1, 0): 4, (2, 0): 4, (3, 0): 4, (4, 0): 4, (5, 0): 5,
    #     (0, 1): 4, (1, 1): 4, (2, 1): 3, (3, 1): 4, (4, 1): 4, (5, 1): 4,
    #     (0, 2): 4, (1, 2): 4, (2, 2): 5, (3, 2): 4, (4, 2): 4, (5, 2): 4,
    #     (0, 3): 4, (1, 3): 4, (2, 3): 5, (3, 3): 4, (4, 3): 5, (5, 3): 4,
    #     (0, 4): 4, (1, 4): 4, (2, 4): 4, (3, 4): 4, (4, 4): 4, (5, 4): 5,
    # }


    # 图2：展示随机确定性策略
    env.render(
        Values=None,
        Actions=policy,
        title="Random Deterministic Policy",
        folder_path="renders",
        file_name="random_deterministic_policy",
    )

    # 3) 在当前策略下做迭代策略评估
    values = env.policy_evaluation(
        policy=policy,
        gamma=0.95,
        threshold=1e-8,
        max_iterations=10000,
    )

    # 图3：展示策略 + 每个网格 state-value
    env.render(
        Values=values,
        Actions=policy,
        title="Policy Evaluation: State Values under current policy",
        folder_path="renders",
        file_name="policy_evaluation_values",
    )


if __name__ == "__main__":
    main()

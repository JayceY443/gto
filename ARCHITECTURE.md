# GTO Poker Strategy Framework

基于 CFR（Counterfactual Regret Minimization）算法的博弈论最优策略训练框架。

## 目录结构

```
gto/
├── src/gto/
│   ├── __init__.py
│   ├── core/                    # 核心类型定义
│   │   ├── __init__.py
│   │   ├── types.py            # Card, Action, GameState, GameConfig
│   │   └── protocols.py        # GameEngine, InfoSetStore 协议
│   │
│   ├── physics/                 # 游戏引擎（规则层）
│   │   ├── __init__.py         # 导出 get_engine()
│   │   ├── base.py             # BaseGameEngine 抽象基类
│   │   ├── deck.py             # Deck 牌组管理
│   │   ├── kuhn.py             # KuhnPoker 实现
│   │   └── leduc.py            # LeducPoker 实现
│   │
│   ├── memory/                  # 存储层
│   │   ├── __init__.py
│   │   ├── infoset.py          # InfoSetData, InMemoryInfoSetStore
│   │   └── persistence.py      # JsonAdapter 持久化
│   │
│   ├── brain/                   # CFR 算法引擎
│   │   ├── __init__.py
│   │   ├── cfr.py              # CFRSolver 核心实现
│   │   └── regret.py           # regret_matching 算法
│   │
│   ├── gym/                     # 训练与评估
│   │   ├── __init__.py
│   │   ├── trainer.py          # Trainer 训练循环
│   │   └── evaluator.py        # Evaluator 策略评估
│   │
│   ├── personality/             # 对手建模
│   │   ├── __init__.py
│   │   └── opponents.py        # OpponentStyle, StyledOpponent
│   │
│   └── cli/                     # 命令行工具
│       ├── __init__.py
│       ├── train.py            # 训练脚本
│       └── play.py             # 对战脚本
│
├── tests/                       # 测试用例
│   ├── __init__.py
│   ├── test_kuhn.py            # Kuhn Poker 测试
│   ├── test_leduc.py           # Leduc Poker 测试
│   ├── test_cfr.py             # CFR 算法测试
│   └── test_evaluator.py       # Evaluator 测试
│
├── pyproject.toml              # 项目配置
├── requirements.txt            # 依赖
└── ARCHITECTURE.md             # 本文档
```

---

## 系统架构

```
┌─────────────────────────────────────────────────────────────────┐
│                          CLI (命令行工具)                        │
│  ┌─────────────┐    ┌─────────────┐                             │
│  │   train.py  │    │   play.py   │                             │
│  └──────┬──────┘    └──────┬──────┘                             │
│         │                  │                                     │
├─────────┼──────────────────┼─────────────────────────────────────┤
│         ▼                  ▼         Gym (训练与评估)            │
│  ┌─────────────┐    ┌─────────────┐                             │
│  │   Trainer   │    │  Evaluator  │  ← exploitability, BR       │
│  └──────┬──────┘    └─────────────┘                             │
│         │                                                        │
├─────────┼────────────────────────────────────────────────────────┤
│         ▼            Brain (CFR 引擎)                            │
│  ┌─────────────┐    ┌─────────────┐                             │
│  │  CFRSolver  │───►│regret_match │                             │
│  └──────┬──────┘    └─────────────┘                             │
│         │                                                        │
├─────────┼────────────────────────────────────────────────────────┤
│    ┌────┴────┐                                                   │
│    ▼         ▼                                                   │
│ ┌──────┐  ┌──────┐                                              │
│ │Memory│  │Physics│                                              │
│ └──┬───┘  └──┬───┘                                              │
│    ▼         ▼                                                   │
│ ┌─────────────────┐  ┌─────────────────┐                        │
│ │ InfoSetStore    │  │   GameEngine    │                        │
│ │ - regret_sum    │  │ - KuhnPoker     │                        │
│ │ - strategy_sum  │  │ - LeducPoker    │                        │
│ │ - persistence   │  │ - (future NLHE) │                        │
│ └─────────────────┘  └─────────────────┘                        │
└─────────────────────────────────────────────────────────────────┘
```

---

## 核心模块详解

### 1. Core（核心类型） - `core/`

#### types.py

```python
@dataclass(frozen=True)
class Card:
    rank: int   # 1=J, 2=Q, 3=K (Kuhn/Leduc)
    suit: int   # 0-3

@dataclass(frozen=True)
class Action:
    type: ActionType  # FOLD, CHECK, CALL, BET, RAISE
    amount: int = 0
    
    def to_key(self) -> str: ...  # 序列化为字符串

@dataclass(frozen=True)
class GameState:
    current_player: int
    pot: int
    history: tuple[Action, ...]
    private_cards: tuple[tuple[Card, ...], ...]
    board_cards: tuple[Card, ...]
    street: int                    # 0=preflop, 1=flop...
    is_terminal: bool
    payoffs: dict[int, float]
    config: GameConfig
```

#### protocols.py

```python
class GameEngine(Protocol):
    num_players: int
    config: GameConfig
    
    def get_initial_state(self) -> GameState: ...
    def get_legal_actions(self, state: GameState) -> list[Action]: ...
    def apply_action(self, state: GameState, action: Action) -> GameState: ...
    def is_terminal(self, state: GameState) -> bool: ...
    def get_payoffs(self, state: GameState) -> dict[int, float]: ...
    def get_info_set_key(self, state: GameState, player: int) -> str: ...
    def iter_initial_states(self) -> Iterator[tuple[GameState, float]]: ...

class InfoSetStore(Protocol):
    def get_or_create(self, key: str, actions: list[Action]) -> InfoSetData: ...
    def update_regrets(self, key: str, regrets: dict[Action, float]) -> None: ...
    def get_current_strategy(self, key: str, actions: list[Action]) -> dict[Action, float]: ...
    def get_average_strategy(self, key: str) -> dict[Action, float]: ...
```

---

### 2. Physics（游戏引擎） - `physics/`

#### KuhnPoker (`kuhn.py`)

最简单的扑克变体，用于验证 CFR 正确性。

| 属性 | 值 |
|-----|-----|
| 牌组 | J, Q, K (3张) |
| 玩家 | 2 |
| 下注 | 1 chip |
| 信息集 | 12 个 |
| 理论 GV₀ | -1/18 ≈ -0.056 |

**信息集格式**: `"{card}:{history}"` → `"K:cb"` 表示持 K，check 后被 bet

#### LeducPoker (`leduc.py`) ✅ 已实现

比 Kuhn Poker 更复杂，包含公共牌。

| 属性 | 值 |
|-----|-----|
| 牌组 | J, Q, K × 2 suits (6张) |
| 玩家 | 2 |
| 轮次 | 2 (preflop + flop) |
| 下注 | Round 1: 2, Round 2: 4 |
| 信息集 | 288 个 |
| 理论 GV₀ | ≈ -0.085 (先手劣势) |

**信息集格式**: `"{card}|{board}:{history}"` → `"K|Q:xbc"` 表示持 K，公共牌 Q，check-bet-call

**关键方法**:
```python
class LeducPoker(BaseGameEngine):
    def iter_initial_states(self) -> Iterator[tuple[GameState, float]]:
        """枚举 30 种发牌情况 (6P2)"""
        
    def iter_initial_states_with_board(self) -> Iterator[tuple[GameState, Card, float]]:
        """枚举 120 种完整发牌 (30 × 4 board cards)"""
        
    def apply_action_with_board(self, state, action, board_card) -> GameState:
        """确定性地应用动作，使用预设公共牌"""
```

---

### 3. Memory（存储层） - `memory/`

#### InfoSetData

```python
@dataclass
class InfoSetData:
    regret_sum: dict[Action, float]    # Σ counterfactual regret
    strategy_sum: dict[Action, float]  # Σ reach_prob × strategy
    
    def get_current_strategy(self) -> dict[Action, float]:
        """通过 regret matching 计算当前策略"""
        
    def get_average_strategy(self) -> dict[Action, float]:
        """计算平均策略（收敛后的最终策略）"""
```

#### InMemoryInfoSetStore

```python
class InMemoryInfoSetStore:
    def __init__(self): 
        self._data: dict[str, InfoSetData] = {}
    
    def get_or_create(self, key, actions) -> InfoSetData: ...
    def update_regrets(self, key, regrets) -> None: ...
    def get_current_strategy(self, key, actions) -> dict[Action, float]: ...
    def get_average_strategy(self, key) -> dict[Action, float]: ...
    def to_dict(self) -> dict: ...
    def from_dict(self, data: dict) -> None: ...
```

---

### 4. Brain（CFR 引擎） - `brain/`

#### CFRSolver (`cfr.py`)

Vanilla CFR 实现，完整遍历博弈树。

```python
class CFRSolver:
    def __init__(self, engine: GameEngine, store: InfoSetStore): ...
    
    def train_iteration(self) -> None:
        """执行一次完整的 CFR 迭代"""
        for state, prob in self.engine.iter_initial_states():
            self._cfr(state, {0: prob, 1: prob})
        self.iteration += 1
    
    def _cfr(self, state, reach_probs) -> dict[int, float]:
        """递归 CFR 核心逻辑"""
        if terminal: return payoffs
        
        strategy = regret_matching(regret_sum)
        
        for action in actions:
            child_value[action] = self._cfr(next_state, updated_reach)
        
        node_value = Σ strategy[a] × child_value[a]
        
        # 更新后悔值
        cf_reach = Π reach_probs[opponents]
        regrets = {a: cf_reach × (child_value[a][p] - node_value[p]) for a}
        store.update_regrets(info_key, regrets)
        
        # 累积策略
        store.update_strategy_sum(info_key, strategy, reach_probs[p])
        
        return node_value
```

#### regret_matching (`regret.py`)

```python
def regret_matching(regret_sum: dict[Action, float]) -> dict[Action, float]:
    """将累积后悔值转换为策略概率分布"""
    positive = {a: max(0, r) for a, r in regret_sum.items()}
    total = sum(positive.values())
    
    if total > 0:
        return {a: r / total for a, r in positive.items()}
    else:
        return uniform_distribution(actions)
```

---

### 5. Gym（训练与评估） - `gym/`

#### Trainer (`trainer.py`)

```python
class Trainer:
    def __init__(self, solver: CFRSolver): ...
    
    def train(self, iterations: int, callback=None, callback_interval=100):
        for i in range(iterations):
            self.solver.train_iteration()
            if callback and i % callback_interval == 0:
                metrics = self._compute_metrics()
                callback(metrics)
```

#### Evaluator (`evaluator.py`)

策略评估器，计算 exploitability 和 game value。

```python
class Evaluator:
    def __init__(self, engine: GameEngine, store: InfoSetStore): ...
    
    def compute_exploitability(self) -> float:
        """计算策略的可剥削性
        
        exploitability = Σ (BR_value[i] - game_value[i])
        
        纳什均衡时 exploitability = 0
        """
        
    def compute_game_value(self) -> dict[int, float]:
        """计算各玩家的期望收益"""
        
    def compute_best_response_value(self, player: int) -> float:
        """计算玩家的最优响应价值
        
        两遍算法:
        1. 累积每个信息集各动作的 CFV
        2. 使用最优动作计算期望值
        """
```

**Best Response 算法流程**:

```
┌─────────────────────────────────────────────────────────────┐
│                    Best Response 计算                        │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  Pass 1: 累积动作价值                                        │
│  ┌─────────────────────────────────────────────────────┐   │
│  │  for each (state, board, prob) in all_deals:        │   │
│  │      traverse(state, board, prob)                   │   │
│  │                                                     │   │
│  │  traverse():                                        │   │
│  │      if BR_player's turn:                          │   │
│  │          for action in actions:                    │   │
│  │              cfv = compute_continuation_value()    │   │
│  │              action_cfv[info_set][action] += cfv   │   │
│  │      else:                                         │   │
│  │          follow opponent's average strategy        │   │
│  └─────────────────────────────────────────────────────┘   │
│                           │                                 │
│                           ▼                                 │
│  Derive BR Strategy: best_action = argmax(action_cfv)      │
│                           │                                 │
│                           ▼                                 │
│  Pass 2: 计算期望值                                         │
│  ┌─────────────────────────────────────────────────────┐   │
│  │  for each (state, board, prob) in all_deals:        │   │
│  │      total += evaluate_with_br(state, board, prob)  │   │
│  │                                                     │   │
│  │  evaluate_with_br():                               │   │
│  │      if BR_player: take best_action               │   │
│  │      else: follow average strategy                 │   │
│  └─────────────────────────────────────────────────────┘   │
│                           │                                 │
│                           ▼                                 │
│  Return: total_br_value                                    │
└─────────────────────────────────────────────────────────────┘
```

---

### 6. CLI（命令行工具） - `cli/`

#### train.py

```bash
# 训练 Kuhn Poker
python3 -m gto.cli.train -g kuhn -i 10000

# 训练 Leduc Poker
python3 -m gto.cli.train -g leduc -i 5000 -o leduc_strategy.json
```

#### play.py

```bash
# 与 AI 对战
python3 -m gto.cli.play -g kuhn -n 10 -s kuhn_strategy.json
```

---

## 验证结果

### Kuhn Poker

| 指标 | 理论值 | 实测值 (10000 iter) |
|------|--------|---------------------|
| GV₀ | -0.0556 | -0.0555 |
| Exploitability | 0 | 0.004 |

### Leduc Poker

| 指标 | 理论值 | 实测值 (2000 iter) |
|------|--------|---------------------|
| GV₀ | ≈ -0.085 | -0.093 |
| Exploitability | 0 | 0.009 |

---

## 进化路线图

### Phase 1: Leduc Poker ✅ 完成

- [x] LeducPoker 引擎实现
- [x] 2 轮下注支持
- [x] 公共牌处理
- [x] Evaluator chance node 支持
- [x] 完整测试覆盖

### Phase 2: 状态抽象 ⬜ 待实现

**目标**：处理 No-Limit Hold'em 的状态空间爆炸

**牌力抽象**：
```python
class HandAbstractor:
    def abstract(self, hand: tuple[Card, Card], board: tuple[Card, ...]) -> int:
        """将手牌+公共牌映射到抽象桶"""
```

**下注抽象**：
```python
BET_SIZES = [0.33, 0.5, 0.75, 1.0, 1.5, 2.0]  # 相对于底池
```

### Phase 3: MCCFR 优化 ⬜ 待实现

**目标**：大型游戏树的高效训练

```python
class MCCFRSolver(CFRSolver):
    """Monte Carlo CFR with External Sampling"""
    
    def _cfr(self, state, reach_probs, traverser):
        if current_player == traverser:
            # 遍历所有动作
            for action in actions: ...
        else:
            # 采样一个动作
            action = sample(strategy)
```

### Phase 4: 实时对战系统 ⬜ 待实现

**架构**：
```
Web UI ◄──WebSocket──► Server ◄──► GameSession (async)
                                        │
                        ┌───────────────┼───────────────┐
                        ▼               ▼               ▼
                   Human Player    AI Player      Human Player
```

### Phase 5: No-Limit Texas Hold'em ⬜ 待实现

**挑战**：
- 状态空间：~10^160 个游戏状态
- 信息集数量：~10^14
- 需要分布式训练

**策略**：
1. 蓝图策略（Blueprint）：粗粒度抽象训练
2. 实时求解（Real-time solving）：对战时精细计算
3. 深度限制求解：限制前瞻深度

---

## 理论基础

### 纳什均衡

在双人零和博弈中，纳什均衡策略满足：
- 没有玩家能通过单方面改变策略获得更高收益
- 是"最优防守"策略，不会被任何对手剥削

### CFR 收敛性

CFR 算法的平均策略以 O(1/√T) 的速率收敛到纳什均衡：

```
exploitability ≤ Δ × |A| × √(|I|) / √T

其中:
- Δ: 最大收益差
- |A|: 动作数
- |I|: 信息集数
- T: 迭代次数
```

### Kuhn Poker 纳什均衡

已知的理论最优策略（α ∈ [0, 1/3]）：

**Player 0**:
- 持 K: bet 概率 = 3α
- 持 Q: 永远 check
- 持 J: bet（诈唬）概率 = α

**Player 1**:
- 持 K: 永远 call
- 持 Q: 被 bet 时 call 概率 = α + 1/3
- 持 J: 永远 fold

**游戏价值**: P0 期望收益 = -1/18 ≈ -0.056

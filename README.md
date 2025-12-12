# Deribit Margin Grid

Deribit 跨投资组合保证金 (Cross Portfolio Margin, XPM) 计算引擎，用于加密货币衍生品风险管理。

## 功能特性

- **保证金计算**: 完整实现 Deribit 官方 XPM 模型的所有保证金成分
  - 最坏情景 (Worst Case Scenario): 风险矩阵 + 扩展表
  - 基差/展期冲击 (Basis/Roll Shock)
  - Delta 冲击 (Delta Shock)
  - 解耦冲击 (Decoupling Shock)
- **权益计算**: 支持现货、期权、期货、永续合约的组合权益计算
- **发行人风险**: 自动处理 XRP (20%)、SOL (100%)、StETH (15%) 的 haircut
- **场景分析**: 支持自定义现货/波动率冲击场景
- **T+n 预测**: 计算期权到期后的预期权益和保证金
- **API 验证**: 与 Deribit 实时数据对账
- **Slack 告警**: 自动发送保证金预警通知

## 支持的产品

| 产品类型 | 说明 |
|---------|------|
| Cash | 现货持仓 |
| VanillaOption | 欧式期权 |
| Future | 交割期货 |
| Perpetual | 永续合约 |
| CashFlow | 现金流 |

## 支持的货币

- **基础货币**: BTC, ETH, SOL, USDC, MATIC, XRP
- **交易对**: BTC-USD, ETH-USD, SOL-USDC, MATIC-USDC, XRP-USDC 等

## 安装

### 依赖要求

- Python >= 3.10
- 内部库: `quant`, `opb`, `util` (需单独安装)

### 安装步骤

```bash
# 克隆项目
git clone <repository-url>
cd test-grid

# 创建虚拟环境
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

# 安装核心依赖
pip install -r requirements.txt

# 安装开发依赖 (可选)
pip install -r requirements-dev.txt
```

## 使用方法

### 命令行运行

```bash
# 基本运行
python deribit_grid.py

# 指定 Slack 频道
python deribit_grid.py \
    --alert_channel alerts \
    --tracking_channel tracking \
    --error_channel errors

# T+8h 预测报告
python deribit_grid.py --time_bump 8h

# 调整容差和日志级别
python deribit_grid.py --tolerance 0.15 --log_level DEBUG
```

### 命令行参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--alert_channel` | test-orbit | Slack 告警频道 |
| `--tracking_channel` | test-orbit | 结果追踪频道 |
| `--error_channel` | test-orbit | 错误通知频道 |
| `--time_bump` | None | T+n 时间偏移 (如 '8h', '1d') |
| `--tolerance` | 0.1 | API 验证容差 (10%) |
| `--log_level` | INFO | 日志级别 (DEBUG/INFO/WARNING/ERROR) |

### 作为模块导入

```python
from deribit_margin_grid import (
    get_deribit_grid_texts,
    calculate_equity,
    calculate_margin,
    MarginResult,
    MarginResults,
    Scenario,
)

# 获取保证金网格和告警
text, alert_msg = get_deribit_grid_texts(
    setting_name="deribit",
    time_bump=None,
    tolerance=0.1
)

print(text)
if alert_msg:
    print("ALERT:", alert_msg)
```

## 项目结构

```
test-grid/
├── __init__.py              # 模块导出
├── deribit_grid.py          # 核心计算引擎
├── exchange_grid_util.py    # 工具函数和数据结构
├── pyproject.toml           # 项目配置
├── requirements.txt         # 核心依赖
├── requirements-dev.txt     # 开发依赖
├── .gitignore
├── README.md
└── tests/
    ├── __init__.py
    ├── conftest.py          # 测试 fixtures
    ├── test_deribit_grid.py
    └── test_exchange_grid_util.py
```

## 配置

项目配置存储在 MongoDB 中，配置结构如下：

```javascript
{
  "name": "deribit",
  "kind": "MARGINS_GRID",
  "ccys": {
    "BTC": ["BTC-USD"],
    "ETH": ["ETH-USD"],
    "SOL": ["SOL-USDC"]
  },
  "md_name": "prod",
  "n_sim": 100000,
  "spot_shocks": [-0.15, -0.05, 0, 0.05, 0.15],
  "vol_shocks": [-0.3, 0, 0.3],
  "spots_vols": [],
  "liquid_threshold_spot": 0.1,
  "margin_discount": 0.95
}
```

## 保证金计算方法

### 1. 最坏情景 (Worst Case Scenario)

```
Position IM = max(Risk Matrix, Extended Table)
```

- **风险矩阵**: 9 个现货冲击 (Bucket -4 到 +4) × 3 个波动率冲击
- **扩展表**: 8 个极端现货冲击 (-66% 到 +500%)，含波动率上升

### 2. 基差冲击 (Basis Shock)

```
Roll Shock = max(Minimum Roll Shock, |Annualised Roll Shock|)
```

按基础货币计算，考虑各到期日的 Net Notional Delta。

### 3. Delta 冲击 (Delta Shock)

```
Delta Shock = min(max(delta - threshold, 0) × increment, max_delta_shock)
```

按货币对计算，仅对超过流动性阈值的 Delta 收取。

### 4. 解耦冲击 (Decoupling Shock)

```
Decoupling Shock = Σ(单币种最坏PNL) - 组合最坏PNL
```

捕捉跨货币的相关性收益。

### 5. 维持保证金

```
Maintenance Margin = Initial Margin × mm_factor (通常 0.8)
```

## 测试

```bash
# 运行所有测试
pytest tests/ -v

# 运行测试并生成覆盖率报告
pytest tests/ -v --cov=. --cov-report=html

# 仅运行特定测试
pytest tests/test_deribit_grid.py -v
```

## 开发

### 代码风格

```bash
# 格式化代码
black .

# 检查代码风格
ruff check .

# 类型检查
mypy deribit_grid.py exchange_grid_util.py
```

### 清除缓存

```python
from deribit_margin_grid import clear_pme_cache

# 清除 PME 参数缓存，强制重新获取
clear_pme_cache()
```

## 输出示例

```
[deribit-xpm] MM Grid for Deribit Options ('000 USDC)

              equity                    margin
         V -30%  V +0%  V +30%    V -30%  V +0%  V +30%
S +15%    1,250  1,180  1,120       980    950    920
S +5%     1,320  1,250  1,180     1,050  1,020    990
S +0%     1,350  1,280  1,210     1,080  1,050  1,020
S -5%     1,380  1,310  1,240     1,110  1,080  1,050
S -15%    1,450  1,380  1,310     1,180  1,150  1,120
```

## 参考文档

- [Deribit Cross Portfolio Margin Guide](https://static.deribit.com/files/CrossPortfolioMarginGuide.pdf)
- [Deribit API Documentation](https://docs.deribit.com/)

## License

Proprietary - Orbit Trading

# M1 迁移验收记录：适配层迁入 replay-budget（隔离环境）

日期：2026-12-15 ｜ 状态：**368 + 33 全绿**（六镜头已评审，本版按评审补正）

## 1. 冻结证据（可跨机复核）

**冻结源提交（完整 SHA）**：`6cc9fe29cf11291bf75717bfdede361a5b1f628b`
注意：该提交**不在 master 祖先链**上，后被 rebase 为 `35023a3`；本记录以**逐文件 SHA-256 + 模式**为准，不以「rebase 后字节相同」作通过依据。

| 文件 | SHA-256（内容） | Git 模式 |
|---|---|---|
| `__init__.py` | `9d5158a0966fdc159f3f26902a3fa59e0a1a2a66bf23c6d44b938f6f11cb72bc` | 100644 |
| `_compactor.py` | `77fbc3502bea6c6d5eec68f88dc5dc3d3b58625ff075fc8c1aff635fe9e29f16` | 100644 |
| `plugin.yaml` | `b35bb85c60407a86e342efd84688350392da9902d6ae4c64d83a3d1d621e940d` | 100644 |
| `install.py` | `42cb833877e9394b1485e10c5ec9d57556bf9cdf7ad63bb97853055eb685eb02` | 100644（磁盘 755，执行位已单独验收） |

复核命令：`git show 6cc9fe2:plugins/xingchi_turn_cap/<file> | sha256sum`，与上表逐项一致。

**额外随迁文件及来源**：
- `conftest.py`：来自**后续提交 `80e190f`**（make test fixtures importable in sanitised runs），**不在 `6cc9fe2` 内**，为让测试入口可复现而补入，内容与该提交逐字节一致。
- `run_tests.sh`、`yaml_fixture.py`、`_fixtures/drift_lib/`、9 个测试模块：与冻结基线一致；`test_turn_cap.py` 仅第 16、820 行路径常量改动（见 §4）。

## 2. 验收结果

| 项 | 结果 |
|---|---|
| 适配层测试 | **368 passed / 0 failed / 0 skipped / 0 xfail / 0 deselected** |
| 核心库测试 | **33 passed** |
| 真实 hermes 对照 | `test_upgrade_safety` 在真实 hermes 环境 **24 passed**，证明适配层的失败仅来自隔离环境缺件 |

## 3. 依赖声明（换机必读）

- **`replay_budget` 是硬依赖**（`_compactor.py` 顶层 import，无 try 兜底）。本机由 venv 的 `__editable__.replay_budget-0.1.0.pth` 提供，指向 `/home/houminxi/code/replay-budget/src`。**换机必须让 `replay-budget/src` 在 PYTHONPATH 上**，否则 201 failed / 21 errors。`run_tests.sh` 已加显式检查。
- **`hermes-agent` 符号链接**：指向真实 hermes-agent 检出，供 `agent.*`、`persistence` 及 55 个 bundled 插件解析。**绝对路径、目标未固定**——换机需重指到本机的 hermes-agent 检出，这是已知的宿主依赖，M2 的接管方案要处理。

## 4. 测试身份对应

- 368 用例节点 ID 与冻结基线排序后逐一相同；**699 条 assert 表达式多重集完全相同**（六镜头 AST 比对）。
- 仅 `test_turn_cap.py` 两处路径常量改动：第 16 行 `load_plugin`、第 820 行 `directory`（`test_engine_loads...`），均改为相对测试文件自身定位，**不含任何 assert 改动**。`native_plugin_manager` 与 `test_policy_wiring.py`、`test_upgrade_safety.py` **零改动**。

## 5. 跑法（隔离、不弄脏树）

```bash
SCRATCH=$(mktemp -d)
HERMES_DISABLE_LAZY_INSTALLS=1 \
HERMES_HOME="$SCRATCH" \
PYTHONPATH=/home/houminxi/code/replay-budget/src:/home/houminxi/code/hermes/hermes-agent \
~/code/hermes/hermes-agent/venv/bin/python -m pytest adapters/hermes/plugins/xingchi_turn_cap -q
```

**注意**：`HERMES_HOME` 不要指向适配层或常驻仓根——真实 `hermes_cli` 会在其中写 `SOUL.md`、`backups/`、`cache/`、`auth.lock`。用临时目录，或在 `.gitignore` 中排除这些产物。

## 6. 四条坑（实测成立）

1. **懒加载吞进程**：缺模块时 hermes 重启解释器做懒安装，把 pytest 静默吃掉（rc=1、零输出）。必须 `HERMES_DISABLE_LAZY_INSTALLS=1`。
2. **插件需显式启用**：无 `config.yaml` 时插件被发现但未启用、中间件为 0（报 `KeyError: 'llm_execution'`）。补 `plugins.enabled: [xingchi-turn-cap]`（**必须用 manifest 名，不是目录名**）。
3. **布局须含 `hermes-agent`**：部分测试把 `PYTHONPATH` 指向 `parents[2]/hermes-agent`，缺它则 `ModuleNotFoundError: persistence`。
4. **`replay_budget` 依赖**：见 §3，换机最易漏的一项。

## 7. 尚未完成（如实记录，不冒充已验收）

- **注入集未随迁**：`adapters/hermes/tests/injection/` 及红绿回执未交付；本记录不据此声称「注入用例仍命中原断言」。
- **未入 CI**：workflow 的 `pyproject testpaths=["tests"]` 目前只收集 33 个核心用例，368 适配层用例尚未进 CI。
- **AST 边界检查、`HERMES_CORE` 测试入口**等 v4 列项未落地。
- 授权状态：v4 规格头部为「Draft v4，未授权实施」，本记录是**已完成的工程事实与评审补正**，不视为对 v4 全文的放行。

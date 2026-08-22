# CFG-OPD：当前实现、数学定义与运行约定

本文档描述仓库**当前可执行实现**，以 `train/configs/verl_cfg_opd.yaml`、
`train/trainers/cfg_opd_agent.py` 和
`train/trainers/cfg_opd_distillation.py` 为准。它替代此前将正/负条件写入
system prompt 的设计说明；该旧设计不再是训练主链路。

## 1. 目标

CFG-OPD（Classifier-Free Guidance On-Policy Distillation）训练一个带 LoRA 的
学生策略。学生对数学题进行 on-policy rollout；冻结教师为该轨迹提供稀疏
top-k token 分布；正确轨迹执行普通 OPD，错误且不确定的 token 执行带负向
条件的 CFG 蒸馏。

本项目借鉴 MTI（*Less is More: Improving LLM Reasoning with Minimal
Test-Time Intervention*）的核心局部干预语义：负向条件加在**当前解码前缀的
末尾**，而不是改写整道题的 system/user prompt。

学生与教师分别为：

| 角色 | 当前默认权重 | 是否训练 |
| --- | --- | --- |
| Student / actor / rollout | `models/DeepSeek-R1-Distill-Qwen-1.5B` | 是，仅 LoRA |
| Teacher | `models/Skywork-OR1-Math-7B` | 否，冻结 vLLM 推理 |

“positive / negative teacher”是同一个逻辑教师在两种条件下的分布，不是两种
不同教师知识。当前 8 卡配置启动该 7B 教师的两个相同 vLLM 副本，各占一张
GPU；一个 rollout 轨迹固定路由到其中一个副本，使正向与负向条件共享该副本
的 prefix KV cache，不同轨迹再在两个副本间负载均衡。

## 2. 训练主链路

唯一的生产启动链路为：

```text
scripts/train.sh
  -> python -m train.verl_entry
  -> 导入 train.trainers.cfg_opd_distillation（注册扩展）
  -> VERL main_ppo
  -> CFGOPDRLHFDataset（字符串题目转 Qwen chat messages）
  -> CFGOPDAgentLoop / AgentLoopWorker hook（rollout、验题、教师 trace）
  -> VERL FSDP2 actor（CFG-OPD 稀疏 reverse-KL loss）
  -> LoRA checkpoint / console / W&B
```

核心文件及职责：

| 文件 | 职责 |
| --- | --- |
| `train/configs/verl_cfg_opd.yaml` | 生产 Hydra/VERL 配置、资源布局与超参数 |
| `train/verl_entry.py` | 设置项目根目录、预先注册 CFG-OPD 扩展、进入 VERL |
| `train/data_adapter.py` | 将 parquet 中的字符串 `prompt` 转成 chat messages |
| `train/trainers/cfg_opd_agent.py` | 采样后收集正向教师 trace、MTI mask、负向 prefix trace |
| `train/trainers/cfg_opd_distillation.py` | 注册 VERL top-k loss，计算 CFG-OPD reverse-KL 和指标 |
| `data/cfg_opd_reward.py` | 将答案检验转为 0/1 outcome reward |
| `data/verifier.py` | 保守的 boxed/LaTex/SymPy 数学等价判定 |
| `data/prepare_cfg_opd.py` | 从本地 DAPO parquet 生成训练/验证 parquet |
| `scripts/export_lora_adapter.sh` | 将 VERL FSDP LoRA checkpoint 导出为 PEFT adapter |

`train/run_train.py`、`train/configs/cfg_opd.yaml` 与 `train/core/` 是保留的
框架无关/兼容接口，用于算法单测或外部自定义 driver；它们**不是**
`scripts/train.sh` 所走的生产 VERL 链路。不要把旧配置中的 batch、rollout 或
logging 字段误当成当前训练配置。

## 3. 数据与 outcome check

训练数据由 `data/processed/train.parquet` 与 `data/processed/val.parquet`
提供，当前 schema 的关键字段是：

```text
prompt: string
ground_truth: string
data_source: string
```

`CFGOPDRLHFDataset` 使用 `PromptBuilder().student_messages(prompt)` 生成正常
的 Qwen 对话。学生在此 prompt 上 rollout。`compute_score` 调用
`MathAnswerVerifier.is_correct`，返回严格的 `1.0`（正确）或 `0.0`（其余）。
VERL 将该分数写入 response 末位的 `rm_scores`。

验证器优先取最后一个平衡的 `\\boxed{...}`，然后支持常见分数、根式、幂、
`pi` 和乘法的保守 LaTex→SymPy 等价判断。无法安全解析的答案判为错误；这
避免了宽松解析造成假阳性，但意味着有格式异常时可能产生假阴性。

重新准备数据：

```bash
conda activate aig
bash scripts/prepare_data.sh
```

默认读取本地
`data/train/dapo-math-17k-processed/en/train-00000-of-00001.parquet`；可用
`bash scripts/prepare_data.sh --help` 查看覆盖参数。

## 4. CFG-OPD 的实际数学定义

令正常 chat prompt 为 `c`，学生 rollout 为
`y = (y_1, ..., y_T)`。对 response 第 `t` 个 token，正常教师条件为：

```math
P_T^+(v | c, y_{<t})
```

错误轨迹的 MTI 负向条件为：

```math
P_T^-(v | c, y_{<t}, OUTPUT ERROR)
```

其中 `OUTPUT ERROR` 是 YAML 中
`distillation.cfg_opd_prompts.negative` 的 tokenized 临时 suffix。它不进入
正常 prompt、不进入学生 rollout，也不影响正向教师 trace。当前默认值是：

```yaml
distillation:
  cfg_opd_prompts:
    negative: OUTPUT ERROR
```

对正确轨迹，所有有效 response 位置直接使用 `P_T^+`。

对错误轨迹，先根据当前学生策略的熵选出 response 中 top-q 的不确定位置
`M`。默认 `q = 0.3`。仅对 `t ∈ M` 计算 CFG 目标；其它位置保持正向教师
目标。对可观测的正向 top-k token，使用：

```math
\Delta_t(v) = \log P_T^+(v) - \log P_T^-(v)
P_{CFG}(v) \propto P_T^+(v) \exp(\gamma \Delta_t(v)), \quad t\in M
```

默认 `gamma = 0.5`。当负向 trace 中没有某个正向 top-k token 时，该 token
的 `Δ` 设为零，而不是猜测一个极端值。正确轨迹、错误轨迹的非触发位置以及
top-k 外的尾部，都保持正向教师目标。

最终 actor 优化的是 response token 上的 reverse-KL：

```math
D_{RKL}(P_S || P_{target})
= \sum_v P_S(v)[\log P_S(v)-\log P_{target}(v)]
```

当前实现没有 value critic、GAE、task-reward 加权或 policy-gradient 项；
outcome reward 只用来选择普通 OPD 还是选择性 CFG-OPD。

## 5. MTI 对齐方式与工程近似

### 与 MTI 相同的语义

1. 正向分布来自正常 decode prefix `c + y_<t`。
2. 负向分布来自临时 prefix `c + y_<t + OUTPUT ERROR`。
3. cue 不会写入正常生成状态。
4. 只在高熵位置使用负向干预；`cfg_mti_mask` 在请求负向 trace 前计算，并
   原样传到 actor loss，actor 不会重新选择另一套位置。

### 当前 VERL/vLLM 接口下的实现

VERL 的公共 teacher client 提供 prompt top-k log-probs，未暴露可由 Python
安全持有/复制的 KV handle。因此错误轨迹执行以下流程：

1. 正向教师正常 trace 与学生 top-k 熵 trace 并发请求；为该轨迹生成稳定的
   `cache_session_id`。
2. 用学生 response 熵的 top-q 位置形成 `cfg_mti_mask`。
3. 仅对 mask 内的 token `y_t`，以相同 `cache_session_id` 向同一 teacher
   vLLM 副本请求
   `c + y_<t> + OUTPUT ERROR + y_t`。
4. 从 cue 后预测 `y_t` 的 prompt-logprob row 取 `P_T^-`，并替换该位置的
   negative trace；未选位置直接复用 `P_T^+`。

VERL 的 sticky load balancer 因相同 session 将这些请求固定到同一 vLLM
副本；配置显式启用 `enable_prefix_caching: true`。因此 vLLM 会复用正常
trace 已经计算且块对齐的 prefix KV，而不是为每条 suffix 从题目开头完整
prefill。当前代码不直接持有或复制私有 KV handle：这是 vLLM 版本稳定、并发
释放安全的 cache-level 复用方式。未对齐的最后一个 cache block 仍可能需要
重新计算。

熵和教师分布均为 top-k 加一个 tail bucket 的精确分区 KL，而不是完整词表
KL：

- `entropy_topk: 100` 用 top-k 概率和剩余概率质量估计学生熵来选择 MTI mask；
- `topk: 100` 仅对正向教师 top-k 施加 CFG delta；
- 未报告词表概率被合并为一个 tail bucket，并保留正向教师尾部质量，避免
  将 top-k 重新归一化造成目标漂移。

因此，负向条件构造与触发位置传输符合 MTI 思想；top-k 熵门控和无显式 KV
句柄是为现有 VERL/vLLM API 做出的可控工程近似。

## 6. 默认 8×L40S 资源布局

`train/configs/verl_cfg_opd.yaml` 的默认单机布局：

| GPU | 服务 |
| --- | --- |
| 0–5 | 6 个 FSDP2 actor rank，以及学生 vLLM rollout 生命周期 |
| 6–7 | 同一 Skywork-OR1-Math-7B 的两个 vLLM 副本；按轨迹 sticky 路由 |

关键默认值：

```yaml
data.train_batch_size: 24
actor_rollout_ref.actor.ppo_mini_batch_size: 24
actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu: 1
actor_rollout_ref.rollout.max_response_length: 1024
distillation.n_gpus_per_node: 2
trainer.n_gpus_per_node: 6
trainer.parameter_sync_step: 1
```

`parameter_sync_step: 1` 很重要：CFG-OPD 直接对一批 on-policy rollout 做一
次蒸馏更新，不沿用 PPO 默认的多次切分/重复同步。教师 vLLM 的
`negative_max_concurrency: 8` 是负向 suffix 请求的并发上限；长 response
或高 `entropy_quantile` 会明显增加这些请求数量，应在确认显存与吞吐后再调大。

## 7. 日志、checkpoint 与评测

VERL logger 默认启用 `console` 和 `wandb`：

```yaml
trainer:
  project_name: cfg-opd
  experiment_name: cfg-opd-l40s-8gpu
  logger: [console, wandb]
```

若未设置 `WANDB_API_KEY` 且未显式设置 `WANDB_MODE`，`scripts/train.sh` 会
自动使用 `WANDB_MODE=offline`；之后可在保存的 W&B run 目录执行 `wandb sync`。

自定义训练指标：

| 指标 | 含义 |
| --- | --- |
| `cfg_opd/cfg_trigger_ratio` | 有效 response token 中真正采用 CFG 的比例 |
| `cfg_opd/avg_student_entropy` | 有效 response token 的学生熵均值 |
| `cfg_opd/avg_kl_divergence` | 有效 response token 的 CFG-OPD reverse-KL 均值 |

checkpoint 位于 `results/train/cfg_opd/checkpoints`，默认每 100 步保存，最多
保留 3 个 actor checkpoint。`save_lora_only: true` 确保仅保存可训练的 LoRA
参数。导出为标准 PEFT adapter：

```bash
bash scripts/export_lora_adapter.sh \
  results/train/cfg_opd/checkpoints/global_step_100/actor \
  results/train/cfg_opd/adapters/step_100
```

评测配置为 `eval/configs/eval_benchmark.yaml`。先将 `adapter_path` 设为导出
目录下的 `lora_adapter`，再运行：

```bash
bash scripts/evaluate.sh
```

结果写入 `results/bench/<benchmark>.json`。

## 8. 环境、准备与启动

项目默认使用已有 `aig` conda 环境。该环境需要 CUDA 可用的 PyTorch、VERL、
Ray、vLLM、FlashAttention、Transformers、datasets、pyarrow、SymPy 与 W&B；
`scripts/setup_aig_verl.sh` 用于从已有 `aig` 环境完成项目依赖适配。

```bash
conda activate aig
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"

# 若尚未生成 data/processed/train.parquet 与 val.parquet
bash scripts/prepare_data.sh

# 生产训练（8 卡默认配置）
bash scripts/train.sh
```

常用 Hydra 覆盖示例：

```bash
# 两步 smoke run；仍会使用当前的 GPU 拓扑
bash scripts/train.sh trainer.total_training_steps=2 trainer.experiment_name=cfg-opd-smoke

# 在线同步 W&B
WANDB_API_KEY=... bash scripts/train.sh trainer.experiment_name=cfg-opd-run-001

# 调整指导强度或触发比例
bash scripts/train.sh \
  distillation.distillation_loss.cfg_gamma=0.7 \
  distillation.distillation_loss.cfg_entropy_quantile=0.2
```

启动前应确认：8 张 L40S 均空闲；`data/processed/{train,val}.parquet` 与两个
本地模型目录存在；`aig` 环境中的 VERL API 与仓库 `third_party/verl` 对应；
以及 W&B 选择 online 或 offline 模式。基础项目测试可执行：

```bash
PYTHONNOUSERSITE=1 /home/liuzihang/anaconda3/envs/aig/bin/python -m pytest tests -q
```

## 9. 可替换边界与已知限制

- `train/core/` 保持纯 PyTorch，可用于比较 vanilla OPD 或单独研究 loss；生产
  VERL 扩展只依赖 `cfg_opd_agent.py` 与 `cfg_opd_distillation.py`。
- 更换负向 cue、`gamma`、触发比例、top-k 或并发度只需改
  `train/configs/verl_cfg_opd.yaml`，无需修改训练器。
- 更换学生/教师模型前必须确认二者 tokenizer/vocabulary 与 chat template 对齐；
  当前本地 Qwen 系列模型满足这一前提。
- 当前 verifier 是保守的 outcome check，不是完整符号数学证明器；应在新数据
  分布上抽样审查其 false negative/false positive。
- 错误且高熵的长轨迹会产生多条 negative suffix 请求，是本算法主要的额外
  rollout 时间来源。当前同副本 sticky 路由与 vLLM prefix cache 已避免重复的
  完整前缀 prefill；降低 `cfg_entropy_quantile`、响应长度，或未来接入公开的
  KV-handle API，可进一步提高吞吐。
- 单元测试覆盖核心数据传输、token-prefix 条件和稀疏 loss；第一次切换模型、
  VERL/vLLM 版本或集群配置时，仍应先执行短的多 GPU smoke run，再开始长训。

# SI252 项目执行计划

**项目**：Learning to Agree on a Plan for Collaborative Reasoning with Small Language Models  
**周期**：2026-12-16 → 2027-01-10 22:59（最终提交）  
**状态**：2026-12-16；从 proposal 起步  
**计划语言**：中文；**最终报告/slides**：英文  
**依据**：`Course_project.md`、`Project Proposal.md`、`Project_Guide.md`

---

## 0. 先看这一页

- **总目标**：1 月 10 日前交付一个“有因果对照、有一个 RL、有理论/仿真”的课程项目。
- **核心保留**：三路对照（各自选 / 直接给同一份 / 确认同一份）+ 同预算独立基线 + 单个大模型基线 + 一个 RL。
- **主动砍掉**：什么时候开始交流、消息级 credit assignment、第二阶段 RL、异质 RL（除非有余量）。
- **关键路径**：先跑通协议（不训练）→ 主推理对照 → 一个 RL。**不要一上来写 GRPO。**
- **第一个硬门槛**：12/22 前，50–100 题 pilot 跑通，解析成功率 ≥90%；否则不扩规模。
- **已完成（12/16）**：repo + commit `d36026a`、协议 spec v0、TA/范围确认；现在进入 12/17：云 GPU/下载测试（T2）+ 数据（T3）。
- **唯一待确认的数**：云 GPU 预算上限。本计划按 **¥300–600** 假设；最低 **¥150** 也有对应方案。请尽快定上限。
- **范围已确认（12/17）**：按现有设定进行——主实验同底座两实例、异质只做消融；两节点网络。

---

## 1. 目标、范围与成功标准

### 1.1 研究问题

> 在相同算力和通信预算下，两个小模型能否通过“各自思考 → 双向交流 → 确认同一份解题计划 → 各自执行”，把各自发现的有用推导合成一份双方都能执行的计划，从而超过同预算独立续解和常规辩论？强制确认同一份计划是在帮它们，还是让它们更容易一起犯错？

### 1.2 必须做 / 应该做 / 可选 / 主动砍

| 级别 | 内容 | 说明 |
|---|---|---|
| **必须做（Must-have）** | 协议 v1：独立思考、双向交流、共同计划、同时确认、各自执行；最多两轮；超时处理 | 没有它就没有项目 |
| **必须做** | 同预算独立基线 C1b（N 次采样 + 多数/自洽，或等 token 的长 CoT） | 排除“只是多算了” |
| **必须做** | 三路对照：C2 各自选计划 / C3 直接给同一份 / C4 确认同一份；同一份讨论记录分叉 | 项目的核心因果设计 |
| **必须做** | C4 主实验：300 题（最低 200；500 为上限目标） | 主结果 |
| **必须做** | 单个大模型基线 C5（7B，24GB 用 4-bit）+ 准确率–成本曲线 | 课程核心问题 |
| **必须做** | 异质推理消融 C6：不同底座两模型，100–200 题；至少 C4 vs. 同质 C4 | 课程“异质”要求 + 条件分析 |
| **必须做** | RL 第一阶段：SFT 冷启动（如需）+ GRPO/策略梯度；200–500 训练题；200–300 评测题 | “一个 RL” |
| **必须做** | 理论：\(p,r,h\) 分解 + 净收益阈值 + 仿真 | 课程要求 |
| **必须做** | 代码 + 英文报告 + 10–20 页英文 slides + 贡献表 | 最终交付 |
| **应该做（Should-have）** | 同预算基线的两个版本（长 CoT / N 采样）都跑 | 对照更强 |
| **应该做** | RL 基线：普通单模型解题 RL vs. 辩论 RL | 回答“学的是协作还是解题” |
| **应该做** | 2 个种子跑 C2–C4 的 200 题子集 | 估方差 |
| **应该做** | 机制案例：20–30 条轨迹里找“独有发现进入计划并被使用”的例子 | 报告的说服力 |
| **可选（Stretch）** | 什么时候开始交流 | 明确砍掉，时间够才加 |
| **可选** | 消息替换 / 消息级 credit assignment | 明确砍掉，时间够才加 |
| **可选** | RL 第二阶段（纳入独立思考） | 第一阶段跑通后再考虑 |
| **可选** | 异质 RL（两个 LoRA） | 异质推理消融已够 |
| **可选** | AIME/AMC/OOD 测试集、更多种子、第三个模型 | 有余量再说 |
| **主动砍** | 更大网络（3+ 节点）、开放式任务、人类评测、依赖 API judge 的指标 | 不在本课设范围 |

### 1.3 成功标准

不是“小模型网络必须打败 7B”，而是：

1. **12/22**：协议端到端跑通；50–100 题 pilot；解析成功率 ≥90%；C2/C3/C4 都有结果。
2. **12/29**：主推理结果完成：C1b、C2、C3、C4、C5（至少 200–300 题）；\(p,r,h\) 分解；一张主表 + 一张准确率–成本图。
3. **01/05**：至少一个 RL 跑完并有训练前后对照；如果没有提升，有明确的失败分析（奖励方差、格式、数据难度、奖励黑客）。
4. **01/09**：报告、slides、代码、贡献表齐备；内部冻结。
5. **01/10 18:00**：最终检查完成；22:59 前提交。

### 1.4 不做什么

- 不训练大模型；不从头预训练；不做通用聊天机器人。
- 不做最终答案投票/辩论的对比（那是 “Voting or Consensus?” 的问题；我们做计划共识）。
- 不依赖 OpenAI/DeepSeek API；没有 API 也能完成。
- 不做人类评测（数学答案用自动验证；机制分析靠人工读轨迹 + case study）。
- 不扩展到 3 个以上节点；两模型是最小双向共识单元，报告里作为 scope 说明。

### 1.5 MVP（最低可交付）

如果只剩两周：

- 200–300 题：C1b、C2、C3、C4 + 7B 基线。
- \(p,r,h\) + 仿真。
- RL 第一阶段在 200 题上跑一个小 run（即使结果弱）。
- 报告 + 10–12 页 slides + 代码。

---

## 2. 约束、假设与待确认

### 2.1 已知约束（来自你的回答）

- **起点**：只有 proposal，没有代码、没有 pilot、没有既定模型/数据/框架。
- **算力**：本地只有 CPU；需要租云 GPU。
- **网络/API**：Hugging Face 需要代理；**没有可用的强模型 API**。
- **团队**：3 人；每人每周 8–15 小时；大家较忙，目前打算轮转着做。
- **TA**：还没问“同底座主实验 + 异质消融”“两模型网络”是否满足要求。
- **时间**：2026-12-16 → 2027-01-10 22:59。
- **计划偏好**：中文计划；报告/slides 英文；要周级里程碑 + 任务/负责人/交付物/验收 + 风险表 + 每日任务 + TODO/Doing/Done 看板。
- **取舍**：保三路对照 + 大模型基线 + 一个 RL；砍时机/消息级。

### 2.2 本计划的假设

| 假设 | 值 | 如果不对 |
|---|---|---|
| 云 GPU 预算 | ¥300–600（最低 ¥150） | 用 16–24GB、1.5B、200 题、2 rollouts 的最低方案；或学校集群 |
| 云 GPU | 单张 24GB（4090/3090）为主 | 48GB 更好；16GB 可跑 1.5B，但 batch 更小 |
| 主模型 | Qwen2.5-Math-1.5B-Instruct | 若下载失败，用 Qwen2.5-1.5B-Instruct 或 ModelScope 版本 |
| 异质模型 | Llama-3.2-3B-Instruct 或 Phi-3.5-mini-instruct；降级 SmolLM2-1.7B-Instruct | 用 Qwen2.5-3B-Instruct（同族不同规模，注明局限） |
| 大模型基线 | Qwen2.5-Math-7B-Instruct（24GB 用 4-bit） | 用 7B-Instruct 量化版；再不行用 3B，明确标注 |
| 教师（SFT 冷启动） | 同一 7B 模型；没有 API | 手写 20 个示范 + few-shot；或用 1.5B best-of-N 轨迹 |
| 测试集 | MATH-500；pilot 100 题；主实验 200–300 题，上限 500 | 按预算削减；不要污染 |
| 训练集 | DeepScaleR/OpenR1-Math 子集，按底座通过率 20%–60% 筛 | 用 MATH train/更易子集 |
| RL 框架 | 轻量自写 GRPO/策略梯度；有余力用 verl | 退回 REINFORCE/组内均值，或 best-of-N SFT（如实写） |
| 报告/slides | 英文 | 按老师要求调整 |

### 2.3 待确认

| 决策 | 负责人 | 截止 | 默认 | 影响 |
|---|---|---|---|---|
| 云 GPU 预算上限 | P1 | 12/17 | ¥300–600 | 决定模型/题量/rollout 数 |
| TA 对异质/两节点的答复 | P1 | 12/17 | ✅ 已确认：按现有设定（同底座主实验 + 异质消融；两节点） | 不再改主实验模型对 |
| 云 GPU 供应商 | P2 | 12/17 | 学校集群优先，其次 AutoDL/RunPod | 决定下载/数据盘/价格 |
| 异质模型 | P3 | 12/22 | Llama-3.2-3B 或 Phi-3.5-mini | 影响异质消融 |
| RL 训练框架 | P2 | 12/24 | 自写轻量 GRPO | 影响 Week 3 风险 |
| 三位成员姓名/强项 | 全体 | 12/16 | P1/P2/P3 默认分配 | 影响 owner 分配 |
| 考试/硬冲突日期 | 全体 | 12/16 | 无 | 影响每日任务 |

### 2.4 范围确认（已于 2026-12-17 解决）

> **2026-12-17 更新：项目范围已确认，可以按现有设定来做。** 即主实验同底座两实例 + 异质只做消融；两节点网络。以下消息模板和两种预案保留作为记录，不再需要发送。

**原消息模板**（英文版；中文版附后）：

> Dear [TA/Instructor],
>
> We are the team working on *Learning to Agree on a Plan for Collaborative Reasoning with Small Language Models*. Before finalizing our experiments, we would like to confirm two scope questions:
>
> 1. Our main experiment uses **two instances of the same small model** (different role prompts and sampling seeds, sharing a LoRA adapter), and we use a **heterogeneous pair** (different base models) as an ablation. Does this satisfy the course's “network of heterogeneous small models” requirement, or should the main experiment itself use heterogeneous models?
> 2. Is a **two-model network** sufficient, or do you expect more nodes? We plan to justify the two-model setup as the minimal unit for bidirectional consensus and to discuss larger networks as future work.
>
> Thank you!

中文版：

> 老师/TA 您好，我们正在做“Learning to Agree on a Plan for Collaborative Reasoning with Small Language Models”。定实验前想确认两个范围问题：1）主实验计划用同一个底座的两个实例（不同角色提示/采样种子，共享 LoRA），异质模型（不同底座）只做消融；这是否满足课程“network of heterogeneous small models”的要求，还是主实验就必须用异质模型？2）两个小模型组成的网络是否足够，还是需要更多节点？我们会在报告里说明两模型是最小双向共识单元，更大网络作为未来工作。谢谢！

**如果 TA 要求主实验就用异质模型：**

- 把主实验模型对换成 Qwen2.5-Math-1.5B + 异质模型；C1–C4 推理照跑。代码从一开始就支持任意 A/B 模型，不写死同模型。
- RL 仍用同底座共享 LoRA（省算力）；报告里说明“RL 用同底座做受控训练，推理主实验用异质对验证条件”。如果时间允许，再做两个 LoRA 的异质 RL。
- 预算/时间影响：多一个模型加载、一个 tokenizer；成本按 FLOPs 算，影响可控。

**如果 TA 要求更多节点：**

- 两节点是最小双向共识；三节点可做一个小的推理消融（固定 C4 协议，三个模型轮转），但不做 RL。若 TA 坚持，调整报告 scope。

---

## 3. 技术方案（要建什么）

### 3.1 模型与数据

| 用途 | 首选 | 备选 | 备注 |
|---|---|---|---|
| 主模型 A/B | Qwen2.5-Math-1.5B-Instruct | Qwen2.5-1.5B-Instruct | 1.5B，24GB 可跑；主实验同底座共享 LoRA |
| 异质消融 B | Llama-3.2-3B-Instruct / Phi-3.5-mini-instruct | SmolLM2-1.7B-Instruct / Qwen2.5-3B-Instruct | 不同家族更好；注意 tokenizer 不同，成本用 FLOPs |
| 大模型基线 / 教师 | Qwen2.5-Math-7B-Instruct | Qwen2.5-7B-Instruct（4-bit） | 24GB 用 4-bit；放不下就降级并注明 |
| 测试集 | MATH-500 | MATH Level 4–5 子集 / AIME（可选） | 先 100 题 pilot；主 200–300（上限 500）；去重 |
| 训练集 | DeepScaleR/OpenR1-Math 子集 | MATH train | 按底座通过率 20%–60% 筛；200–500 题给 RL；100–200 题给 SFT |
| 答案验证 | Math-Verify | 手写等价检查 | 自动、可复现；不要字符串匹配 |

**下载**：HF 需代理 → 云实例上设 `HF_ENDPOINT=https://hf-mirror.com`，或使用 ModelScope。**先在 12/17 用 MATH-500 小数据集测试镜像**；模型下载在 12/18 云会话里做。

**去重**：训练前把与 MATH-500 重复/近重复的题删掉；归一化文本后做精确 hash + n-gram Jaccard（>0.8 视为近重复）；训练集内部也去重。脚本：`scripts/prepare_data.py`。

**难度校准**：pilot 先测底座在 MATH-500 100 题上的通过率 \(p\)。
- 若 \(p<20\%\)：换更易子集（Level 1–3）或更易训练题。
- 若 \(p>75\%\)：主实验加 MATH Level 4–5 的 100 题难子集，或换更弱模型（Qwen2.5-Math-0.5B）；否则“救回”空间太小，3 个条件差异可能被噪声淹没。
- 记录这个决策，不要事后挑题。

### 3.2 协议与输出格式

**四个阶段**（最多两轮交流）：

```
独立思考（此阶段互相不可见） → 双向交流（看到对方推导与消息） → 共同计划 → 同时确认 → 各自执行
```

**输出格式（2026-12-18 起默认 `plain`；原因见 `docs/protocol.md` / `DEVLOG.md`）**

默认 `output_format: plain`：环境按阶段分别调用，阶段边界由 harness 强制；模型只写该阶段内容：

- 独立思考：1–3 句初始方法 + 关键中间结论，不要完整解；
- 交流：短消息：吸收什么 / 质疑哪步 / 依据；
- 计划：用 `Method:` / `Key conditions:` / `Steps:` 三个小标题；
- 确认：完整上下文 + likelihood choice 在等 token 标签 `Y` / `N` 间选（不解析自由文本）；若 OBJECTION，再单独生成具体理由；
- 执行：简洁解答，最终答案放 `\boxed{...}`。

旧的 XML 标签格式（`<thinking>...` 等）保留为 `output_format: tag` 诊断模式；T5 两次 tag 模式解析率 0/10，不要作为主实验默认。

**规则**：
- A/B 在独立阶段互相不可见；进入交流阶段后双方看到对方的初始推导和消息；执行者只看原题 + 最终计划，不看初始推导/消息。
- 计划整理者按题号/轮次在 A、B 间轮换；提交答案也按题号轮换（奇数 A、偶数 B），**不能事后挑对的**。
- 确认**同时提交**；环境收齐后再公开。两轮后仍有分歧 → 各自执行最新计划，计入“未达成共识”。
- 所有阶段有 max tokens；总 token 有上限（见 3.4）。
- 解析失败：重试一次（附格式提醒）；仍失败 → 记 failure，答案记错，日志保留。

**T5 安全上限（2026-12-19 停止继续提高 cap；原始初始值为 200/100/150/30/300）**：

| 阶段 | 每角色/每次上限 |
|---|---|
| 独立 thinking | 512 tokens |
| 消息 | 256 tokens |
| 计划 | 512 tokens |
| 确认 | 30 tokens |
| 反对理由 | 128 tokens |
| 执行 | 768 tokens |
| 总生成 | ~1,400 tokens/题 |
| 总输入+输出 | ~2,400 tokens/题（含重读） |

### 3.3 环境、代码与仓库

**环境**：状态机 + 角色上下文 + 消息路由 + 计划版本 + 确认 + 执行 + 解析 + token 计数 + 奖励 + 日志。必须支持：
- 任意 A/B 模型（同底座/异质都能跑）；
- **同一讨论记录分叉**（C2/C3/C4）；
- **MockPolicy**（CPU 上不加载模型也能跑单元测试）；
- 自动 logging（每条轨迹 JSON）和 summary CSV。

**仓库结构**：

```
README.md
requirements.txt
configs/
  protocol.yaml
  models.yaml
  train_grpo.yaml
docs/
  protocol.md
  experiment_matrix.md
src/
  prompts.py
  protocol.py
  environment.py
  parser.py
  reward.py
  rollout.py
  train_grpo.py
  evaluate.py
  metrics.py
  theory.py
  mock_policy.py
scripts/
  setup_cloud.sh
  download_models.sh
  prepare_data.py
  run_pilot.sh
  run_main.sh
  run_train.sh
  run_eval.sh
tests/
  test_parser.py
  test_environment.py
  test_reward.py
results/
  raw/
  summary/
  figures/
report/
  report.md
  slides.md
TASKS.md
DEVLOG.md
.gitignore
```

**Day 0 先建这些**：`README`、`TASKS.md`、`DEVLOG.md`、`docs/protocol.md`、`src/prompts.py`、`src/parser.py`、`src/mock_policy.py`、`tests/test_parser.py`。这些全都能在 CPU 上做。

### 3.4 奖励、成本与指标

**奖励**（proposal 原式）：

\[
R=\frac{\mathbf 1[y_A=y^\star]+\mathbf 1[y_B=y^\star]}{2}
-\lambda\frac{C_{\mathrm{comm}}}{B_{\mathrm{comm}}}
\]

- \(C_{\mathrm{comm}}\)：**生成**的消息 + 计划 + 确认 token（不含初始推导、不含执行；重读算总计算，不算通信）。在报告里写死这个定义。
- \(B_{\mathrm{comm}}\)：初始 400 tokens；pilot 后按实际分布校准。
- \(\lambda\)：初始 0.1；太大模型不说话，太小无限聊；用 pilot 试。
- 总计算上限：初始 3,000 tokens/题（输入+输出）；超出截断/中止。
- “接受”只推进流程，不给奖励；最后看执行结果。
- 两路执行用不同采样种子（否则贪心会让“双方都对”退化成单路正确）。

**指标**：

| 类别 | 指标 |
|---|---|
| 主指标 | 系统交卷正确率（按轮换规则）、双方都正确比例、每成员相对同预算独立续解的提升 |
| 诊断 | 救回率 \(r\)、带偏率 \(h\)、共识但双方都错率、至少一人正确率（coverage）、达成共识率、平均轮数、计划/消息长度、通信量、延迟、解析失败率 |
| 统计 | 配对 McNemar、bootstrap 95% CI、2 个种子、mean ± std |
| 成本 | token 数、FLOPs 近似 \(2\times\text{params}\times\text{tokens}\)、实际 GPU 时间 |

**同预算基线**：
- 先跑 C4，测平均总 token \(B\)；C1b 用同一 \(B\)，N 次独立采样 + 多数/自洽（N 由 \(B\) 决定）。
- 另跑 C1a：单模型长 CoT，同样 \(B\)（should-have）。
- 分数一致时比较成本；记录实际 token，报告“名义预算/实际预算”。

### 3.5 RL 最小方案（Week 3）

**目标**：训练辩手（消息、计划、确认），不是训练执行者。

- **执行者固定**：SFT 冷启动后的检查点冻结一份；所有条件、训练前后共用。
- **策略**：Qwen2.5-Math-1.5B + LoRA；A/B 共享同一 LoRA，上下文/角色/种子不同。
- **阶段**：只做第一阶段（交流/计划/确认）；mask 独立 thinking 和执行；第二阶段是 stretch。
- **SFT 冷启动**：如果 few-shot 下解析率 <90%，用 7B 教师生成 100–200 条协议示范，过滤格式/答案，LoRA SFT，再 RL。若解析率已 ≥90%，跳过 SFT。
- **GRPO**：每题 4 条完整团队轨迹（显存紧用 2–3 条）；组内优势 \((R-\mu)/\sigma\)；KL 到参考模型；可选 PPO 裁剪；轨迹级 advantage。
- **数据**：200–500 题，按底座通过率 20%–60% 筛；去重；先 100–200 题、1 epoch 试跑，再扩。
- **评测**：200–300 题，C1/C2/C3/C4 前后对照；报告 reward、解析率、共识率、消息长度、准确率。
- **基线 RL（should-have）**：普通单模型解题 RL，同数据/同预算，答案奖励；比“交流带来的增量”。
- **失败预案**：奖励方差为 0 → 换难度/先 SFT；奖励黑客 → 看共识率/短计划/双方都错率，调 λ/加 KL；仍不行 → REINFORCE + 组内均值，或 best-of-N 拒绝采样微调，报告如实写。
- **不要**：先跑 RL 再修协议；一开始就上 verl 复杂配置；没有 parse rate 就扩规模。

### 3.6 理论/仿真

- 主分解：对每题配对比较 C4 vs. C1b。设 \(p\)=C1b 正确率，\(r=P(C4 正确|C1b 错)\)，\(h=P(C4 错|C1b 对)\)，则 \(\Delta=(1-p)r-ph\)；净收益条件 \(r/h>p/(1-p)\)。精确恒等式，不是模型假设。
- 机制：coverage = A/B 独立草稿至少一人做对；recovery = C4 双方都对 | coverage；对比不同模型对（同质/异质）的错误相关。
- 仿真：从真实 rollout 估 \(p,r,h\)，扫 \(r,h,\lambda\)；画净收益区域；和准确率–成本曲线对照。
- 产出：1 个命题 + 1 个仿真图 + 1 页文字；报告里放在 Theory & Simulation。

### 3.7 大模型基线

- C5：Qwen2.5-Math-7B-Instruct（24GB 用 4-bit）；同一测试集；同一答案抽取；标准解题 prompt；记录实际 token/时间。
- 成本：用 \(2\times\text{params}\times\text{tokens}\) 近似 FLOPs；同时报 token。
- **预期管理**：不要求小模型网络全面超过 7B；交付的是“准确率–成本前沿 + 条件”。报告里明确说。
- 如果 7B 下载/显存有问题：优先 4-bit；再不行用 3B，并在 limitations 里写明。

### 3.8 异质消融

- C6：A=Qwen2.5-Math-1.5B，B=不同家族模型；仅推理；跑 C4（可加 C2）；100–200 题。
- 比较：同质 C4 vs. 异质 C4 的准确率、coverage、recovery、错误相关；不要只比总准确率。
- 角色轮换：一半题 A=Qwen/B=异质，一半反过来，避免角色偏置。
- 代码要求：A/B 模型句柄可配置；不要写死同 tokenizer；成本用 FLOPs。
- 若 TA 要求异质主实验，按 2.4 切换。

### 3.9 没有 API 的影响

| 原本可能用 API 的地方 | 现在的替代 |
|---|---|
| 强模型生成协议示范（SFT 冷启动） | 本地 7B 教师；手写 20 个示范；或 1.5B best-of-N 轨迹 |
| 大模型基线 | 本地 7B（4-bit） |
| LLM judge 评估计划/机制 | 不做主指标；用 Math-Verify + 人工读 20–30 条轨迹；需要时本地 7B 仅作辅助 |
| 数据生成/扩充 | 用现成 MATH-500 / DeepScaleR / OpenR1-Math；不自行生成 |

---

## 4. 实验矩阵

### 4.1 条件

| ID | 条件 | 说明 | 优先级 |
|---|---|---|---|
| C0 | 单小模型，一次作答 | 参考点 | Should |
| C1a | 同预算独立：长 CoT | 单模型，给同样的总 token | Should |
| C1b | 同预算独立：N 次采样 + 多数/自洽 | **主基线**；N 按 C4 实际成本定 | **Must** |
| C2 | 交流后各自选计划 → 各自执行 | 三路之一 | **Must** |
| C3 | 交流后直接给双方同一份计划 → 执行 | 三路之一 | **Must** |
| C4 | 交流后双方确认同一份计划 → 各自执行 | **主 treatment** | **Must** |
| C5 | 单个 7B 大模型 | 课程宏观对照 | **Must** |
| C6 | 异质两模型，C4 协议（可加 C2） | 异质消融 | **Must**（100–200 题） |
| R1 | RL 第一阶段（GRPO/策略梯度） | 训练辩手 | **Must** |
| R2 | 普通单模型解题 RL | 对照“学的是协作还是解题” | Should |
| R3 | RL 第二阶段 | stretch | 可选 |
| M1 | 消息替换/消息级 | stretch | 可选（明确砍） |
| T1 | 什么时候开始交流 | stretch | 可选（明确砍） |

### 4.2 三路分叉（核心）

```
同一道题、同一对 A/B、同一份讨论记录（到计划版本 v 为止）
│
├─ C2：A、B 各自从讨论记录写/选自己的计划 → 各自执行
├─ C3：把计划 v 直接交给 A、B 执行（不确认）
└─ C4：A、B 同时对计划 v 提交 accept / objection
         ├─ 都 accept → 执行 v
         └─ 否则 → 第二轮（最多两轮）；超时执行最新版
```

- **C3 − C2**：有一份共同计划的价值（vs. 各自选）。
- **C4 − C3**：独立确认/处理异议的价值。
- **C4 − C1b**：整个“交流 + 共同计划 + 确认”相对“同预算自己想”的价值。
- 分叉必须在同一个计划版本；C2/C3 不再加轮次；C4 的第二轮是 treatment 的一部分，日志记录“是否触发第二轮”。这样对照才干净。

### 4.3 样本量、种子、预算

| 实验 | 题目数 | 种子 | 备注 |
|---|---|---|---|
| Pilot | 100（最低 50） | 1 | 检查解析率、成本、难度；不用于最终结论 |
| 主 C1b/C2/C3/C4 | 300（最低 200；上限 500） | 1 | 200 题子集加第 2 个种子（should） |
| C5 7B | 同主测试集 | 1 | 与 C4 同题同指标 |
| C6 异质 | 100–200 | 1 | 只 C4（可加 C2）；记录错误相关/coverage |
| RL 训练 | 200–500 | — | 4 rollouts/题；1–2 epoch；先 100–200 试跑 |
| RL 评测 | 200–300 | 1 | 训练前/后，同题 |
| R2 基线 RL | 200–300 训练 | — | 时间够再做；否则作为 limitation |

- **解码**：所有条件同一温度/top-p（建议 0.7 / 0.95）和种子控制；报告实际设置。执行两路用不同种子。
- **成本**：记录每题每阶段的 input/output tokens；计算总 token 和 FLOPs；报告名义/实际预算。
- **GPU 小时**：见 9.4。

### 4.4 结果表/图（提前定好）

- 表 1：条件 ×（系统正确率 / 双方都对 / 至少一人对 / 共识率 / 共识但都错 / 通信 token / 总 token / 解析失败率），mean ± std。
- 表 2：C4 vs. C1b 的 \(p,r,h,\Delta\) 和 bootstrap CI。
- 表 3：RL 前/后（C1/C2/C3/C4）；如做 R2，加基线 RL。
- 图 1：协议图（独立 thinking → 交流 → 计划 → 确认 → 执行；三路分叉）。
- 图 2：准确率–成本曲线（C1b/C4/7B；可加 C6）。
- 图 3：RL 训练曲线（reward、准确率、解析率、消息长度）。
- 图 4：仿真净收益区域（\(r,h\) 或 \(\lambda\)）。
- 案例：1–2 个“独有发现 → 计划 → 执行”的轨迹节选。

### 4.5 停止规则与预算护栏

- Pilot 解析率 <90% → 不扩规模；先修格式/SFT。
- Pilot \(p\) >75% 或 <20% → 按 3.1 调难度/模型，再定主实验。
- RL reward 方差 ≈ 0 或持续为 0 → 不扩；先修难度/SFT/格式。
- 云预算剩余 <20% → 停止新实验；优先 C5 + C4 主结果 + 写作。
- 12/29 后不再加新条件；01/06 后不再跑新实验。

---

## 5. 里程碑与周计划

### 5.1 里程碑

| 里程碑 | 日期 | 判定标准 | Owner |
|---|---|---|---|
| M0 环境/下载/格式 | 12/18 | 云端能下载模型、跑 10 题、plain 阶段输出可解析 | P2 |
| M1 Pilot Gate | 12/22 | 50–100 题；C2/C3/C4 跑通；解析率 ≥90%；成本已知 | P1 |
| M2 主推理 Gate | 12/29 | C1b/C2/C3/C4/C5（≥200 题）；\(p,r,h\)；主表+曲线 | P2 |
| M3 RL Gate | 01/05 | 一个 RL 跑完；前后对照；无严重 reward hacking | P2 |
| M4 写作 Gate | 01/09 | 报告+slides+代码+贡献表；内部冻结 | P3 |
| M5 提交 | 01/10 | 18:00 内部检查；22:59 前提交 | P1 |

### 5.2 Week 1（12/16–12/22）：把协议跑通

**目标**：不训练，先让协议端到端跑通。

- 建 repo/README/TASKS/DEVLOG；邀请成员。
- 发 TA 消息；确认预算/供应商/成员时间。
- 协议 spec + prompt v0 + parser + MockPolicy + CPU 单测。
- 下载测试（MATH-500 / Qwen2.5-Math-1.5B）；云 GPU 会话。
- 50–100 题 pilot：C2/C3/C4；解析率、成本、难度。
- **不写 GRPO；不下载 7B 也可以先跑 pilot。**
- 周负载：P1 约 12–15h；P2 约 8–12h；P3 约 6–10h。第一周最重，100 题跑不到 50 也可以过 Gate（解析率优先）。

### 5.3 Week 2（12/23–12/29）：主推理对照

**目标**：拿到主结果；即使 RL 失败，项目也成立。

- 实现三路分叉；验证同一讨论记录。
- C1b/C2/C3/C4 主跑（200–300 题）；C1a/C0 有余量。
- 7B 基线；准确率–成本曲线。
- 异质推理消融（100–200 题）。
- \(p,r,h\) + 仿真；主表/图。
- Gate 2；冻结主实验结果。

### 5.4 Week 3（12/30–01/05）：一个 RL

**目标**：一个能跑的 RL，最好有提升；没有提升也要有清晰结论。

- SFT 冷启动（如需）。
- 团队 rollout/奖励/GRPO 第一阶段。
- 100–200 题试跑 → 200–500 题；1–2 epoch。
- 前后评测；基线 RL（有余量）。
- Gate 3；冻结 RL 结果。

### 5.5 Week 4（01/06–01/10）：分析与交付

**目标**：写完整、交得出去。

- Case study；最终表/图。
- 报告（英文）；slides（英文）；代码/README。
- 贡献表；内部审阅；打包；提交。

---

## 6. 每日任务清单

> 每天只要求 1–2 件“必须完成”；其余是可选/buffer。Owner 可互换；每张卡只能有一个 owner。忙不过来时，保住“今日必须”，其余顺延到 buffer。

### 第 1 周（12/16–12/22；本周 primary：P1）

| 日期 | 星期 | 今日必须完成 | Owner | 产出/验收 | □ |
|---|---|---|---|---|---|
| 12/16 | 三 | 建 repo/README/TASKS/DEVLOG；发 TA 消息；协议 spec v0 | P1 | repo 存在；消息已发；`docs/protocol.md` | □ |
| 12/17 | 四 | 测 HF 镜像/ModelScope；下载 MATH-500 + DeepScaleR 子集；定云供应商/预算 | P1/P3 | 数据可读；云账号可用；预算上限 | □ |
| 12/18 | 五 | 云会话 1：装环境、下载 1.5B、跑 10 题简单 prompt | P2 | smoke test 日志；模型能生成 | □ |
| 12/19 | 六 | parser + MockPolicy + CPU 单测；云上跑 20 题协议 | P1 | 标签能抽出；20 条轨迹 | □ |
| 12/20 | 日 | 实现 C2/C3/C4；跑 50 题；抽 10 条读 | P1/P2 | 50 题结果；格式问题清单 | □ |
| 12/21 | 一 | 跑 100 题 pilot；算解析率/成本/准确率；如 <90% 修格式/SFT | P1 | pilot 摘要；解析率 ≥90% 或修复计划 | □ |
| 12/22 | 二 | Gate 1 复盘；冻结 prompt v1；更新 Week 2；追问 TA | 全体 | Gate 决议；Week 2 卡 | □ |

### 第 2 周（12/23–12/29；本周 primary：P2）

| 日期 | 星期 | 今日必须完成 | Owner | 产出/验收 | □ |
|---|---|---|---|---|---|
| 12/23 | 三 | 三路分叉代码；20 题验证同一讨论记录 | P1 | fork 测试通过 | □ |
| 12/24 | 四 | 主跑 C2/C3/C4（100–200 题）；监控解析/成本 | P2 | 部分主结果 | □ |
| 12/25 | 五 | C1b（N 采样+多数）+ C0；核对等预算 | P2 | C1b/C0 结果；实际 token | □ |
| 12/26 | 六 | 7B 基线：下载/4-bit；跑 100–200 题；记 token/时间 | P2/P3 | 7B 基线表 | □ |
| 12/27 | 日 | 异质消融：下载异质模型；C4（可加 C2）100 题 | P3 | 异质结果；错误相关 | □ |
| 12/28 | 一 | \(p,r,h\) 分解 + 仿真；主表/曲线 | P3 | 分解表 + 仿真图 | □ |
| 12/29 | 二 | Gate 2 复盘；冻结主推理；安排 Week 3 | 全体 | 主结果冻结；Week 3 卡 | □ |

> 如果 12/24–12/25 跑不完 200 题：12/26–12/27 优先补主实验，7B/异质可减到 100 题；**C1b 和 C4 不能砍**。

### 第 3 周（12/30–01/05；本周 primary：P3；RL 实现 owner：P2）

| 日期 | 星期 | 今日必须完成 | Owner | 产出/验收 | □ |
|---|---|---|---|---|---|
| 12/30 | 三 | SFT 冷启动数据：7B 生成 100–200 条示范；过滤 | P2 | SFT 数据集 | □ |
| 12/31 | 四 | SFT 训练 1.5B LoRA；50 题格式评估；冻结执行者 | P2 | SFT checkpoint + 格式结果 | □ |
| 01/01 | 五 | 元旦/buffer：RL 规格/奖励/环境评审；不排重 GPU | P2/P1 | RL spec；可选 | □ |
| 01/02 | 六 | RL rollout/奖励/环境 + 单测；云上跑 2 题 | P1/P2 | rollout v0 | □ |
| 01/03 | 日 | GRPO 第一阶段试跑：100–200 题、2–4 rollouts、1 epoch | P2 | 训练日志 | □ |
| 01/04 | 一 | 修奖励/解析；跑 200–500 题、1–2 epoch；保存 checkpoint | P2 | 阶段 1 checkpoint + 曲线 | □ |
| 01/05 | 二 | 前后评测（200 题）；有余量跑基线 RL；Gate 3 | P2/P3 | RL 结果；Gate 决议 | □ |

> 如果 RL 在 01/04 仍无信号：01/05 用 REINFORCE + 组内均值或 best-of-N 拒绝采样 SFT 试一次；仍不行则冻结为“RL pilot + 失败分析”，把时间留给写作。**不要为了 RL 拖垮主结果和报告。**

### 第 4 周（01/06–01/10；本周 primary：P3/P1）

| 日期 | 星期 | 今日必须完成 | Owner | 产出/验收 | □ |
|---|---|---|---|---|---|
| 01/06 | 三 | Case study（20–30 条轨迹）；最终表/图；**实验冻结** | P3 | case study；图定稿 | □ |
| 01/07 | 四 | 报告初稿：intro/related/method/setup/results | 全体 | 报告 v1 | □ |
| 01/08 | 五 | 报告 v2；slides v1；代码 README/清理 | 全体 | 报告 v2 + slides v1 + 代码 | □ |
| 01/09 | 六 | 内部审阅；图表/typo；最终代码跑；贡献表；打包 | 全体 | 提交包 v1 | □ |
| 01/10 | 日 | 最终检查；18:00 内部截止；22:59 前提交 | P1 | 提交完成 | □ |

---

## 7. 任务看板（TODO / Doing / Done）

### 7.1 看板规则

- 每人同时最多 **1 张 Doing**；做完才拿下一张。
- 每张卡：一个 owner、一个截止、一个验收标准。
- **Done 的定义**：有 artifact（文件/链接/图）+ 满足验收 + 一行结果。
- 每天/隔天在群里发一行：`Done / Doing / Blocker`。
- 被卡住超过 24h 要说；不要默默卡住。
- 周五/周二 sync 时更新看板；不需要每天开长会。

### 7.2 初始看板

**Doing（Day 0 启动后）**

| ID | 卡片 | Owner | 截止 | 验收 |
|---|---|---|---|---|
| T1 | Day 0 bootstrap：repo + 看板 + TA 消息 + 协议 spec | P1 | 12/17 | repo、消息、spec 三件都有 |
| T2 | 云 GPU + 下载测试（HF 镜像/ModelScope） | P2 | 12/18 | 能登录、能下载小数据集；预算确认 |
| T3 | 数据准备/去重（MATH-500、DeepScaleR 子集） | P3 | 12/18 | JSONL 可读；去重统计 |

**TODO**

| ID | 卡片 | Owner | 截止 | 验收 |
|---|---|---|---|---|
| T4 | 协议 prompt + parser + MockPolicy + CPU 单测 | P1 | 12/19 | 测试通过；20 题能解析 |
| T5 | 云端 smoke test（1.5B，10 题） | P2 | 12/19 | **Blocked（2026-12-19 人工复核后回退）**；修订目标：10 题完整执行 C4（thinking→exchange→plan→simultaneous confirm→必要时 round 2→execute），每阶段内容完整有意义、不被 max_new_tokens 截断、无模型自发的阶段/轮次标签；objection 有具体非空理由并进入 round 2；不要求正确率、consensus 或合作增益；结果文件 + DEVLOG + TASKS |
| T6 | Pilot 50–100 题（C2/C3/C4） | P1/P2 | 12/21 | 解析率 ≥90% 或修复计划 |
| T7 | Gate 1 复盘 + 冻结 prompt v1 | 全体 | 12/22 | 决议记录 |
| T8 | 三路分叉 + 验证 | P1 | 12/23 | 同一讨论记录测试通过 |
| T9 | 主推理 C1b/C2/C3/C4 | P2 | 12/28 | ≥200 题主表 |
| T10 | 7B 基线 | P2/P3 | 12/27 | 100–200 题；token/时间 |
| T11 | 异质消融 C6 | P3 | 12/27 | 100 题；coverage/错误相关 |
| T12 | \(p,r,h\) + 仿真 | P3 | 12/28 | 表+图 |
| T13 | Gate 2 复盘 + 主结果冻结 | 全体 | 12/29 | 决议记录 |
| T14 | SFT 冷启动 | P2 | 12/31 | 100–200 示范；格式评估 |
| T15 | RL rollout/奖励/环境 + 单测 | P1/P2 | 01/02 | 2 题跑通 |
| T16 | GRPO 第一阶段 | P2 | 01/04 | 训练曲线/checkpoint |
| T17 | RL 前后评测 + 基线 RL（可选） | P2/P3 | 01/05 | 200 题对照 |
| T18 | Gate 3 复盘 + RL 冻结 | 全体 | 01/05 | 决议记录 |
| T19 | Case study/机制分析 | P3 | 01/06 | 20–30 条轨迹节选 |
| T20 | 报告 | 全体 | 01/08 | 英文报告 |
| T21 | Slides + 代码 + 打包 | 全体 | 01/09 | 提交包 v1 |
| T22 | 最终提交 | P1 | 01/10 | 22:59 前提交成功 |

**Done**：初始为空；Day 0 后把 T1/T2/T3 移入。

---

## 8. 团队分工、轮转与协作

### 8.1 默认角色（P1 默认是你）

| 角色 | 负责 | 备份 |
|---|---|---|
| **P1** | 协调、环境、prompt/parser、数据、评估、成本、云会话、最终打包 | P2 |
| **P2** | 云 GPU 账号/环境、SFT/GRPO/RL、训练监控、基线 RL | P1 |
| **P3** | 理论/仿真、主实验分析、图表、报告/slides | P1 |

- **Weekly primary（本周推进负责人）**：Week 1 P1；Week 2 P2；Week 3 P3；Week 4 P3/P1。Primary 负责本周 sync、看板、里程碑，不是唯一做事的人。
- **Functional owner 固定**：环境/评估归 P1，训练归 P2，分析归 P3；轮转 primary 不改变这些 owner，除非双方交换并记录。
- **技能不匹配时**：先配对做一周，不要把关键路径压在一个人身上；Week 3 若 P2 是唯一能训练的人，primary 可由 P2 担任，P3 做副手。
- **Bus factor**：每个关键 artifact 至少有一个 backup 能按 README 跑；每周 primary 检查一次。

### 8.2 轮转

- 本周 primary 负责“推进”，不是“包办”。任务仍按看板 owner 执行。
- 每周 sync 时轮换下一周 primary；交接写 5 行到 `DEVLOG.md`：完成/未完成/风险/命令/下一步。
- 如果某人某周考试/出差：提前说；primary 把其 Doing 卡接走或顺延；backup 顶上。
- 三位都很忙时，**优先保 gate 和 must-have**；stretch 自动顺延。

### 8.3 协作节奏

- **异步**：看板 + 群消息；每天/隔天一行 `Done / Doing / Blocker`。
- **同步**：每周 1 次 30–45 分钟（建议周二晚）；议程：里程碑 → 每人 Doing → 阻塞 → 决策 → 下周卡。
- **实验日志**：`DEVLOG.md`；每次实验记配置、种子、命令、结果、下一步。
- **决策记录**：重要决定（模型/预算/TA 答复/砍 scope）写日期、理由、owner。
- **不要**：只在口头约定；把结果放个人电脑；不看 README 就重装环境。

### 8.4 交接模板

```
日期：
完成：
未完成/卡住：
关键命令/文件：
风险和下一步：
```

---

## 9. 云 GPU 使用计划

### 9.1 选择标准与预算

**选择标准**：
- 按小时计费；24GB（4090/3090）优先；有持久化数据盘；能访问 hf-mirror/ModelScope 或允许上传模型；支持 SSH/Jupyter。
- 学校集群优先（可能免费/已装环境/有模型）；否则 AutoDL/RunPod/Lambda 等。
- 先用 2 小时短会话验证，不要一上来包月。

**预算档位**：

| 档位 | 配置 | 题量/rollout | GPU 小时 | 约费用 |
|---|---|---|---|---|
| 最低 | 16–24GB，1.5B | 200 题，2 rollouts | 20–30 | ¥60–150 |
| 推荐 | 24GB，1.5B + 7B 4-bit | 300 题，4 rollouts | 40–70 | ¥150–400 |
| 宽裕 | 48GB，可上 3B/更多 rollout | 500 题 | 80–120 | ¥400–1000 |

本计划按“推荐档”写；预算上限请尽快确认。**预算不足时，先保 C4+C1b+7B，再保 RL。**

### 9.2 环境与下载

- 环境：PyTorch + CUDA；transformers、datasets、peft、accelerate、vLLM、math-verify；可选 trl/verl。
- 下载脚本（示例，先测小数据集）：
  ```bash
  export HF_ENDPOINT=https://hf-mirror.com
  hf download HuggingFaceH4/MATH-500 --repo-type dataset --local-dir data/MATH-500
  hf download Qwen/Qwen2.5-Math-1.5B-Instruct --local-dir models/Qwen2.5-Math-1.5B-Instruct
  hf download Qwen/Qwen2.5-Math-7B-Instruct --local-dir models/Qwen2.5-Math-7B-Instruct
  ```
- 如果镜像失败：用 ModelScope 下载；或在本地代理下载后上传到云数据盘。
- 第一次云会话只下 1.5B + MATH-500；7B/异质模型等主实验前再下，避免第一天卡在下载。
- 模型版本/commit hash 记录到 `configs/models.yaml`。

### 9.3 云会话流程

1. **会前**：本地写代码、准备数据、commit；列本次要跑的命令和输出路径。
2. **开工**：开机 → pull/上传代码 → 检查模型缓存 → 跑 10 题 smoke test。
3. **跑批**：按配置跑；每批保存 `results/raw/`；控制并发/批量；监控显存。
4. **收尾**：保存 checkpoint/日志/结果；同步到本地/网盘/Git（只同步结果，不同步大模型）；记录 GPU 小时。
5. **关机**：立刻停实例；不要空转。
6. **记录**：`DEVLOG.md`：日期、GPU、命令、耗时、结果、花销。

### 9.4 算力估算

| 阶段 | 估算 GPU 小时 | 备注 |
|---|---|---|
| 环境/下载/smoke | 3–5 | 第一次最长；后续启动快 |
| Pilot 100 题 × 3 条件 | 4–8 | 1.5B；1 seed |
| 主 C1b/C2/C3/C4 300 题 | 8–15 | 1 seed；500 题/2 seeds 另加 |
| 7B 基线 300 题 | 2–4 | 4-bit；批处理 |
| 异质消融 100–200 题 | 2–4 | 第二个模型加载 |
| SFT 冷启动 | 3–5 | 100–200 示范 |
| RL 阶段 1（200–500 题） | 15–30 | 4 rollouts；1–2 epoch；最不确定 |
| 基线 RL（可选） | 8–15 | 可砍 |
| 预留/调试 | 10–20 | 一定要留 |
| **合计** | **45–90** | 推荐档；预算不足按最低档砍 |

> 这些是数量级估算，不是承诺；第一次跑完批后用实际数据重估。预留 20%–30% 给错误/重跑。

### 9.5 省钱清单

- 用 vLLM 批量生成；不要一条一条 generate。
- 主模型 1.5B；7B 只做基线/教师，用 4-bit。
- 先 100 题 pilot；确认 parse 率再扩。
- 缓存模型/数据；不要每次重下。
- 用“无卡模式”配环境；跑完立刻关机。
- 一个 session 集中跑一批实验，不反复开关。
- 预算剩 <20% 时，不再开新条件；先完成 C4+C5+写作。
- 学校集群/实验室卡优先；问 TA/师兄师姐有没有现成模型和数据。

---

## 10. 风险、决策门与预案

### 10.1 风险表

| 风险 | 概率/影响 | 触发 | 预案 | Owner |
|---|---|---|---|---|
| 云 GPU 预算/排队 | 中/高 | 12/18 还没跑起来 | 16–24GB、1.5B、200 题、2 rollouts；学校集群；免费 GPU 做推理 | P2 |
| HF/ModelScope 下载失败 | 中/中 | 12/17 测试失败 | 镜像/ModelScope；本地代理下载上传；先只下 1.5B | P2 |
| 没有 API/强教师 | 高/中 | 7B 不可用 | 手写 20 示范 + few-shot；1.5B best-of-N；本地 3B 教师 | P2 |
| TA 要求异质主实验 | 中/高 | 12/17 答复 | 切异质主模型对；RL 仍同底座；代码支持任意 A/B | P1 |
| 协议格式失败 | 中/高 | pilot parse <90% | few-shot、SFT、缩短输出、单轮；不扩规模 | P1 |
| RL 不学/奖励黑客 | 高/高 | reward 平/秒接受 | SFT、调难度、KL、监控；REINFORCE/best-of-N 兜底；如实写 | P2 |
| 团队忙/轮转断档 | 高/中 | 任务连丢 | weekly primary + 看板 + backup；砍 stretch；保 gate | P1 |
| 主实验跑不完 | 中/高 | 12/29 未完成 | 降到 200 题、1 seed；砍 C1a/C6 到 100 题；保 C1b/C2/C3/C4/C5 | P2 |
| 测试污染 | 中/中 | 训练集与 MATH-500 重叠 | 去重；训练前检查；必要时加 AIME 小集 | P3 |
| 样本噪声 | 中/中 | 差异小 | 配对检验、2 seeds、置信区间；不夸大 | P3 |
| 7B 太强/太慢 | 中/中 | 网络全面落后/跑不动 | 报告前沿和条件；4-bit；降 3B 并注明 | P2 |
| 异质模型太弱 | 中/中 | coverage 低 | 换不同家族较强模型；报告 coverage/条件；不硬说 | P3 |
| 时间不够 | 高/高 | 01/06 仍缺核心 | 按 10.3 砍；保四件套（C1b/C2/C3/C4+C5） | 全体 |
| 成员退出 | 低/高 | 有人长期不可用 | backup/README；砍 scope；改分工 | P1 |

### 10.2 决策门

| Gate | 日期 | 通过标准 | 不通过怎么办 |
|---|---|---|---|
| G0 | 12/18 | 云上能下载/加载 1.5B，10 题能跑 | 换供应商/镜像；先用 MockPolicy 推进 CPU 部分 |
| G1 | 12/22 | 50–100 题；C2/C3/C4；stage-valid ≥90% | 不扩规模；修格式/SFT；12/23–24 buffer |
| G2 | 12/29 | 主推理（≥200 题）+ C5；\(p,r,h\) | 砍 C1a/C6/种子；保 C4/C1b/C5；RL 时间压缩 |
| G3 | 01/05 | 一个 RL 跑完 + 前后对照 | 切 REINFORCE/best-of-N；或 RL pilot + 失败分析；写作优先 |
| G4 | 01/09 | 报告+slides+代码+贡献表 | 砍 slides 到 10–12；砍消融；保主结果 |
| G5 | 01/10 18:00 | 提交包检查通过 | 不睡觉也要先打包；22:59 硬截止 |

### 10.3 如果落后（按日期砍）

- **12/22 落后**：pilot 只 50 题；C2/C3/C4 只要各 50；先保 parse 率。把 7B/异质下载推到 Week 2。
- **12/29 落后**：主实验 200 题、1 seed；砍 C1a；C6 只跑 100 题 C4；7B 跑 100 题即可。
- **01/05 落后**：砍基线 RL、RL 第二阶段、消息级、时机；RL 只保留一个 stage 1 run；如果仍不行，写成 RL pilot + 分析。
- **01/09 落后**：报告优先于 slides；slides 10–12 页；砍附录/额外图；保主表 + 准确率–成本图 + RL 曲线 + 分解。
- **永远不砍**：C1b 等预算基线、C2/C3/C4 三路、C5 大模型、真实 token 成本、贡献表。

---

## 11. 交付物与提交清单

### 11.1 代码

- `README.md`：环境、数据下载、命令、复现主表、成本公式。
- `requirements.txt`、`configs/`、`scripts/`、`src/`、`tests/`。
- `results/summary/`：主表 CSV/Markdown；`results/figures/`：图。
- 不提交模型权重；提交下载脚本/LoRA 检查点说明。
- 一键复现：至少 `run_main.sh` 能从已有结果复现主表；训练命令写清。
- `.gitignore`：模型、数据、checkpoint、日志大文件。

### 11.2 报告（英文）

建议 10–15 页 + 附录。结构：

1. Introduction：问题、协议、贡献。
2. Related work：proposal 表格展开；和 closest work 的差异。
3. Method：协议、角色、奖励、GRPO。
4. Experimental setup：数据、预算、条件、指标、实现。
5. Results：主表、准确率–成本曲线、RL、异质/消融。
6. Theory & simulation：\(p,r,h\)、阈值、coverage、仿真。
7. Mechanism analysis：case study、救回/带偏、共识但都错。
8. Limitations：同底座主实验、固定执行者、数学题、RL 规模、无人类评测。
9. Conclusion：在什么条件下共享计划有用/有害。
10. Contributions：每人做了什么。

报告里要显式回答课程要求：

| 课程要求 | 报告里对应 |
|---|---|
| 异构小模型网络 | A/B 两模型；同底座主 + 异质消融；消息/计划通信 |
| 算力预算受限 | 每阶段 token 上限 + 总计算上限 + 实际 token |
| 通信成本约束 | \(C_{\mathrm{comm}}\)、\(B_{\mathrm{comm}}\)、奖励惩罚 |
| 超过单个大模型 | 7B 基线 + 准确率–成本曲线 + 条件 |
| 多个性能指标 | 准确率、双方都对、救回/带偏、共识但都错、通信量、延迟 |
| RL | 团队奖励 + GRPO；多智能体/agentic RL |
| 数学建模/理论/仿真 | 分解、阈值、coverage、仿真、前沿 |

### 11.3 Slides（英文，10–20 页）

建议 13–15 页：

1. 题目 + 一句话问题
2. 协议图
3. 为什么计划共识（不是答案投票）
4. 核心三路对照
5. RL 设置（奖励 + GRPO）
6. 主结果（准确率、双方都对、成本）
7. 准确率–成本曲线 vs. 7B
8. 救回/带偏分解
9. RL 前后对照
10. 异质消融 / 条件
11. 机制案例
12. 局限
13. 结论 + 贡献

要求：一页一个观点；字少图大；每页能讲 30–60 秒；不要复制整段报告。

### 11.4 贡献表

| 成员 | 主要贡献 | 对应 artifact |
|---|---|---|
| P1（你） | 环境/prompt/parser/数据/评估/云会话/协调 | `src/environment.py`、`results/`、README |
| P2 | SFT/GRPO/RL 训练/基线 RL | `src/train_grpo.py`、checkpoint、训练曲线 |
| P3 | 理论/仿真/分析/图表/报告/slides | `src/theory.py`、`report/` |
| 全体 | pilot、读轨迹、写报告、最终检查 | 看板/DEVLOG |

### 11.5 提交清单

- [ ] 代码可运行；README 命令能复现主表。
- [ ] 数据/模型版本/种子/解码设置写清。
- [ ] 主表 + 准确率–成本图 + RL 曲线 + 分解图。
- [ ] 英文报告 PDF/Word；英文 slides（10–20 页）。
- [ ] 贡献表；团队项目说明每人做了什么。
- [ ] 文件命名规范；zip；提交入口/格式确认。
- [ ] 本地 + 云盘 + 成员各一份备份。
- [ ] 1/9 内部冻结；1/10 18:00 检查；22:59 前提交。

---

## 12. 今天就做（Day 0，12/16）

### 30 分钟版

- [ ] 建 Git repo（或共享盘），放 `README.md`、`TASKS.md`、`DEVLOG.md`。
- [ ] 把 2.4 的 TA 消息发给老师/TA。
- [ ] 建 `docs/protocol.md`，写下四阶段和输出标签。

### 2 小时版

- [ ] 以上三件。
- [ ] 把 `Project_Guide.md` / `Project_Plan.md` 发给两位队友，约 15 分钟异步阅读。
- [ ] 在 `TASKS.md` 建好看板；把 T1/T2/T3 放进 Doing；@ 两位队友。
- [ ] 测 HF 镜像：下载 MATH-500；如带宽允许，开始下 Qwen2.5-Math-1.5B-Instruct。
- [ ] 查一个云 GPU 供应商：24GB 卡、小时价、数据盘、是否支持 hf-mirror/ModelScope；把链接/价格发群里。
- [ ] 写下预算上限（建议 ¥300–600；最低 ¥150）。

### Day 0 完成定义

- repo 存在，three files（README/TASKS/DEVLOG）有内容；
- TA 消息已发；
- protocol spec v0 有；
- 两位队友知道自己 Week 1 的第一张卡；
- 云 GPU 预算/供应商有一个初步决定。

### Week 1 的第一张卡

- P1：T1 Day 0 bootstrap（repo + TA + spec）。
- P2：T2 云 GPU 账号 + 下载测试。
- P3：T3 数据准备/去重。
- 完成 T1/T2/T3 后，进入 T4–T6。

---

## 附录 A：TA 消息模板（英文）

> Subject: SI252 project scope check: heterogeneous models and number of nodes
>
> Dear [TA/Instructor],
>
> We are the team working on *Learning to Agree on a Plan for Collaborative Reasoning with Small Language Models*. Before finalizing our experiments, we would like to confirm two scope questions:
>
> 1. Our main experiment uses two instances of the same small model (different role prompts and sampling seeds, sharing a LoRA adapter), and we use a heterogeneous pair (different base models) as an ablation. Does this satisfy the course's “network of heterogeneous small models” requirement, or should the main experiment itself use heterogeneous models?
> 2. Is a two-model network sufficient, or do you expect more nodes? We plan to justify the two-model setup as the minimal unit for bidirectional consensus and to discuss larger networks as future work.
>
> Thank you!
>
> Best,
> [Team]

## 附录 B：实验记录模板

```
日期：
Owner：
实验 ID：
条件（C1b/C2/C3/C4/C5/C6/R1）：
模型（A/B/执行者）：
数据/题数：
种子/解码：
命令：
结果（准确率/双方都对/通信 token/总 token/解析失败率）：
异常/观察：
下一步：
```

## 附录 C：交接模板

```
日期：
完成：
未完成/卡住：
关键文件/命令：
风险：
下一步：
```

## 附录 D：本计划与用户回答的对应

| 你的回答 | 计划里的处理 |
|---|---|
| 只有 CPU / 需要租云 GPU | 第 9 节云 GPU 计划；本地 CPU 做协议/解析/单测/数据/写作 |
| 3 人、都忙、轮转 | 第 8 节 weekly primary + 看板 + backup；第 6 节每日只 1–2 件必须 |
| 每人 8–15h/周 | 每周负载按 8–15h 排；第一周最重；落后按 10.3 砍 |
| 只有 proposal | Week 1 从 repo/协议/pilot 开始；不假设已有代码 |
| HF 需代理、无 API | 第 3.9 节替代方案；下载用镜像/ModelScope；7B 本地做教师/基线 |
| TA 还没问 | 2.4 + 附录 A；12/17 前问；给出两种答复的预案 |
| 要每日清单 + TODO/Doing/Done | 第 6 节每日清单；第 7 节看板 |
| 计划中文、报告/slides 英文 | 本计划中文；第 11 节英文报告/slides 结构 |
| 保三路 + 大模型基线 + 一个 RL；砍时机/消息级 | 1.2/4.1 的 Must/Should/Stretch/Cut；明确砍掉 |

---

**最后一句**：这个计划的目标不是“做完 proposal 里的每一个字”，而是在 1 月 10 日前拿出一个**因果对照干净、成本算得清、RL 跑得起来、结论诚实**的项目。先让协议在 50 题上跑通，再谈规模。

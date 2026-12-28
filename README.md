# RoboFlow ICL 实验

在 RoboDojo 上比较 RoboICL 基线、示范内窗口筛选、跨示范检索。第二个环境提供 RoboTwin 2.0 串行评测桥接。只做仿真。GPU 端 agent 请先读 [AGENTS.md](AGENTS.md)。

## 先跑通一条

在 Linux GPU 机器上用有私仓权限的 GitHub 账号执行。普通 clone 即可。不要递归下载嵌套的另一套依赖。

```bash
git clone git@github.com:Hhankyangg/roboflow-icl-eval.git
cd roboflow-icl-eval
./lab init
./lab offline smoke
```

- init 需要 Bash、Git、curl 和 Python 3.11 venv、uv、Conda 中的一种。默认创建 .venv-policy 并安装四个一级子模块，校验提交，运行测试。
- offline smoke 下载一条约 172 MB 示范和六份小布局。它用真实训练图像和动作测试消息构造、校验与动作解析。响应由本地函数返回，没有模型调用或物理仿真。完整离线检查用 `./lab offline check` 和 `./lab offline retrieval`，首次需要网络。
- 需要换数据盘时，先从 .env.example 复制到 .env 并填写绝对路径。不要覆盖已有 .env。此文件用 Bash 加载，值用单引号包裹。环境变量也可直接 export，.env 中同名值优先。

## GPU 环境

建议 Ubuntu 22.04 x86_64、NVIDIA RTX、CUDA 12.8 工具链和支持 Vulkan 的驱动。先运行 nvidia-smi、nvcc --version、vulkaninfo --summary、git lfs version 和 df -h。容器要开放 graphics 能力。资产的 LFS 内容约 41.3 GB，缓存和展开目录各占一份，另有环境、示范、视频。建议至少留 200 GB 并监测空间。Ubuntu 缺少系统包时可安装 git-lfs、curl、build-essential、cmake、ffmpeg、libvulkan1、vulkan-tools、libxt6、libgl1、libglib2.0-0。

已有 Isaac Sim 5.1 / IsaacLab / cuRobo 环境可直接把 ROBOICL_SIM_PYTHON 指到该环境的 bin/python。策略端和仿真端 websockets 版本不同，不要合并环境。新建环境需 Conda，且用户已接受 NVIDIA 的 Isaac Sim 使用条款并设置 OMNI_KIT_ACCEPT_EULA=YES 后才执行 `./lab sim-install`。该脚本使用固定的 RoboDojo 安装步骤，在 work/sim 与 work/build 里安装和编译，跳过系统修改、全局 Conda 配置和嵌套模块。可从中断处重新执行。安装后保存 work/sim.freeze.txt。

```bash
./lab ready smoke
```

依次执行 doctor、prepare、缺失时下载完整 Assets、dry、replay、capture。无 API 调用。capture 只检查计划的第一个场景，查看结果目录里的 capture/capture_probe.json 和首尾 PNG。需要 3 路相机 × 10 帧、480×640 RGB、非黑屏。首次 shader 编译较慢。中断下载后可重跑 `./lab assets`。HF_ENDPOINT 可指向具有相同提交和 LFS 对象的镜像。ROBOICL_SIM_LD_PRELOAD 可指定仿真环境所需的 libstdc++.so.6。

## 模型与费用

RoboDojo 默认用对象指定 `act`。部分网关在解析响应的 `tool_choice` 时仅接受字符串。此时可设 `ASTRA_TOOL_CHOICE=required`，只允许一个严格的 `act` 工具，继续禁用并行调用。先用 `./lab replay smoke` 离线检查。此选项会生成独立结果目录，查看报告时使用相同设置。

在 .env 中填写 ASTRA_MODEL、ASTRA_ENDPOINT（完整 HTTPS 地址，以 /responses 结尾）、ASTRA_API_KEY、GPU。可设 ASTRA_REASONING_EFFORT，默认沿用 xhigh。必须支持 Responses API、图像、严格函数调用 act、多轮工具回执与对应的 reasoning 参数。RoboDojo 默认使用流式返回。若服务端在 response.completed 之前断流，可在 .env 中设置 ASTRA_STREAM=0 请求完整 JSON。两种模式分别记录结果，生成报告时保持运行时的设置。仅支持 Chat Completions 的接口不能直接跑。请用 ./lab 入口，它会覆盖上游协议内的服务地址。RoboDojo 运行时会把相机、示范、指令和状态发往你配置的服务，默认直连。不要把密钥写入 URL、命令行或仓库。先在服务商处设好费用上限。

```bash
./lab run smoke --limit 1
./lab report smoke
```

--limit 控制本次最多启动几条新轨迹。一条轨迹会有多轮请求和可能的重试，不能用它限制 token 或金额。建议先查 server.log、client.log、result.json 和 astra/，核对模型确实返回动作及实际费用，再扩量。

## 实验矩阵

|计划|轨迹数|设计|
|---|---:|---|
|smoke|1|deposit_coin 官方 one-shot，seed 0，layout 0|
|check|8|两任务各四种窗口策略，默认仅离线使用|
|pilot|18|deposit_coin 和 build_tower 各 3 个布局，official、random、event_coverage|
|retrieval|9|deposit_coin，3 个布局，对比 pair_random、pair_knn、pair_mmr|
|open|8|Open 八任务各一条，zero-shot，LIVE B25|
|extended|189|21 个 one-shot 任务 × 3 个布局 × 3 种窗口策略，按需启用|

执行某个计划时先用 plan 查看数量，prepare 构建示范，dry 对全部布局预检。例如已完成 smoke 后可执行

```bash
./lab plan pilot
./lab prepare pilot
./lab dry pilot
./lab run pilot --limit 2
./lab report pilot
```

替换 pilot 为 retrieval 可切换检索实验。自定义计划可以传 JSON 路径，参考 plans/。offline 的小布局只覆盖 check、smoke、pilot 和 retrieval。不同任务保持自适应动作长度，示范预算合计 12 个窗口，LIVE 12。窗口默认锚定首尾并满足动作限制。官方组严格使用归档起点。随机组用固定 seed 的随机优先级动态规划。事件覆盖统计夹爪变化与移动状态切换，结合时间覆盖选择。这里直接在原始 HDF5 上复用 DataFlow 算子，没有执行完整 Core Filter 管线。

retrieval 从锁定的 4 条训练示范里选 2 条，每条均匀取 6 个窗口。每个示范用首帧头部 RGB 缩到 32×24 后做 L2 归一化，以训练集平均向量作为固定查询。KNN 选最具代表性的轨迹，MMR 使用 0.7 相关性权重加入多样性。该对照不使用测试初始图像。不要把双示范和单示范的差异完全归因于检索算法。

## 续跑与结果

相同代码提交、模型、端点、协议、任务、筛选、seed、layout 共享已评分结果。smoke 的那一条会在 pilot 中复用。重复原命令可继续。切换代码提交或模型会生成独立目录。每次启动有独立目录，命令正常退出且评分有效才写 done.json。中断后按轨迹重跑，无法恢复到某个动作。保留原目录。若进程在写入 done.json 前遭强杀，先检查已有 result.json，避免重复计费。

- results/cases/ 下有输入身份、profile、dry 记录、每次日志、视频及官方评分。准备阶段的窗口和来源在 data/selected/ 下。未完成的轨迹在 CSV 留空。
- results/reports/ 下的 episodes.csv 和 summary.json 给出覆盖量、成功率 0–1、平均过程分 0–100 和中断数。使用官方逐条 success 和 score。官方已对策略异常给分时保留该分、标记 interrupted 并停止批次，排查后再继续。进程失败且没有有效评分的样本不计入分母。报告必须同时披露覆盖量和中断数。
- 在同一代码与模型设置下使用 report。保存历史 CSV 和身份文件。比较时先核对环境版本、任务、变体、seed、layout、动作预算与评测规则。把已有模型的逐条日志转换为相同 CSV 字段 task,seed,layout,method,success,score100,interrupted。下面命令报告候选相对基线的成功率百分点、平均分差、胜负平及中断。拒绝布局集合不同、重复或未完成的记录。只有论文均值时单独列出处和协议。

```bash
./lab compare candidate.csv event_coverage baseline.csv official
```

## RoboTwin 2.0

`./lab twin-init` 将固定提交放入 work/RoboTwin。用独立的 RoboTwin Python 环境，不能复用 RoboDojo cuRobo。已有 RoboTwin 环境时填写 ROBOTWIN_PYTHON，按需传 --root 指向同一提交。新环境按该提交 scripts/_install.sh、scripts/_download_assets.sh 安装。上游安装脚本会修改其环境内的 SAPIEN 和 mplib，需在专用环境从 RoboTwin 根目录运行。确保三路 RGB、endpose、qpos 可用。

```bash
./lab twin adjust_bottle
# 下行会调用付费 API
./lab twin adjust_bottle --episodes 1 --seed 0 --config demo_clean --run
```

首行只检查源码版本与任务文件。第二行通过官方串行评测循环调用本地适配器，默认零示范，预测两个 waypoint、执行一个，记录实际 attempt counter。可传 --pack 指向已验证的 DataFlow RoboTwin ContextPack，指令必须与当前 episode 一致。没有自动生成 RoboTwin 专用示范。结果在 results/twin/ 的 _result.txt、episodes.jsonl、protocol.json。按独立批次保存，不支持 RoboDojo 的断点续跑。RoboTwin 成功率单独报告。

## 复现边界与代码来源

- [RoboICL](https://github.com/Mosi-AI/RoboICL/tree/1b89788aa0c4527ad946771c7dbc123cbcca91cf) 的 MIT 源码、协议与上游测试，见 LICENSE 和 [上游说明](UPSTREAM.md)。本仓库修正自定义路径序列化、隔离仿真端密钥、增加双示范协议及下载与调度逻辑。
- selection/ 和 tests/test_operators.py 来自 embodied-data-flow 的 dfffeed2fdaa78edd09f84e899a0297ea192dc7a。保留 Apache 2.0 LICENSE 和 NOTICE，抽取了只读 ContextPack 辅助函数并调整导入。四个外部仓库见 configs/upstream.lock.json。
- 历史资产提交 0a709fe 已无法获取，原锁保存在 configs/data.paper.json。当前锁定公开资产 7289160159f99f9a65d3dc56921b053e14676326，发布标记 2026.12.01，含布局和对象更新。所有方法在同一版本重跑。official 指官方示范和协议，不能宣称复现原论文环境。19 条参考示范的 LFS 指针与归档哈希一致，build_tower 和 fill_pen_holder 走官方 release。organize_table 原对象缺失，保留校验并排除在 extended 外。
- 本机验证为 Apple M1 离线测试。28 项测试通过，真实 HDF5 上完成 8 组窗口预检和回放、9 组双示范预检和回放。两任务的 uniform 和官方起点相同。检索 seed 42 分别选出 random [3,0]、KNN [1,0]、MMR [1,3]。9 组中的不同布局只做文件预检，离线图像来自训练轨迹。未在本机运行 GPU 安装、完整资产下载、真实模型、闭环仿真或已有模型跑分。

## Layout 0 方法对照

`plans/layout0.json` 选用 21 个任务、seed 0、layout 0 和 5 个单示范方法，共 105 条。原有 official、random 和 event_coverage 之外，增加以下两个只读取训练集的筛选方法。12 段动作均按时间顺序、互不重叠，固定首尾，窗口长度随任务变化。

- `action_diversity` 对每个候选窗口，将双臂每步平移、旋转分别按任务允许的最大平移和转角归一化，夹爪使用开度差分。拼接后按欧氏距离做最远点采样。每次保留能让剩余窗口排得下的候选。并列时优先时间距离更远、起点更早的窗口。
- `visual_change` 计算窗口起始帧与执行后帧的头部和左右腕 RGB 平均绝对像素差。仅评分时用 BOX 缩到 64×48，以动态规划最大化总变化量。模型仍接收原有分辨率的图像。相机移动也会影响像素差。

按顺序运行 `layout0`、`retrieval0`（投币双示范 3 条）和 `open`（零示范 8 条）合计 116 条，三类结果分开统计。每个计划都可通过 `./lab plan`、`./lab prepare`、`./lab dry` 和 `./lab report` 检查。已有计分样本在切换代码提交后需单独核验并合并，避免跨提交重复计费。每个任务仅有一种初始布局，结论限于该布局。

### 头部相机标定对照

`plans/calibration.json` 只包含 cover_blocks、deposit_coin 和 press_by_number 的 Official，seed 0，Layout 0。默认 `ROBOICL_HEAD_INTRINSICS=runtime` 保持上游相机读数。在实测的 640×480 头部图像上，设置 `ROBOICL_HEAD_INTRINSICS=robodojo` 后先核对实时矩阵与 RoboDojo 相机配置，仅将实时头部图像的 fy 按方形像素设置为 fx。原始值和生效值均写入 head_calibration_context.jsonl。其他相机、示范、图像、评测条件和执行限幅保持原样。遇到未知内参或分辨率会拒绝使用该模式。

先执行 `./lab test`。每组固定环境变量并用 `./lab replay calibration` 离线验证示范和策略接口，再用 `./lab capture calibration` 检查首个仿真场景。replay 使用示范数据，无法验证真实运行时内参。启用修正后，对照原请求中的 TEST_RUNTIME 字段，检查 fy 由约 336.46 变为约 288.13。测试夹具采用 Build Tower 初始木板投影，仅用于离线核验。评测策略不读取物体坐标。调试时将两种标定和两种推理档位的结果分别统计；相机修正属于对上游协议的修改。

### Layout 0 全任务双示范

用 `./lab plan retrieval_all0` 查看 21 个任务 × 3 种检索方法。与 layout0 对齐 seed 0、Layout 0、筛选种子 42 和 12 个示范窗口。先做 `./lab prepare retrieval_all0`、`./lab dry retrieval_all0`，再按预算分批执行。若跨版本复用既有投币结果，执行时应从计划中排除 deposit_coin，用同一任务、布局和方法核对后合并。

保留投币原有的 configs/pool.json，其余 20 个任务按编号从 0 开始取前 4 条合格训练示范，锁定在 configs/retrieval-pools.json。存放至 data/retrieval-data/<task>/train，避免覆盖旧版单示范文件。每个方法用相同的四条候选，从每条选中的示范各取 6 个均匀窗口。若方法选中相同示范，保留顺序及各自的结果。与单示范比较时也改变了示范条数和取窗方式，只能解释为整套策略的差异。

每条示范必须从第 0 帧开始，并满足该任务的动作限制。swap_blocks 跳过编号 0 和 4，取 1、2、3、5。fill_egg_holder 跳过编号 2，取 0、1、3、4。跳过的示范及其后续补位均在模型推理前确定，仅依据训练数据。

### RoboTwin 2.0 单示范配对验证

限定 adjust_bottle、demo_clean、双臂 ALOHA-AgileX、一个评测种子。训练源与版本见 `configs/twin_pair_sources.json`。从该数据集下载清单中的三个压缩包，核对文件长度和 SHA-256。将对象与机器人解压到 RoboTwin 的 assets，按上游方式运行 scripts/update_embodiment_config_path.py。将训练包解压到数据目录。使用独立 Python 3.11 环境，实测 SAPIEN 3.0.0b1、mplib 0.2.1、cuRobo v0.7.8、warp-lang 1.12.0、PyTorch 2.4.1、SciPy 1.10.1、NumPy 1.26.4。此处只采 RGB、末端位姿和关节目标，未开启点云。

令 RT 指向指定 RoboTwin 源码，TRAIN 指向解压后的 aloha-agilex_clean_50 目录，PACK 指向一个新目录，三个变量都使用绝对路径。导出 ROBOTWIN_PYTHON。先做无 API 检查。

```bash
./lab test
./lab twin-prepare "$RT" "$TRAIN" "$PACK"
./lab twin adjust_bottle --root "$RT" --pair --pack "$PACK/event_coverage" --probe
./lab twin adjust_bottle --root "$RT" --pair --pack "$PACK/random" --probe
```

各组都从 episode0.hdf5 取得训练窗口。根据 URDF 将记录中的关节驱动目标变换到源末端位姿，用后两帧的目标生成两个世界坐标增量。夹爪目标直接取对应的关节指令。示范时间只按 250 Hz 仿真每 15 步采样估算。选择时锁定首尾，统一使用 138 个候选窗口。示范指令来自训练集的第一条含 upright 并且不指定手臂的合格描述。评测指令由官方评测器按实际种子生成。三视角分别为左腕、头部、右腕，原始 320×240 横拼。每组 12 个窗口，共 24 张训练图，首轮含实时画面共 25 张。模型每次预测两个目标，仿真先执行一个再观察。

上面的两条探测命令演示两种方法。每个 PACK 子目录对应一条单示范轨迹，可将命令中的子目录替换成下表中的任一项。

| 目录 | 选窗规则 |
| --- | --- |
| event_coverage | 夹爪事件和运动切换加上时间覆盖 |
| uniform | 在不重叠约束下尽量靠近 12 个等间隔时间点 |
| random、random_43、random_44 | 使用种子 42、43、44 随机赋予窗口优先级，在不重叠约束下最大化总优先级 |

RoboTwin 的夹爪规则 monotone_drive_v2 按训练示范的关节驱动目标识别事件。相邻变化小于等于 1e-6 视为停止。对累计行程至少为 0.1 的连续同向开合，标记起步、首次达到一半行程及最后一条指令，重合时去重。标记按动作的起始帧编号。窗口从 t 帧开始时只计入 t、t+1 两条动作。每个窗口的夹爪计数与原先的运动切换计数相加。训练 episode0 的左夹爪在 51、57、64 处触发，右夹爪没有变化。旧版按单步变化至少 0.1 检测，无法识别这次缓慢闭合。新规则只改变 Event Coverage 的选择，Random 42 的图像和动作沿用原样。比较时单独列出旧版，复用已经评测的 Random 42，三个 Random 种子共享同一个测试场景。

确认每组 probe.json 各有一次有效上移动作且 case-*.json 的实际种子、任务和指令完全相同。导出 EXPECT 为该 case 文件的绝对路径。设置 AutoDL 的 ASTRA_ENDPOINT、ASTRA_MODEL、ASTRA_REASONING_EFFORT 和仅在运行时提供的 ASTRA_API_KEY。下列每行均启动一条新的付费轨迹，重复运行会再次计费。

```bash
./lab twin adjust_bottle --root "$RT" --pair --pack "$PACK/event_coverage" --run --expect "$EXPECT"
./lab twin adjust_bottle --root "$RT" --pair --pack "$PACK/random" --run --expect "$EXPECT"
```

使用官方专家筛查有效场景，每条最多 400 次动作尝试。评测用官方 _result.txt、episodes.jsonl 和视频核对结果，费用统计取 budget.jsonl 的返回用量。probe 与正式评测目录隔离。RoboTwin 的成功标记为二元值，任务间的得分与 RoboDojo 分开报告。

### RoboTwin 2.0 十任务对比

任务和训练包校验值固定在 `configs/twin10.json`。使用与上节一致的环境、资产、模型和动作配置。每个任务单独解压官方 `dataset/<task>/aloha-agilex_clean_50.zip` 至 `$DATA/<task>`。三组共享同一条训练示范和官方评测器按种子 0 选取的第一个稳定场景。默认取 episode0。turn_switch 的 episode0 末端动作超限，按顺序取首尾动作均合格的 episode1，三组使用相同的替代示范。示范语言优先选择 seen 中第一条不指定左右的描述，找不到时用第一条有效描述。模型测试指令始终取自独立的评测场景。

下例仅准备训练示范并做不调用模型的检查。TASK 取清单中的任务名，PACK 指向新的输出目录。

```bash
./lab twin-prepare "$RT" "$DATA/$TASK/aloha-agilex_clean_50" "$PACK/$TASK" --task "$TASK"
for method in event_coverage uniform random; do
  ROBOICL_RESULTS_ROOT="$RESULTS/$TASK/$method" ./lab twin "$TASK" --root "$RT" --pair --pack "$PACK/$TASK/$method" --probe
done
```

每个方法选择 12 个两步窗口，首尾固定且动作不重叠。核对同一任务的三份 case 文件一致，确认 probe 的上移量、示范哈希和选窗种子，再按上节正式评测命令将任务、pack、结果目录和 EXPECT 替换为对应值。Random 仅用 42。每个任务每种方法一次，共 30 条，独立于 adjust_bottle 试跑。动作次数上限使用上游 _eval_step_limit.yml，开笔记本 700 步，叠积木和交接积木 800 步，其余 400 步。按官方二元成功标记汇总，并单列中断与 token 开销。

### Layout 0 follow-up

Use `plans/uniform0.json` for the original 21 available single-demo tasks
and `plans/generalization0.json` for 12 additional tasks × 9 methods.
Both use the standard layout 0, evaluation seed 0 and selection seed 42.
Run `./lab prepare PLAN` and `./lab dry PLAN` before paid runs.
The Generalization plan maps the internal `official` slot to a **reconstructed**
reference, separate from the published 22-task manifest. For each task we use
the first TRAIN episode in index order with valid frame zero and 12 valid
windows from `roboicl.reference.select_starts` at the configured horizon.
All six single-demo conditions share that episode. The three two-demo methods
share the first four TRAIN episodes with a valid initial window and use six
windows per selected episode. See the versioned manifests under `configs/`.
Uniform and reference windows can coincide. Independent runs with identical
starts measure rollout variability and cannot establish a selection effect.

### RoboTwin 2.0 全任务单场景对比

`configs/twin50.json` 固定 50 个任务及 ALOHA-AgileX clean 训练压缩包的版本、长度和 SHA-256。沿用十任务设置和准备命令。按训练编号从小到大选择首条通过首尾动作检查且能提供足量窗口的示范，记录文件名和校验值。每种方法使用同一条训练示范。旧任务沿用已锁定的示范和评测场景，adjust_bottle 只取修复版 Event Coverage、Uniform 和 Random 42。

共 150 个任务与方法组合。每个任务在 demo_clean 下测试一个通过专家检查的场景，使用默认 seen 指令。每个新任务先执行不调用模型的探测，正式评测的三组均通过 --expect 核验任务、种子、指令和动作类型。临时错误最多重试两次。中断保留日志并从有效分母中排除。按三组均有官方判分的任务做配对比较。本设置是单示范选窗实验，未覆盖官方榜单每任务每场景 100 次的 Clean 与 Randomized 双场景测试。

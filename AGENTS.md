# GPU 机器执行单

用户目标是纯仿真 ICL 对照。默认先完成无 API 检查。避免改动上游模块、其他 Conda 环境和历史结果。不要输出 .env、密钥、完整请求或签名链接。只用 ./lab 作为入口，先读 README.md。

1. 在仓库根目录记录 git rev-parse HEAD，检查 nvidia-smi、df -h .、git lfs version、nvcc --version、vulkaninfo --summary、ffmpeg。确认有 RTX 渲染能力，容器需 graphics 和 Vulkan。先确定数据盘和 GPU，路径均用绝对路径。不要覆盖已有 .env。
2. ./lab init 然后 ./lab offline smoke。预期 28 tests passed 和 5 actions; offline only。若无法下载，检查 HTTPS、代理、HF_ENDPOINT。不可换哈希、不可用空文件伪装数据。不要 git submodule update --recursive。
3. 优先复用专用的 Isaac Sim 5.1 环境，填 ROBOICL_SIM_PYTHON。否则按 README 新建 work/sim，确认用户已经接受所需许可后执行 ./lab sim-install。没有 GPU 时仍可完成 ./lab offline check 和 ./lab offline retrieval。
4. 执行 ./lab ready smoke。允许长时间的 LFS 下载和 shader 编译。失败时定位 logs 内最早的错误，查看 results/cases 下最新的 client.log、server.log、status.json。如出现 git-lfs 指针，先检查 git lfs env 和磁盘，重跑 ./lab assets。相机黑屏先检查 graphics、ICD 和显卡能力。不要降低 RGB、IK、来源、动作或评分校验。
5. 看到 capture_complete_no_api 并核对 PNG 后，按用户授权的 API 预算执行 ./lab run smoke --limit 1。未提供 API 或未授权费用时只交付第 4 步结果。遇到 401、429、400、模型不支持工具或中断评分时先停批次。不要用循环反复重试付费任务。检查 Responses 流式协议、指定的模型和完整 URL。不要擅自切换服务或模型。
6. ./lab report smoke。确认 scored、interrupted=0、有动作以及有效的 evaluator 结果。success=0 也可能是正常完成的实验，不要为了刷成功率重跑。按用户指定范围逐步运行 pilot、retrieval，先 prepare 再 dry 再 run，每次明确 --limit。未经用户指定不要直接全跑 extended。不要在批次中途切换代码提交。GPU 机器上的并发先保持为一。
7. 交付每个报告的实际路径、commit、环境版本、任务布局覆盖、API 用量（若有）、中断、成功率和分数。缺失项明确说明。与已有模型用 ./lab compare 比较同一协议同一批布局。在独立 RoboTwin 环境里单独执行第二个 benchmark，步骤见 README。禁止把离线回放当作真实模型表现。

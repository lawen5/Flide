# Flide 0.2.5 移植验证

本分支以 OmniJev/Flide `e54c0ca` 为第一父提交，合入本地 `main` 的 `e8f1586`。两个提交都保留在 Git 历史中。

## 部署差异

| 功能 | 移植后的行为 |
| --- | --- |
| 服务预算 | 原参数 `--max-batch-tokens` 同时控制在线轮次和引擎微批次。单独传 `--budget` 沿用上游语义。两个参数同时使用时必须相等。都不传时按 0.2.5 自动选择，旧部署如需固定 65536，显式指定 `--max-batch-tokens 65536`。 |
| 认证 | 指定 API Key 后默认保护所有路由，包括 `/health`。设置 `FLIDE_PUBLIC_HEALTH=1` 可允许无密钥健康检查。重复的授权头会被拒绝。 |
| 可观测性 | `/stats` 包含显存、批次限制和图数量。`/stats?memory_details=true` 增加图形状和显存池信息，支持多前端转发。 |
| 响应和限流 | 保留 `--no-meta`、`create_app(include_meta=...)`、排队和并发限制、KnowLine 问题数和请求 token 限制。 |
| 量化 | 原生 FP8 专家权重沿用上游加载路径，支持拆分、融合和块缩放。NVFP4 只用于带 ModelOpt 元数据的 Qwen3.5 MoE 专家权重，要求单卡 SM120、BF16 和 direct 加载。 |
| 推理内核 | 恢复可选 CuTe 注意力、跨请求长度的元数据复用、SwiGLU 和 FP8 融合、MoE 合并与残差归一化融合。FP32 和 ROCm 使用分步合并以保证兼容性。 |
| GDN 和调度 | 上游 `gdn.flat` 已按索引共享前缀状态并整段归一化。保留本地分段归一化接口，在上游运行路径验证索引与复制状态等价。CUDA 使用独立线程收集结果，允许同时提交下一轮。 |

## 实测

使用 NVIDIA RTX 4090 D、Python 3.12、PyTorch 2.14.0+cu130、Triton 3.9.0 和 Transformers 5.15.0。pytest 模块合并运行，独立脚本按 `tests/run.py` 的命令分别启动。431 项功能测试和 3 项 SM120 离线编译测试通过，18 项跳过。88 个独立脚本中 76 个通过，12 个报告全部或部分跳过。注意力脚本返回 PASS，退出时 Triton 的 nanobind 输出了对象泄漏警告。Wheel 构建和压缩包内容校验通过。

另用 Triton 3.8.0、Transformers 5.27.1、MLX 0.33.0 CPU 后端和 PyAV 19.1.0 复测。pytest 通过 462 项，跳过 11 项，涉及 Metal GPU 和匹配 FFmpeg 命令行库的音频对比。另复测 13 个独立脚本，10 个通过，3 个跳过 SM120 部分，Qwen4 PLE 的 CPU 参考对比通过。两组数据有重叠，不能相加。

以本地 KnowLine-0.8B-Gen1 检查退款和航班两个问题。每种模式运行一次单请求和一批三个请求，其中一个输入重复。比较答案、token 用量及批量执行路径，并验证在线调度与同批直接推理的输出一致。BF16、FP8、批次一致性、128 token 分块预填充、前缀树和 CUDA Graph 六种配置的结果分别与上游 0.2.5 相同。不同模式之间没有要求分数相等。

与旧版 `main` 对比，每种配置有 8 个概率值，包含重复样本。下表只描述本次小样本，不能推断生产数据精度。依赖分数阈值的部署需要用自己的边界样本重新核对。

| 配置 | 最大绝对概率差 | 以 0.5 为阈值的判定变化 |
| --- | ---: | ---: |
| BF16 | 0.005095 | 0/8 |
| FP8 | 0.045025 | 0/8 |
| 批次一致性 | 0.003099 | 0/8 |

## 复测

在已按目标 GPU 安装匹配的 PyTorch 和 Triton 的环境运行以下命令。

```bash
python -m pip install -e . pytest httpx
python tests/run.py --json /tmp/flide-results.json
```

在 SM120 机器安装 `python -m pip install -e '.[cute]'` 后再次运行，核对 CuTe 和 NVFP4 用例未跳过。当前机器验证了 NVFP4 检查点加载、源权重精度、缺失缩放参数处理、合并计算和 SM120 目标代码编译。原生 FP4 指令、CuTe 执行和性能仍需 SM120 实机验证。多 GPU 张量并行和 AMD 硬件未实测。

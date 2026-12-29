# 显存管理验收

| 阶段 | 已覆盖 | 仍需验证 |
|---|---|---|
| P5 临时工作区 | 投影输出复用、分段流预订与回收。量化输入和动态缩放系数由 PyTorch 管理 | 不同批次和模型下的工作区外显存峰值 |
| P6 CUDA Graph、量化、TP | 启动抽样和正式录图、不同前缀长度与读取位置共用命中图、分页分段流图与 packed 交替续写、预算超限回退、量化输出对照、TP 各卡图形状协商及故障模拟 | 多卡 NCCL 实测。TP 开启前缀缓存或执行分段流时走 packed |
| P7 稳定性与性能 | 可重复运行的验收脚本、单卡 5 分钟压力测试、8 客户端并发和缓存关闭对照 | 独占设备的长期运行、业务输入精度与延迟目标 |

## 复现

在仓库根目录运行，`MODEL` 指向模型目录。示例使用已安装对应格式插件的 Qwen3.5 决策模型。其他已接入显存池的因果模型需要按其配置选择格式、长度与预算。只在支持分块的模型上指定 `--prefill-chunk`。

```bash
FLIDE_TEST_KNOWLINE="$MODEL" python -m pytest -q \
  tests/test_layer_workspace.py tests/test_stream_pool.py \
  tests/test_tp_graph_sync.py tests/test_tp_memory.py tests/test_tp_startup.py \
  tests/test_memory_capacity.py tests/test_graph_budget.py tests/test_prefix_hit_budget.py \
  tests/test_runtime_pools.py tests/test_memory_soak.py

python -m benchmarks.memory_soak --model "$MODEL" --format knowline \
  --session-cache-gb 0.2 --budget 1024 --tokens 1024 1279 --clients 2 \
  --prefix-tree --prefill-chunk 256 --no-cuda-graphs --require-eviction \
  --seconds 300 --sample-every 100 > soak.jsonl

python -m benchmarks.memory_soak --model "$MODEL" --format knowline \
  --session-cache-gb 0.2 --budget 1024 --tokens 1024 1279 --clients 1 \
  --prefix-tree --prefill-chunk 256 --require-graph --require-eviction \
  --quantize int8 --batch-invariant --max-relative-error 0 --rounds 15
```

每种配置在独立进程运行。长测可将时长改成 `--seconds 86400`。关缓存对照去掉 `--prefix-tree` 和 `--require-eviction`。TP 可在有足够设备时加 `--tp 2`，显存采样来自主进程所在设备。测试普通 TP 图时应关掉前缀缓存和分块，并选用支持图的形状。当前 INT8 校准仍限单卡。双卡实测用例覆盖启动录图、缺失形状回退、多次回放以及分段流续写，缺少设备或模型时跳过。

- 脚本按固定随机种子生成 token，走在线调度器。每轮先提交一批新前缀，再重复同一批请求。重复批次可能部分未命中，实际命中和图回放以计数器为准。比较的是最后一行隐藏向量的相对 L2 误差，默认上限 0.1。测试不包含 HTTP、分词或业务分类准确率。
- 输出为 JSON Lines。`baseline` 在预热并清空缓存后采样，包含启动时的 `profile`。`sample` 在同步和事件回收后检查预算、物理块与租约，允许工作区的常驻租约。`summary` 包含冷算与重复批次延迟、总吞吐、命中、淘汰、清空后的显存变化。延迟包含排队、计算和输出回传，吞吐排除构造输入、校验和同步采样耗时。逻辑 token 数含命中部分。
- 执行异常、超时、前缀复用或指定的回放与淘汰未发生、OOM 或分配重试增加、租约异常、清空后块未归还、误差超限都会返回非零状态。清空后已分配显存增长上限默认 64 MiB，可用 `--max-growth-mib` 收紧。保留显存和非活跃分块字节数单独记录。
- 性能门槛仅在验收脚本生效。可根据相同设备、模型和负载的基线指定 `--max-p99-ms` 和 `--min-requests-per-s`。不指定时只记录性能结果。

## 启动录图回归

- `tests/test_graph_budget.py` 和 `tests/test_stream_pool.py` 检查每组最多抽样两档、临时图释放、正式地址绑定、未采样形状预热以及缺图回退。
- `tests/test_prefix_hit_budget.py` 和 `tests/test_memory_capacity.py` 检查手动和自动显存预算、探测失败、超额图撤销、临时峰值预留和在线请求不补录。
- `tests/test_layer_workspace.py` 验证同一张命中图跨不同页数、不同读取位置回放。多分支、多位置、中间层和未录制的长度与普通计算对照。

## 单卡样本

RTX 4090 D，KnowLine-0.8B-Gen1，设备同时运行其他任务。以下延迟只用于复现实验，不能据此确定生产吞吐上限。

- 两条分段流分别执行图回放、packed 中间层读取、图回放续写和结束段。默认模式按相同图形状比对，开启前缀树的 BF16 用例在相同边界舍入参考状态。开启 `--batch-invariant` 时与全程 packed 比对。三组输出均逐元素一致。复制计数仅包含两次续写时未满尾页的有效 KV 行，字节数与各层行宽之和乘以实际复制行数一致。
- 5 分钟分块压测完成 682 轮、2728 个请求、1404 次淘汰。冷算 P50/P99 为 212.40/478.82 ms，重复批次为 34.81/222.01 ms，总吞吐 9.11 请求/秒。无 OOM、分配重试和执行阶段容量错误。清空后 156 块全部可用，已分配、保留和非活跃分块字节数均回到预热基线。
- 8 客户端、128 和 193 token、门槛 128、预算 0.3 GiB，关闭分块和图。25 轮共 400 请求，淘汰 260 次，清空后 253 块全部可用。关缓存的分块对照共 120 请求，命中数为 0，累计分块计算 107520 token。
- 由 PyTorch 管理量化临时张量时，INT8 开启 `--batch-invariant`，15 次完整命中图回放的隐藏向量与冷算逐元素一致。FP8 使用默认计算模式，同组输入的最大相对 L2 误差为 6.46%。两组各发生 10 次淘汰，清空后已分配显存均回到预热基线。
- 基线提交 `8c36c8a` 的默认 INT8 模式曾测得 14.63% 的最大相对 L2 误差，超过默认门槛。批次不变模式的测试结果只适用于开启该选项的配置。

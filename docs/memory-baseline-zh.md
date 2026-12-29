# Qwen3.5 显存基线（P0）

## 复现

在独立的单副本服务上执行。单卡 CUDA Qwen3.5 使用统一显存池。保留相同的 `--session-cache-gb` 预算，分别开启和关闭 `--prefix-tree` 可比较跨请求缓存。要隔离 CUDA Graph 影响，两组都加 `--no-cuda-graphs`。复现历史图模式基线需要使用当时的版本。

```bash
FLIDE_MEMORY_PROFILE=1 python -m flide.cli serve \
  --model "$MODEL" --host 127.0.0.1 --port 18731 \
  --session-cache-gb 1 --session-min-tokens 128 --prefix-tree \
  --planners 1 --budget 8192 --max-batch-tokens 8192
```

待服务就绪后在另一终端执行。

```bash
curl 'http://127.0.0.1:18731/stats?memory_details=true'
python benchmarks/memory_baseline.py --url http://127.0.0.1:18731 \
  --words 256 1024 2048 --clients 1 3 --repeats 2 > baseline.jsonl
```

每组使用独立的文本前缀，每个客户端先发送一次，再原样重复两次。每行包含一轮请求的延迟、实际 usage、计数增量和请求完成后的完整统计。用 `delta.hits` 核实是否命中，用 `delta.rounds` 检查服务端如何分批。脚本不清空缓存，不重置峰值。比较单组独立峰值时，每组重启服务并只传一个长度和一个并发数。并发流量、调度和图预热都会影响结果。

## 统计口径

- 默认 `/stats` 延用 `memory` 中的 PyTorch 分配器计数。新增 `inactive_split_ratio` 为 inactive split 字节除以 reserved 字节，分母为零时返回 0。仅作为 native 分配器的碎片参考，不能把所有未分配的保留显存视为碎片。
- `/stats?memory_details=true` 的 `memory.decoder.layers` 和 `totals` 给出当前进程的解码层权重与缓冲区、会话 KV、GDN 和卷积状态字节数。权重按底层存储去重，共享存储记在首次出现的层。缓存按每个保留张量的实际形状和 dtype 统计逻辑字节，不含对齐、图缓冲区、独立直播流、嵌入层及输出头。查询会遍历缓存，建议在各轮结束后采样。
- 只有启动时设置 `FLIDE_MEMORY_PROFILE=1` 才会采集以下两项。计数从模型初始化开始，包含预热。采集只读张量元数据，不同步 GPU。
- `memory.temporary_peak_bytes` 记录各观测点出现过的最大张量组字节数。QKV 含门控投影，GDN 分别记录输入投影与输出状态，KV context 记录动态上下文缓冲区，MoE 记录路由、专家输出及共享输出同时存活时的大小。不同组的峰值不能相加，内核内部临时空间不在此列。CUDA Graph 记录捕获时的形状，回放不重新执行 Python 采样。进程总峰值见 `peak_allocated_bytes`。
- `memory.copy_bytes` 记录历史 KV 恢复、KV/GDN/Conv 快照以及 Radix 接管张量时的额外克隆。按目标有效载荷计一次，不加读写双倍开销，不含内部暂存、精度转换和对齐填充。用前后差值排除预热。脚本中的 `delta` 同时给出分配重试、OOM、各类缓存净增量和命中数。

## 实测

KnowLine-0.8B-Gen1，RTX 4090 D，PyTorch 2.14.0，Triton 3.9.0，BF16，FP32 状态，Prefix Tree。两种模式各用一个新服务，按表中顺序运行。显存单位均为 MiB。allocated 为冷请求结束时当前进程的累计占用，缓存增量为该组新保留的 KV、GDN 和 Conv 合计，恢复量为该组每轮热请求的 KV 复制量。

| 重复词数 | 每请求 input_tokens | 客户端 | eager allocated | Graph allocated | 缓存增量 | 热 KV 恢复 |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 758 | 1 | 1683.2 | 5003.9 | 22.90 | 3 |
| 256 | 758 | 3 | 1751.9 | 5072.6 | 68.70 | 9 |
| 1024 | 2294 | 1 | 1813.6 | 5133.6 | 50.74 | 12 |
| 1024 | 2294 | 3 | 1975.8 | 5310.1 | 152.23 | 36 |
| 2048 | 4342 | 1 | 2039.6 | 5377.0 | 62.74 | 24 |
| 2048 | 4342 | 3 | 2228.3 | 5566.2 | 188.23 | 72 |

两次运行各 36 个请求，12 次未命中、24 次命中，均无淘汰、分配重试或 OOM。最长输入的 3 个并发冷请求在 eager 下分成 3 轮。两种模式结束时会话均占 545.53 MiB，其中 KV 168.66 MiB，GDN 360 MiB，Conv 16.88 MiB。每轮采样的逐层合计均与 `sessions.bytes` 一致。

| 指标 | eager | Graph |
|---|---:|---:|
| 进程分配峰值（含预热） | 2668.1 | 6052.4 |
| QKV 投影峰值 | 67.21 | 160 |
| GDN 投影峰值 | 107.95 | 257 |
| GDN 输出状态峰值 | 9 | 160 |
| Radix 额外 KV 克隆 | 0 | 168.66 |
| Radix 额外状态克隆 | 0 | 226.13 |

Graph 服务捕获 420 张图，捕获失败数为 0。该模型使用稠密 FFN，MoE 观测值为 0。以上结果仅用于本模型和负载的优化前对照。P0 保留现有分配、缓存淘汰及计算路径。

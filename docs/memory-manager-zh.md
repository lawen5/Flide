# Runtime 显存管理

## 模型接入

CUDA 引擎在每个参与计算的设备加载权重后调用 `backbone.memory_spec(mark_dtype)`。模型返回 `MemorySpec` 描述显存需求，Runtime 根据规格计算容量、分配物理存储并提供张量视图。未实现该接口的扩展可以继续使用原来的存储接口。

| 模型 | 已接入的资源 | 开启跨请求缓存 |
|---|---|---|
| Qwen3.5 Dense 和 MoE | 物理块、KV、GDN 与卷积历史、逐层工作区 | `--prefix-tree` |
| Qwen2、Qwen3 与 Qwen3 MoE | 打包输入、稠密 QKV 工作区与全注意力 KV 页 | `--prefix-tree` |
| Gemma4 | 打包输入、稠密 QKV 工作区、全注意力与滑动窗口两组 KV 页，跳过共享 KV 的层 | `--prefix-tree` |
| Qwen4 | 打包输入、GDN、常规注意力和稠密 FFN 工作区 | 暂不支持，QSA 与 PLE 依赖原始序列 |
| LFM2、LFM3 | 继续由各自的后端管理 | 当前没有接入跨请求状态恢复 |

`AttentionSpec` 声明层号、KV 头数、头维度和可选窗口。每个 `RecurrentSpec` 描述一层循环状态与卷积历史。工作区按算子声明每个输入 token、每个前缀层级和每个历史 token 的字节数，逐层执行时只取同时存活的最大需求。模型专用的状态写入、窗口更新和命中图仍由后端提供。仅声明规格不会自动获得树执行能力。

上表已接入工作区的 CUDA 模型使用 `--session-cache-gb` 控制每张卡的工作区和历史块总预算。默认值、0 和 `auto` 都按启动采样自动规划。正数指定每卡 GiB 上限，容量检查会拒绝大于可用显存的显式值。关闭前缀缓存、无需分块历史且没有分段流预留时，池内仅分配工作区。模型权重、CUDA Graph 和算子在工作区之外的临时显存另计。

旧命令如果只设置预算，需要加上 `--prefix-tree` 才能继续跨请求复用前缀。导入外部 KV 的 `serve --vllm-kv` 会自动启用前缀复用。外部 KV 只在导入设备上可见，因此该模式要求 `--tp 1`。默认保存门槛为 1024 token，`--session-min-tokens` 可覆盖。模型须支持因果前缀恢复。Qwen4、非因果格式、多适配器和 midloop 组合不支持此开关。

引擎通过 `BlockPool` 规划工作区和历史存储，`HybridMemoryManager` 持有编号分配器。在线调度使用共同的准入与预订入口。两种布局保留各自的内核访问方式。

- `BlockPool` 让 KV 与循环状态共享物理块。`LayerWorkspace` 独立管理工作区借用、流同步和逐层复用。两者共用预算，在预热完成后分别预分配。工作区在预热期间按需扩容，服务期间容量锁定。详细容量和准入行为见 [状态与 KV 共享显存池](block-pool-zh.md)。
- `KVArena` 在启用会话缓存时一次预分配连续存储，各层的 K、V 都是该存储的视图。每组按 64 个 token 分页，独立分配页号。预算包含每组一个供 CUDA Graph 填充写入的保留页。零容量图预热只分配保留页。先为达到保存门槛的前缀留出最少页数，再按两倍窗口长度估算两组占比，分配剩余字节。任一组无法容纳的保存请求会跳过，不淘汰已有条目。通过 `/stats` 的 `memory.kv_store` 查看总分配量、可用容量和各组剩余页数。

使用 packed 输入的工作区按最大单次前向行数固定预留输入区，每行 48 字节。混合模型还为页表、写入槽号和树形范围表预留独立的索引区。算子只在剩余的计算区复用临时空间。输入和索引计入同一工作区预算，各卡使用相同的分区大小。

Qwen2、Qwen3 和 Gemma4 在 packed 前向中将每个请求的历史 KV 展开到预分配工作区。多个请求可以共用一份缓存页，展开时每个请求各占一段连续空间。在线准入和离线拆批都按完整前缀行数之和、每行 KV 字节数和新增 token 的投影开销检查容量。同一组的层复用这段空间，Gemma4 的全注意力与滑动窗口分别留出空间，供后续共享层读取。

会话图可以在一轮内共享至少 512 token 的对齐前缀。低于 `--session-min-tokens` 的共享结果只供本轮使用，结束或失败时释放。若多次保存同一前缀，后续请求使用树中仍有效的 KV 页。

纯 KV 模型可以从更长的缓存中借用已经核对过的完整页。例如只保存了 2048 token，后续请求共享前 1050 token，且门槛为 1024 时，可以从第 1024 个 token 后继续。借用期间固定持有这些页的节点，避免淘汰时提前回收。若滑动窗口已丢弃所需历史行，会继续查找其他可用的短前缀。混合模型还需要同一位置的循环状态。前缀树在最后一个子节点淘汰后回收空祖先，仍有读者的节点等解除固定后再清理。

纯 KV 和混合模型都通过 `RadixKVArena` 匹配前缀。纯 KV 通过页号和组内行号读写，预留写入页时保护本轮读者。混合模型的临时分块历史和持久检查点共用一组物理块，按 CUDA 事件回收。每个 KV 块按层排列，同一层的 K 和 V 分别按 token 连续存放，所有层共用块号。Qwen3.5 完整命中图与普通前向共用打包输入和页表，图特有的派生张量和 GDN 地址映射仍单独保留。混合模型的普通 KV 写入在 GPU 上生成每行一个 int64 的目标槽号，尾页复制单独完成。统一池和外部快照混用时，池内历史直接按页读取。部分量化、稀疏注意力和其他临时张量仍由 PyTorch 分配。

## 临时工作区与分段流

- `LayerWorkspace` 把打包输入、索引、计算临时区和可选的 FP32 累积区分开。部分稠密投影的输出直接写入工作区。量化输入、动态缩放系数和 INT8 Split-K 累加张量由 PyTorch 分配。跨层使用的输出仍持有独立存储。各后端的覆盖范围见[状态与 KV 共享显存池](block-pool-zh.md)。
- 支持分块的混合模型可在格式上声明 `live_streams = True`。单卡启动时为这类格式规划流历史，即使关闭前缀缓存和分块也可以跨段恢复。TP 继续预留分段流容量。工作区优先，历史从同一预算余量中分配。`--stream-cache-gb` 默认 2 GiB，控制流历史的保留量。开启前缀缓存或分块时，流与其他历史共用块池。
- 每个流的 `StreamCheckpoint` 只供相同流的后续段使用。在线和离线执行都先固定源块、预订目标块。完整 KV 页共享，旧尾页保留到新段成功写入，流结束或淘汰时释放引用。即使图可以容纳单次计算，写入历史也需要预订成功。
- 受管流以完整检查点计费，包含继承的 KV 页。单条超限时在计算前拒绝，并保留上次成功的检查点。设置 `--stream-cache-gb 0` 后只能运行无需保留历史的结束段。同一轮的读者先固定，轮末按最近使用顺序回收超额历史，已淘汰的流不能直接续写。
- 空闲块不够时，分段流的必需写入先回收空闲流，再回收空闲前缀。普通分块计算的必需历史优先回收空闲前缀。可选的前缀保存不会挤掉分段流。任何写入都不能回收仍有读写租约或未完成 GPU 事件的块。
- 单卡 Qwen3.5 的分段流图与 packed 前向轮换使用同一检查点。每轮更新页表、循环状态块号和写入位置，图直接读写池内 KV、GDN 和卷积窗口。完整页只传块号，续写时仅复制未满尾页的有效行。结束段直接读取已保存的页和当前输入，无需写入历史。未声明流能力且没有历史块的单卡格式仍可走原有快照接口。

## CUDA Graph 和启动预算

- 受管 CUDA 引擎在启动时确定普通图形状。无需绑定 KV 地址的图可以直接保留。使用 Python 接口的 `capture=False` 可关闭录图。
- Qwen2、Qwen3 和 Gemma4 会话图、单卡 Qwen3.5 分段流图及完整命中图通过 `GraphPlan` 规划。每组最多抽样两种代表形状。Gemma4 分别抽取最大冷保存和最大续写形状，其他组按候选形状从大到小选取。实际 KV 地址确定后，正式绑定时只录制预算允许且探测未失败的形状。未采样形状先做一次普通前向预热。服务期间没有对应图时，使用经过容量检查的 packed 前向。
- 每次采样取设备空闲显存减少量、PyTorch 保留量和分配量增量中的最大值。第一张图可能包含共用缓冲区。后续未采样形状按最后一次成功采样的增量估算，每张至少留 1 MiB。采样全部失败则跳过该组。会话图和分段流图在显存采样时已占用的部分不再重复扣减。命中图使用独立的临时图池，正式规划时按候选顺序逐档预留。例如每档预计占 8 MiB，余量为 31 MiB 时只预留 24 MiB。正式录图的实测增量达到预算后，停止录制后续档位。
- `/stats` 中 `memory.pool_profile` 的 `graph_planned_count`、`graph_sample_count` 分别统计这些组的候选形状和成功样本数。`graph_estimate_bytes` 是它们的总估算值，`graph_additional_bytes` 是从剩余空间实际扣减的额外预留。`graph_budget_skips` 统计规划及绑定时因预算不足跳过的形状。完整命中图的形状和回退条件见[状态与 KV 共享显存池](block-pool-zh.md#当前范围)。

## 张量并行

- 使用已有的 CUDA TP 加载器。每个 rank 按本地分片生成布局，启动时核对各卡的层、页和工作区规格。仅接受相同布局，原有模型的 TP 支持范围保持不变。
- 各 rank 同步执行两次预热，汇报工作区峰值、其他临时显存峰值和剩余显存。统一采用各卡可用预算的最小值和工作区峰值的最大值。查看 `/stats` 中的 `memory.pool_profile.rank_available_bytes` 和 `tp_size`。
- rank 0 负责准入、分配、前缀索引与淘汰。各卡预分配本地存储，收到相同的页号和状态块号，在本地分片上重建视图。安装失败时释放已安装的工作区和块池。每次前向传输作业和地址元数据，KV 与状态数据留在各自的卡上。
- TP 开启前缀复用时使用 packed 前向，不捕获命中图或运行单卡树形内核。Qwen3.5 的分块预填充在各卡使用相同的历史块号。使用 BF16 检查点时，各卡从本地工作区读取预分配的 FP32 累积区，只需同步是否使用该区域，无需发送地址或块号。
- TP 分段流使用 packed 前向，各卡根据相同的块号恢复本地数据。只有必需的历史写入可以淘汰空闲流。
- 启用普通 CUDA Graph 时，rank 0 在启动时取各卡已捕获形状的交集。形状缺失时在派发前选择 packed，已确认的普通回放无需逐次等待各卡回复。派发后任一进程意外退出或无法执行已确认的图，将中止该组 worker。
- 启动采样时同时监控 rank 0 和其他 rank。任一 rank 报错或控制管道断开时中止本次启动并清理 worker。每次启动控制交互最多等待 600 秒。普通派发通过可复用的发送线程写入管道，整次广播也最多等待 600 秒。超时或只发到部分卡时中止整组。普通派发完成仅表示本机已写入，GPU 集合通信仍有自己的超时机制。

## 底层 ID 管理器

HybridMemoryManager 管理一个设备上的物理编号、写权限、引用和复用时机。预算是后续张量池的布局计划，初始化只创建主机端元数据，不申请对应大小的显存。使用统一池的引擎已自动初始化管理器，可通过 `/stats` 的 `memory.id_manager` 查看。引擎已有 RadixKVArena 时，ID 绑定使用该树的节点和 SLRU 顺序，不创建另一个淘汰队列。

### 准入与回收

- 分配器在租约或 GPU 事件引用变化时维护忙碌块集合。同一物理块被多个请求持有只计一次，从活跃转为等待 GPU 完成时仍占用容量。只有缓存引用的块可以参与淘汰。统一池的 `busy_count()` 直接读取集合大小，`busy_blocks()` 为诊断提供独立快照。
- 调度器先检查事件完成情况，再按请求增量计算需要保留的前缀块。全是只读命中时可跳过逐块检查。遇到需要私有历史的请求时，计入忙碌块、本轮额外保留的块和新增私有块。并发回收改变了忙碌块集合时，只重新检查本轮已选的前缀。
- 在线收集结果时调用 `collect()`。容量不足时，调度器释放管理器锁等待通知，定时查询各流的事件并检查请求是否取消。后提交的事件可以先回收。同步分块预填充只等待已提交任务，避免等待当前请求持有的资源。跨流读取仍通过 `wait_event` 建立依赖。
- `ManagedPrefix` 为缓存层提供所有权校验和引用更新接口。`PrefixCheckpoint` 负责校验检查点布局、选择可继承的完整 KV 页，并在发布和撤销时更新共享字节数。管理器只校验租约和物理块范围。

## 布局与预算

以下是独立调用底层管理器的示例，使用固定数量的状态槽。实际混合模型引擎由 `BlockPool.capacity_plan` 规划共享块，无需指定槽数。示例预算应先扣除模型、图、其他常驻分配及安全余量。不要和原有缓存重复使用同一笔预算。

```python
from flide.runtime.memory import Demand, HybridMemoryManager, MemoryBudget

layout = MemoryBudget.for_spec(
    engine.backbone.memory_spec(), 1 << 30, state_slots=16,
    workspace_blocks=4, block_bytes=1 << 20,
)
manager = HybridMemoryManager(layout, device="cpu")
```

在本地 KnowLine-0.8B-Gen1 BF16 上验证的 1 GiB 示例中，先分配状态和工作区预算，剩余字节按整页计算。

| 资源 | ID | 每单位字节 | 可用数量 |
|---|---|---:|---:|
| KV 页 | 1 起，0 保留给填充写入 | 786432 | 957 |
| GDN 与 Conv 状态槽 | 0 起 | 19759104 | 16 |
| 独占工作区块 | 0 起 | 1048576 | 4 |

每个历史 Token 的 KV 大小为 6 层 × 2 个 K/V 张量 × 2 个 KV 头 × 256 维 × 2 字节，即 12 KiB。64 个 Token 占 768 KiB。P0 最长一组的 72 MiB 恢复量对应 3 个请求各恢复 2048 个历史 Token。请求的总输入长度还包括其他 Token。每个槽包含全部线性注意力层的 FP32 循环状态与原精度卷积窗口。

其他布局可用 `MemoryBudget(total_bytes, PoolSpec(...), PoolSpec(...), PoolSpec(...))` 显式指定三池的可用数量和每单位字节数。非空 KV 池额外计入一页填充空间。超预算直接报错。

## 生命周期

```python
with manager.batch([Demand(kv_pages=32, state_slots=1, workspace_blocks=1)] * 3) as batch:
    if batch is None:
        print("本轮容量不足，可缩小批次后重试")
    else:
        for lease in batch:
            print(lease.ids)

manager.collect()
manager.check_invariants()
```

- `reserve`、`reserve_batch` 返回独立租约或整批失败的 `None`。`batch` 在正常退出、异常和任务取消时统一释放。直接调用预订接口时，调用方应使用 `with lease` 或在 `finally` 中释放。重复释放返回 `False`，过期租约不能再获取或分享 ID。
- 每条读取流持有独立租约，在各自的流上释放。CUDA 默认在当前流记录事件，CPU 默认立即释放。显式传入的 `event=` 必须已经记录在同一设备上并覆盖相关操作，回收前不可重复记录。预订自动轮询已完成的事件，也可调用 `collect()`。返回值是完成回收的延迟租约数。

## 写权限与状态

| 状态 | 含义 |
|---|---|
| FREE | 可重新分配，旧租约已失效 |
| WRITABLE | 当前租约独占，没有缓存和延迟引用，尚未封存 |
| SEALED | 已封存，仍有活跃读取或缓存相关事件尚未完成 |
| CACHED_IDLE | 仅有缓存引用，命中后原 ID 转回 SEALED |
| RETIRING | 已无活跃和缓存引用，仅等待 GPU 事件，完成后回到 FREE |

`share()` 会封存选中的 KV 页和状态槽。未指定的类别默认全部选择，空元组表示不选。成功的 `publish()` 封存租约内全部 KV 页和状态槽。工作区始终独占。最后一个读者离开或缓存映射被移除后，原写入方也不能再修改已封存的 ID。只有资源完全释放并重新分配才能恢复写权限。

```python
from flide.runtime.memory import ResourceIDs

owner = manager.reserve(Demand(2, 1, 1))
if owner is not None:
    with owner:
        with owner.write() as ids:
            first, second = ids.kv_pages
            # 在此提交初始化写入
        with owner.share(kv_pages=(first,), state_slots=()) as reader:
            assert reader.read_only
            assert not owner.is_writable("kv_pages", first)
        assert not owner.is_writable("kv_pages", first)
        with owner.write(ResourceIDs(kv_pages=(second,))) as writable:
            assert writable.kv_pages == (second,)
```

`is_writable()` 只用于查询。实际写入方在 `with lease.write(selection)` 内获取并提交写入 ID，默认检查整个租约。任一 ID 已封存时整组拒绝，抛出 `PermissionError`。提交期间同一租约不能同时共享、发布、释放或再次进入写保护区。CUDA 写操作须在进入和退出保护区的同一当前流提交。后续从其他流取用 ID 时，管理器通过事件建立执行顺序。

`lease.ids` 提供读取地址。Python 元数据无法阻止绕过接口直接写入原始张量。物理池在 `lease.write()` 保护范围内生成写表或更新分段流图的目标块。

## 写时复制预订

```python
plan = manager.reserve_cow(reader, kv_pages=(), state_slots=(slot_id,))
if plan is not None:
    with plan:
        source_id = plan.source.ids.state_slots[0]
        with plan.destination.write() as dst:
            destination_id = dst.state_slots[0]
            # 由调用方提交复制，或直接读取 source_id 并将计算结果写入 destination_id
        # 若需持久化，在退出 plan 前发布目标租约
```

示例中的 `reader` 为有效租约，`slot_id` 为该租约已持有的状态槽。源、目标按选择顺序一一对应。目标容量不足返回 `None`，源状态不变。成功时源 ID 获得独立只读引用，目标 ID 独占可写。退出上下文会释放这两条租约，调用方自己的原租约仍由调用方释放。预订接口不复制张量。

## 前缀匹配与淘汰

- 引擎使用 RadixKVArena 时，`manager.publish(node, lease)` 将资源绑定到本树已插入的完整前缀节点。拒绝根节点、外部节点和已移除节点。调用方应保证租约内容对应这个完整前缀。重复键返回 `False`，不封存新租约。
- 使用 `handle = tree.match_and_pin(tokens)` 后调用 `tree.lookup_ids(handle)`，得到 `(匹配的完整节点深度, 只读租约)` 或 `None`。部分边命中时仅尝试已完整匹配的祖先。调用方需分别释放读取租约与树的 pin。普通节点绑定在发布事件完成前不能命中。统一池检查点可提前获得读取租约，消费者流会等待发布事件。
- 管理器按 Radix 原有的 probation、protected 队列选择未固定叶节点，按唯一物理 ID 预检可回收容量。预订失败会保留缓存和原有顺序。树淘汰或清空时撤销关联 ID，正在使用的读取租约继续有效。ID 容量压力只解除对应绑定，原推理路径的张量与树节点仍由 Radix 管理。
- 未启用前缀树时，`StandalonePolicy` 兼容 P1 的普通键，复用绑定字典的访问顺序。自定义策略可实现 `PrefixPolicy`，按优先级提供不重复的候选键，不更改物理引用。

## 统计与验收

量化推理、TP、分段流回归和连续运行的命令与单卡实测结果见[显存管理验收](memory-validation-zh.md)。

`/stats` 的 `memory.id_manager` 展示淘汰策略、待发布数、缓存绑定数及各池状态。`states` 五类数量合计等于容量。为兼容 P1，`in_use` 包含 CACHED_IDLE，`pending` 仅统计 RETIRING。引用总数为 `active_refs + cache_refs + pending_refs`。共享的 ID 按一个物理资源计算。统计不轮询事件，调用 `collect()` 后可检查回收结果。

```bash
python -m pytest -q tests/test_memory_manager.py tests/test_memory_sealing.py
```

验证包括混合租约的逐 ID 权限、自动封存、并发写入隔离、跨流依赖、写时复制、异常清理、缓存复用、Radix 分裂与淘汰，以及 P1 的故障回滚、并发预订和 3000 次固定种子混合操作。无 GPU 时跳过 CUDA 专项。

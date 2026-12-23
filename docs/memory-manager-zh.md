# P1.1 统一显存预算、写权限与 ID 管理

P1.1 管理一个设备上的物理编号、写权限、引用和复用时机。预算是后续张量池的布局计划，初始化只创建主机端元数据，不申请对应大小的显存。现有 SessionCache、RadixKVArena、CUDA Graph 和推理内核继续使用原路径。只有显式初始化后，`/stats` 才会出现 `memory.id_manager`。引擎已有 RadixKVArena 时，ID 绑定使用该树的节点和 SLRU 顺序，不创建另一个淘汰队列。

## 布局与预算

加载单卡 Qwen3.5 引擎后、启动服务前执行一次。传入的预算是给三个池的可用字节数，应先扣除模型、图、其他常驻分配及安全余量。不要和原有缓存重复使用同一笔预算。

```python
from flide.runtime.memory import Demand, MemoryBudget

layout = MemoryBudget.for_qwen35(
    engine.backbone, 1 << 30, state_slots=16,
    workspace_blocks=4, block_bytes=1 << 20,
)
manager = engine.init_memory_manager(layout)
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

`lease.ids` 提供读取地址。Python 元数据无法阻止绕过接口直接写入原始张量。后续物理池的写入口和内核写表生成都需要使用 `lease.write()`。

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
- 使用 `handle = tree.match_and_pin(tokens)` 后调用 `tree.lookup_ids(handle)`，得到 `(匹配的完整节点深度, 只读租约)` 或 `None`。部分边命中时仅尝试已完整匹配的祖先。调用方需分别释放读取租约与树的 pin。发布事件完成前不能命中。
- 管理器按 Radix 原有的 probation、protected 队列选择未固定叶节点，按唯一物理 ID 预检可回收容量。预订失败会保留缓存和原有顺序。树淘汰或清空时撤销关联 ID，正在使用的读取租约继续有效。ID 容量压力只解除对应绑定，原推理路径的张量与树节点仍由 Radix 管理。
- 未启用前缀树时，`StandalonePolicy` 兼容 P1 的普通键，复用绑定字典的访问顺序。自定义策略可实现 `PrefixPolicy`，按优先级提供不重复的候选键，不更改物理引用。

## 统计与验收

`/stats` 的 `memory.id_manager` 展示淘汰策略、待发布数、缓存绑定数及各池状态。`states` 五类数量合计等于容量。为兼容 P1，`in_use` 包含 CACHED_IDLE，`pending` 仅统计 RETIRING。引用总数为 `active_refs + cache_refs + pending_refs`。共享的 ID 按一个物理资源计算。统计不轮询事件，调用 `collect()` 后可检查回收结果。

```bash
python -m pytest -q tests/test_memory_manager.py tests/test_memory_sealing.py
```

验证包括混合租约的逐 ID 权限、自动封存、并发写入隔离、跨流依赖、写时复制、异常清理、缓存复用、Radix 分裂与淘汰，以及 P1 的故障回滚、并发预订和 3000 次固定种子混合操作。无 GPU 时跳过 CUDA 专项。

"""Fixed-address inputs for the paged live-stream graph."""
from __future__ import annotations

import torch

from ...runtime.memory.checkpoint import StreamCheckpoint


class LiveTable:
    """A single upload per replay. Only IDs and offsets depend on the held histories."""

    def __init__(self, pool, requests, context, tokens):
        self.pool, self.requests = pool, requests
        # Per layer, the first R IDs address readers, the next R private writers.
        # The three GDN levels share one write vector. Only level one can save.
        states = len(pool.layers) * 2 * requests
        self.header = 3 * (requests + 1)  # (page base, cached length, live offset), plus padding
        base = states + 6 * requests
        pages = (context + pool.rows - 1) // pool.rows + requests
        self.host = torch.empty(base + self.header + pages, dtype=torch.int32,
                                pin_memory=pool.device.type == "cuda")
        self.device = torch.empty_like(self.host, device=pool.device)
        self.slots = torch.empty(tokens, dtype=torch.int64, device=pool.device)

        def views(buf):
            mapping, dest, windows, table = buf.split([states, 3 * requests, 3 * requests, self.header + pages])
            return mapping.view(-1, 2 * requests), dest, windows.view(requests, 3), table

        self.cpu = tuple(view.numpy() for view in views(self.host))
        self.mapping, self.dest, self.windows, self.table = views(self.device)

    def stage(self, parts, targets, starts, tails):
        """Read saved pages followed by a live span. A saving stream writes its new
        rows to the private pages first, leaving just its last token in the live span.
        A terminal stream reads its old pages and the entire new part in place.
        """
        pool, r = self.pool, self.requests
        mapping, dest, windows, table = self.cpu
        mapping.fill(0)
        dest.fill(-1)
        windows.fill(-1)
        table[:self.header] = 0
        base = self.header
        for j, ((seq, _, _, entry, start, mark), target) in enumerate(zip(parts, targets, strict=True)):
            source = entry.states[start] if start else None
            if start and (not isinstance(source, StreamCheckpoint) or source.pool is not pool
                          or source.position != start):
                raise ValueError("live graph source differs from the pinned checkpoint")
            if source is not None:
                mapping[:, j] = source.blocks[:len(pool.layers)]
            if target is not None:
                if (not isinstance(target, StreamCheckpoint) or target.pool is not pool
                        or target.position != mark or target.shared_blocks != start // pool.rows):
                    raise ValueError("live graph destination differs from the reserved checkpoint")
                if source is not None:
                    pool.copy_cached(source, target, target.shared_blocks * pool.rows, start)
                mapping[:, r + j] = target.blocks[:len(pool.layers)]
                dest[j] = r + j
                windows[j] = (j, j, r + j)
            elif mark != len(seq):
                raise ValueError("missing live graph destination")
            held = target if target is not None else source
            table[j * 3:j * 3 + 3] = (base, held.position if held else 0,
                                        tails[j] if target is not None else starts[j])
            if held is not None:
                pages = held.blocks[len(pool.layers):]
                table[base:base + len(pages)] = pages
                base += len(pages)
        n = self.table.storage_offset() + base
        self.device[:n].copy_(self.host[:n], non_blocking=True)

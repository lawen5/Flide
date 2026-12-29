"""Gated DeltaNet checkpoint maps and convolution window writes."""
import torch

from ...runtime.memory.checkpoint import PrefixCheckpoint
from ...runtime.memory.block_pool import BlockIO


def dense_resume(i, resumes, p, channels, *, cold, io=None, profile=None):
    """Pack non-indexed inputs. The recurrence only reads its initial state."""
    if not resumes:
        return None, None
    count = len(resumes)
    history = p.new_empty(4 * count, channels)
    initial = None
    for r, (_, entry, pos) in enumerate(resumes):
        st = entry.states[pos]
        window = history[4 * r:4 * r + 4]
        if isinstance(st, PrefixCheckpoint):
            slot = io.physical(i, st)
            state = io.pool._states[i][slot]
            window.copy_(io.pool._conv[i][slot])
        else:
            state = st["S"][i]
            torch.cat(st["conv"][i], dim=0, out=window.T)
        if count == 1 and not cold:
            initial = state.to(device=p.device, dtype=torch.float32).contiguous()
            if profile is not None:
                profile.restore_state(None if initial is state else initial, window)
            return initial.unsqueeze(0), history
        if initial is None:
            initial = p.new_empty((count + int(cold), *state.shape), dtype=torch.float32)
            if cold:
                initial[count].zero_()
        initial[r].copy_(state)
        if profile is not None:
            profile.restore_state(initial[r], window)
    return initial, history


class GatedDeltaIO(BlockIO):
    def bind(self, layout, saved, *, tree=False):
        """Build a single destination map for every layer of the forward."""
        self._check_active()
        device = self.pool.device
        self.writes = None
        if self.marks:
            dest = [-1] * sum(layout["levels"])
            windows = []
            for n, (job, pos, row) in enumerate(layout["saves"]):
                if (job, pos) not in self.marks:
                    continue
                mark, slot = self.marks[job, pos]
                rec = saved.setdefault(job, {"states": {}, "kv": {}})
                if tree:
                    rec["pos"] = pos
                rec["states"][pos] = mark
                windows.append((n, row, slot))
                if not layout.get("use_gdn_tree_fallback"):
                    dest[row] = slot
            if windows:
                self.writes = (torch.tensor(dest, device=device, dtype=torch.int32),
                               torch.tensor(windows, device=device, dtype=torch.int32))
        layout["state_io"] = self

    def layer(self, i, resumes, p, *, cold=True):
        self._check_active()
        states, conv = self.pool._states[i], self.pool._conv[i]
        if self.indexed:
            initial, history = states, conv
        else:
            initial, history = dense_resume(i, resumes, p, conv.shape[-1], cold=cold, io=self,
                                            profile=self.pool.memory_profile)
        if self.accumulator is not None:
            if self.append_start:
                initial = self.accumulator[i]
            if self.intermediate:
                states = self.accumulator[i]
        out = None if self.writes is None else (states, self.writes[0])
        return initial, history, out

    def save_windows(self, i, p, layout, history, ht=None):
        self._check_active()
        if self.writes is not None:
            from ...kernels.gdn import save_checkpoints

            if self.append_start and next(iter(self.marks))[1] - self.append_start < 4:
                # A short final append shifts the previous window. Stage just
                # four rows so different CUDA tiles cannot overwrite a source.
                src = next(iter(self.reads))
                history = history[self.physical(i, src)].clone()
                if self.pool.memory_profile is not None:
                    self.pool.memory_profile.restore_state(None, history)
            save_checkpoints(p, layout["window"], history, self.pool._conv[i], self.writes[1],
                             ht, self.pool._states[i], self.table(i))

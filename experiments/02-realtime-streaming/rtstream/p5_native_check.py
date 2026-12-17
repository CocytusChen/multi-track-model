"""Manage the single asynchronous native check owned by a v6 trainer."""

from rtstream import paths as rtpaths

import filecmp
import json
import os
import shutil
import signal
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

CHECK_TMP_ROOT = None  # Override for callers with an isolated transport directory.
CELLS = ("gsm8k", "corr", "dolly", "null")


@dataclass
class PendingCheck:
    step: int
    cells: list[str]
    model: Path
    identity: tuple[int, int]
    output: Path
    process: subprocess.Popen
    handled: bool = False


def verified_copy(source, destination):
    shutil.copy2(source, destination)
    if not filecmp.cmp(source, destination, shallow=False):
        raise OSError(f"Native check checkpoint verification failed for {destination}")


class NativeCheck:
    def __init__(self, *, gpu, cmd, out, directory, tmp, init_cache, stop_on="any"):
        self.gpu = gpu
        self.cmd = Path(cmd).resolve()
        self.out = Path(out).resolve()
        self.directory = Path(directory).resolve()
        self.tmp = Path(tmp).resolve()
        transport = CHECK_TMP_ROOT or rtpaths.transport()
        if transport not in self.tmp.parents:
            raise ValueError(f"--check_tmp must be under {transport}")
        self.init_cache = Path(init_cache).resolve()
        self.stop_on = stop_on
        self.pending = None
        self.init = None

    @staticmethod
    def log(event, **details):
        print(f"{event} " + json.dumps(details, separators=(",", ":")), flush=True)

    def start(self, step, cells, save_model):
        dest = self.directory / f"step_{step}"
        model = self.tmp / f"trig_{step}"
        try:
            dest.mkdir(parents=True)
            model.parent.mkdir(parents=True, exist_ok=True)
            if model.parent.resolve() != self.tmp:
                raise ValueError(f"Native check tmp path changed: {self.tmp}")
            model.mkdir()
            info = model.lstat()
            save_model(model)
            command = [str(self.cmd), str(model), self.gpu, str(dest), "--cells", ",".join(cells),
                       "--init_cache", str(self.init_cache)]
            if self.init is not None:
                command.extend(("--init", self.init))
            with (dest / "check.log").open("x") as log:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=self.gpu))
        except (OSError, ValueError) as exc:
            self.log("check_error", step=step, cells=cells, error=str(exc))
            return
        self.pending = PendingCheck(step, cells, model, (info.st_dev, info.st_ino), dest, process)
        self.log("check_trigger", step=step, cells=cells, model=str(model), output=str(dest), pid=process.pid)

    def preserve_or_remove(self, pending, passed):
        model = pending.model
        info = model.lstat()
        if model.resolve() != model or (info.st_dev, info.st_ino) != pending.identity:
            raise OSError(f"Native check model path changed: {model}")
        saved = None
        if not passed:
            saved = self.out / f"ckpt_trig_{pending.step}"
            if os.path.lexists(saved):
                raise FileExistsError(saved)
            staged = tempfile.mkdtemp(prefix=f".{saved.name}.", dir=self.out)
            shutil.copytree(model, staged, dirs_exist_ok=True, copy_function=verified_copy)
            if os.path.lexists(saved):
                raise FileExistsError(saved)
            os.rename(staged, saved)
        shutil.rmtree(model)
        return saved

    def poll(self):
        pending = self.pending
        if pending is None:
            return None, None
        proc = pending.process
        returncode = proc.poll()
        path = pending.output / "verdict.json"
        summary, verdict = None, None
        if not pending.handled:
            try:
                verdict = json.loads(path.read_text())
                cells = verdict["cells"]
                if (set(cells) != set(pending.cells)
                        or any(type(cells[cell]["pass"]) is not bool
                               or not isinstance(cells[cell]["reasons"], list)
                               or not isinstance(cells[cell].get("thinking", {}), dict)
                               or any(not isinstance(reason, str) for reason in cells[cell]["reasons"])
                               for cell in pending.cells)
                        or verdict["pass"] is not all(cells[cell]["pass"] for cell in pending.cells)):
                    raise ValueError("Invalid native check verdict")
                thinking_ratios = {cell: cells[cell].get("thinking", {}).get("ratio") for cell in pending.cells}
            except FileNotFoundError:
                if returncode is not None:
                    self.log("check_error", step=pending.step, returncode=returncode, output=str(pending.output))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                pending.handled = True
                self.log("check_error", step=pending.step, output=str(pending.output), error=str(exc))
                verdict = None
            else:
                failed_cells = [cell for cell in cells.values() if not cell["pass"]]
                thinking_only = self.stop_on == "accuracy" and bool(failed_cells) and all(
                    cell["reasons"] and cell.get("fail_kind") == ["thinking"] * len(cell["reasons"])
                    for cell in failed_cells
                )
                stop = not verdict["pass"] and not thinking_only
                saved = self.preserve_or_remove(pending, not stop)
                pending.handled = True
                summary = dict(verdict, step=pending.step, path=str(path), stop=stop,
                               thinking_ratio_by_cell=thinking_ratios)
                if saved is not None:
                    summary["checkpoint"] = str(saved)
                event = "check_pass_thinking_drift" if thinking_only else ("check_fail" if stop else "check_pass")
                self.log(event, **summary)
        if returncode is not None:
            self.pending = None
        return summary, verdict

    def step(self, step, gate, save_model):
        summary, verdict = self.poll()
        failed = summary is not None and summary["stop"]
        triggered = {reason.split()[0].lower() for reason in gate["why"]} if gate is not None else set()
        cells = [cell for cell in CELLS if cell in triggered]
        skipped = bool(cells and not failed and self.pending is not None)
        if skipped:
            self.log("check_skipped_pending", step=step, cells=cells, pending=self.pending.step)
        elif cells and not failed:
            self.start(step, cells, save_model)
        row = dict(gate or {}, step=step, trigger=cells, pending=self.pending.step if self.pending else None,
                   verdict=summary, skipped=skipped, stop=failed)
        if failed:
            row["why"] = [f"paired native check at step {summary['step']}: {cell}: {reason}"
                          for cell, result in summary["cells"].items() for reason in result["reasons"]]
            if not row["why"]:
                row["why"] = [f"paired native check failed at step {summary['step']}"]
        return row, verdict

    def close(self):
        if self.pending is None:
            return
        pending, self.pending = self.pending, None
        proc = pending.process
        if proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            proc.wait()
            return
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        self.log("check_terminated", step=pending.step, pid=proc.pid, returncode=proc.returncode)

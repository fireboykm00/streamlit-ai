"""One training worker shared by browser sessions in this process."""
from threading import Lock, Thread
from time import time

import train
from samples.make_demo_data import generate


class Job:
    def __init__(self):
        self.lock = Lock()
        self.state = {}
        self.reset()

    def reset(self):
        with self.lock:
            if self.state.get("running"):
                raise RuntimeError("Cannot reset an active job.")
            self.state = dict(job_id=0, running=False, phase="idle", current=0, total=0,
                              message="", log=[], error=None, started_at=None, finished_at=None)

    def snapshot(self):
        with self.lock:
            return dict(self.state, log=self.state["log"].copy())

    def start(self, kind, *, epochs=80, dataset="", force=False):
        if kind not in ("generate", "train", "generate+train"):
            raise ValueError("Unknown job type")
        with self.lock:
            if self.state["running"]:
                return False
            training = kind == "train"
            self.state.update(job_id=self.state["job_id"] + 1, running=True, current=0,
                              phase="training" if training else "generating",
                              total=epochs if training else 120, message="Starting…",
                              log=[], error=None, started_at=time(), finished_at=None)
            self.thread = Thread(target=self._run, args=(kind, epochs, dataset, force), daemon=True)
            try:
                self.thread.start()
            except RuntimeError:
                self.state.update(running=False, phase="error", error="Could not start worker.",
                                  finished_at=time())
                raise
            return True

    def _update(self, message, log=True, **changes):
        with self.lock:
            self.state.update(message=message, **changes)
            if log:
                lines = self.state["log"]
                lines.append(self.state["error"] or message)
                del lines[:-200]

    def _images(self, done, total):
        self._update(f"Generating image {done} / {total}", done % 10 == 0 or done == total,
                     current=done, total=total)

    def _epoch(self, epoch, total, loss):
        self._update(f"Epoch {epoch} / {total} · Validation loss {loss:.5f}",
                     current=epoch, total=total)

    def _run(self, kind, epochs, dataset, force):
        error = None
        message = "Failed"
        try:
            if kind != "train":
                images, patients = generate(force=force, progress=self._images)
                message = f"Generated {images} images for {patients} patients."
            if kind != "generate":
                self._update("Loading data and starting training…", phase="training",
                             current=0, total=epochs)
                train.run(epochs, dataset, progress=self._epoch)
                message = "Training complete. Model and report saved."
        except Exception as exc:
            error = str(exc) or type(exc).__name__
        finally:
            status = self.snapshot()
            self._update("Failed" if error else message, error=error, running=False,
                         phase="error" if error else "done", finished_at=time(),
                         current=status["current"] if error else status["total"])


job = Job()

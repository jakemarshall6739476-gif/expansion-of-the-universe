"""Runs analysis.py one step at a time and reports each step as a line of JSON.

app.py starts this as a separate program, so the page can show the real code
and its real output while it runs.
"""
import base64
import contextlib
import io
import json
import os
import re
import sys
import time
import traceback

os.environ["MPLBACKEND"] = "Agg"


def read_steps(path="analysis.py"):
    """Split the script at its '# %% Title' lines."""
    with open(path, encoding="utf-8") as f:
        parts = re.split(r"^# %% (.+)$", f.read(), flags=re.MULTILINE)
    return [(title.strip(), code.strip("\n")) for title, code in zip(parts[1::2], parts[2::2])]


def main():
    import matplotlib.pyplot as plt

    report = sys.stdout
    pictures = []

    def send(**event):
        report.write(json.dumps(event) + "\n")
        report.flush()

    def keep_picture(*args, **kwargs):
        image = io.BytesIO()
        plt.gcf().savefig(image, format="png", dpi=80)
        plt.close("all")
        pictures.append(base64.b64encode(image.getvalue()).decode())

    plt.show = keep_picture                     # send charts to the page instead of a window
    plt.savefig = lambda *args, **kwargs: None  # leave the saved pictures alone

    shared = {"__name__": "__main__"}
    for number, (title, code) in enumerate(read_steps()):
        send(event="start", step=number)
        printed = io.StringIO()
        pictures.clear()
        began = time.perf_counter()
        try:
            with contextlib.redirect_stdout(printed):
                exec(compile(code, "analysis.py", "exec"), shared)
        except Exception:
            send(event="error", step=number, text=traceback.format_exc(limit=-1))
            return
        send(event="done", step=number, text=printed.getvalue().rstrip(),
             seconds=round(time.perf_counter() - began, 1), pictures=list(pictures))


if __name__ == "__main__":
    main()

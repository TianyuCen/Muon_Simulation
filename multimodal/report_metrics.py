"""Offline COCO corpus scores for ordered image/report pairs."""

import math
from pathlib import Path
import subprocess
import sys
from threading import Timer


def _clean(text):
    # Both newlines and the field delimiter are reserved by METEOR's stdio protocol.
    return " ".join(text.replace("|||", " ").split())


def _meteor(jar, gts, res, timeout=600):
    """Run a single Java scorer. Bound the entire exchange, including blocked I/O."""
    cmd = ["java", "-XX:-UsePerfData", "-Xmx2G", "-jar", str(jar),
           "-", "-", "-stdio", "-l", "en", "-norm"]
    # Inherit the project's cwd and stderr. Never open a second, unread output pipe.
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          encoding="utf-8", bufsize=1) as proc:
        def read_reply():
            line = proc.stdout.readline().strip()
            if not line or line.lower().startswith("error"):
                raise RuntimeError("Missing or invalid METEOR reply. Check Java stderr.")
            return line

        deadline = Timer(timeout, proc.kill)
        deadline.daemon = True
        deadline.start()
        try:
            stats = []
            for i in gts:
                # Keep a space after the last delimiter even for an empty hypothesis.
                proc.stdin.write(f"SCORE ||| {gts[i][0]} ||| {res[i][0]}\n")
                stats.append(read_reply())
            proc.stdin.write("EVAL ||| " + " ||| ".join(stats) + "\n")
            for _ in stats:
                float(read_reply())  # Per-image values precede the corpus score.
            score = float(read_reply())
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError(f"METEOR exited with code {proc.returncode}")
            return score
        except Exception as exc:
            if deadline.finished.is_set():
                raise TimeoutError(f"METEOR exceeded {timeout} seconds") from exc
            raise
        finally:
            deadline.cancel()
            if proc.poll() is None:
                proc.kill()


def score_reports(rows, cfg):
    """Score each row independently, even when several images share an ID."""
    if not rows:
        raise ValueError("Report scoring requires at least one reference/prediction pair")
    evaluation = cfg["evaluation"]
    root = Path(evaluation["coco_dir"]).resolve(strict=True)
    sys.path.insert(0, str(root.parent))
    try:
        from pycocoevalcap.bleu.bleu import Bleu
        from pycocoevalcap.rouge.rouge import Rouge
        if evaluation.get("cider", False):
            from pycocoevalcap.cider.cider import Cider
    finally:
        sys.path.pop(0)

    gts = {i: [_clean(row["reference"])] for i, row in enumerate(rows)}
    res = {i: [_clean(row["prediction"])] for i, row in enumerate(rows)}
    if any(not ref[0] for ref in gts.values()):
        raise ValueError("An empty reference cannot be scored")

    bleu, _ = Bleu(4).compute_score(gts, res, verbose=0)
    scores = {f"bleu_{i + 1}": float(bleu[i]) for i in range(4)}
    scores["meteor"] = _meteor(root / "meteor" / "meteor-1.5.jar", gts, res)
    scores["rouge_l"] = float(Rouge().compute_score(gts, res)[0])
    if evaluation.get("cider", False):
        scores["cider"] = float(Cider().compute_score(gts, res)[0])
    if not all(math.isfinite(score) for score in scores.values()):
        raise FloatingPointError("Non-finite report generation metric")
    return scores

# Per-step time and loss from an sd-scripts training log (tqdm progress lines).
#   python bench/parse_train_log.py <log>
# Prints: steps=N median_s_per_step(second half)=X last_avr_loss=Y loss@k=... for a few fixed steps.
import re
import statistics
import sys

text = open(sys.argv[1], errors="replace").read()
# "steps:  89%|...| 17/19 [03:08<00:22, 11.07s/it, avr_loss=0.521]"
pat = re.compile(r"\|\s*(\d+)/(\d+) \[(?:(\d+):)?(\d+):(\d+)<[^\]]*?avr_loss=([0-9.eE+-]+|nan)\]")
elapsed, loss = {}, {}
for m in pat.finditer(text):
    step = int(m.group(1))
    seconds = int(m.group(3) or 0) * 3600 + int(m.group(4)) * 60 + int(m.group(5))
    elapsed.setdefault(step, seconds)  # first line that shows the step = when it finished
    loss[step] = m.group(6)  # last line of the step carries its updated loss
if len(elapsed) < 4:
    print("no progress lines found")
    sys.exit(0)
steps = sorted(elapsed)
deltas = {s: elapsed[s] - elapsed[s - 1] for s in steps if s - 1 in elapsed}
half = [d for s, d in deltas.items() if s > steps[-1] // 2]
picks = " ".join(f"loss@{s}={loss[s]}" for s in (5, 10, 20, steps[-1]) if s in loss)
print(
    f"steps={steps[-1]} median_s_per_step_2nd_half={statistics.median(half):.1f} "
    f"mean_2nd_half={statistics.mean(half):.2f} total_s={elapsed[steps[-1]]} {picks}"
)

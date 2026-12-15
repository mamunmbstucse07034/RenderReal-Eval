# RenderReal-Eval

This software release includes the evaluation toolkit, synthetic simulations, and a CPU-runnable review notebook.

## Quick start

From the repository root, install the pinned dependencies with `python -m pip install -r requirements.txt`. Then run:

```python
from src.renderreal_eval import (
claim_sensitivity, clips_needed,
far_at_fpr, precision_at_base_rate,
)

real = [0.10, 0.20, 0.40, 0.40, 0.55]
render = [0.35, 0.45, 0.70, 0.80, 0.90]
neutral = [0, 1, 0, 0, 1, 0]
claim = [1, 1, 0, 1, 0, 0]
ids = [1, 1, 2, 2, 3, 3]

print(round(precision_at_base_rate(0.5, 0.01, 1e-3), 3))
print(round(clips_needed(0.092, 0.02, 0.3, 20)))
print(far_at_fpr(real, render, fpr=0.01))
effect = claim_sensitivity(
neutral, claim, sessions=ids, method="conditional"
)
print(round(effect["log_or"], 3))
```

Open `RenderReal-Eval_review.ipynb` from the repository root or run `python make_all.py` to reproduce the Section 3 simulations.

## Licensing

The RenderReal-Eval software code is licensed under the MIT License. See [LICENSE-CODE.txt](LICENSE-CODE.txt).

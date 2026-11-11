"""Runs a live pairwise image experiment with autoscaling, pushing a slate every 5 seconds and
printing each answer, then aborts the experiment.

Put each prompt's images in `images/<prompt>/model_a.png` and `images/<prompt>/model_b.png`.
"""

import time
from pathlib import Path

import mabyduck_live as mabyduck

prompts = [prompt for prompt in Path('images').iterdir() if prompt.is_dir()]
experiment = mabyduck.Client().launch_live_experiment(
    'pairwise_image', name='Live example', question='Which image do you prefer?',
    # Raters get both images whole, side by side.
    config={'pairwiseImage': {'mode': 'side-by-side', 'scaleToFit': True, 'allowTie': False}},
    rater_pool='POOL_ID',  # The id of a rater pool in your project.
    autoscale=mabyduck.Autoscale(max_sessions=20),  # You pay for at most 20 sessions.
)

while prompts or experiment.pending:
    if prompts:
        prompt = prompts.pop()
        experiment.push(mabyduck.Slate(prompt / 'model_a.png', prompt / 'model_b.png'))
    for answer in experiment.poll():
        print({rating['condition']: rating['score'] for rating in answer['ratings']})
    time.sleep(5)
experiment.abort()  # Mabyduck refunds the untaken sessions.

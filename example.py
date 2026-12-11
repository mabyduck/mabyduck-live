"""Runs a live pairwise image experiment with autoscaling: pushes a slate for each folder of
images, prints each answer, then aborts the experiment.

Put each prompt's images in `images/<prompt>/model_a.png` and `images/<prompt>/model_b.png`.
"""

import time
from pathlib import Path

import mabyduck

client = mabyduck.Client()  # Reads MABYDUCK_API_KEY and MABYDUCK_PROJECT.

experiment = client.launch_live_experiment(
    type='pairwise_image',
    name='Live example',
    question='Which image do you prefer?',
    config={
        'mode': 'side-by-side',
        'scaleToFit': True,
        'allowTie': False,
    },
    autoscale=mabyduck.Autoscale(max_sessions=20),
)

for idx, folder in enumerate(d for d in Path('images').iterdir() if d.is_dir()):
    experiment.push(
        mabyduck.Slate(
            folder / 'model_a.png',
            folder / 'model_b.png',
            id=idx,
        )
    )

while experiment.pending:
    for answer in experiment.poll():
        print(
            answer['id'],
            {
                rating['condition']: rating['score'] for rating in answer['ratings']
            }
        )

    time.sleep(5)

experiment.abort()

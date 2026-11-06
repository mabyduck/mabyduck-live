"""Runs a live pairwise audio experiment with autoscaling, pushing a slate every 5 seconds and
printing each answer.

Put each clip's audio in `clips/<clip>/model_a.wav` and `clips/<clip>/model_b.wav`.
"""

import time
from pathlib import Path

import mabyduck_live as mabyduck

experiment = mabyduck.Client().launch_live_experiment(
    'pairwise_audio', name='Autoscaling example', question='Which audio clip do you prefer?',
    rater_pool='POOL_ID',  # The audio rater pool from your current live experiments.
    shift_minutes=10,
    autoscale=mabyduck.Autoscale(max_sessions=20),  # You pay for at most 20 shifts of 10 minutes.
)
print('When you are done, abort the experiment here to refund untaken sessions:', experiment.url)
clips = [clip for clip in Path('clips').iterdir() if clip.is_dir()]
while clips or experiment.pending:
    if clips:
        clip = clips.pop()
        experiment.push(mabyduck.Slate(clip / 'model_a.wav', clip / 'model_b.wav'))
    for answer in experiment.poll():
        print({rating['condition']: rating['score'] for rating in answer['ratings']})
    time.sleep(5)

# Can AI find dark energy?

The universe is expanding, and the expansion is speeding up. I gave a machine learning model the redshift and distance of 1,543 real supernovae, and no physics, to see whether it could find that by itself. It did.

![Two universes growing side by side, one with dark energy and one with only matter](images/expansion.gif)

*Both universes are the same size and growing at the same speed today. The one with dark energy pulls ahead.*

## What I found

![The AI's expansion speed compared with the physics](images/ai_vs_physics.png)

Further right on the chart is further back in time. The AI's line drops, so the universe was growing more slowly in the past than it is now. If there were only matter, the line would climb.

| Model | Average error on supernovae it hadn't seen (magnitudes) |
|---|---|
| AI, no physics | 0.113 |
| Physics with dark energy | 0.113 |
| Physics, matter only | 0.225 |

Fitting the physics to the same data gives a universe that is about 35% matter and 65% dark energy.

## The app

- Watch two universes expand side by side, with and without dark energy.
- Change how much of the universe is matter and try to match the real supernovae.
- Press a button and watch my code run, one step at a time, with its real output.

To run it, install [Python](https://www.python.org/downloads/), download this repository, and in its folder run:

```
pip install -r requirements.txt
streamlit run app.py
```

The supernova data downloads itself the first time.

## How it works

1. **Physics.** The Friedmann equation gives the expansion rate for a flat universe. Integrating it gives the distance to a supernova at any redshift.
2. **AI.** A Gaussian process learns the curve from redshift to distance. It trains on 80% of the measurements, and no supernova appears in both the training and test sets.
3. **Expansion speed.** I turn the AI's distances into an expansion speed by taking the slope of the curve.
4. **Uncertainty.** I draw 200 possible curves from the AI, and the shaded band covers the middle 95% of them.

## Limits

- Turning distance into expansion speed assumes space is flat, so that last step does use some physics.
- Only 25 measurements are beyond a redshift of 1. The AI can't clearly see the earlier time when the expansion was slowing down.
- I treated each supernova's error as independent. The Pantheon+ team also includes shared errors, and finds about 33% matter.
- This isn't a new discovery. Astronomers found the acceleration in 1998, and this tests whether a model can find it again from the data.

## Files

| File | What it does |
|---|---|
| `cosmology.py` | The physics equations |
| `analysis.py` | The whole analysis, from loading the data to the final chart |
| `build_results.py` | Saves the results the app shows, and scores each possible amount of matter |
| `app.py` | The app |
| `expansion.py`, `expansion.html` | The animation |
| `live_run.py` | Runs `analysis.py` step by step for the app |
| `make_gif.py` | Draws the animation at the top of this page |

## Credits

I wrote the physics and machine learning code in `cosmology.py` and `analysis.py`. The app around it was built with [Claude Code](https://claude.com/claude-code).

Data: [Pantheon+SH0ES](https://github.com/PantheonPlusSH0ES/DataRelease) (Scolnic et al. 2022, Brout et al. 2022).

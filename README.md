# Can AI find dark energy?

Can AI predict the future of astronomy? We built a machine learning model that calculated the presence of dark energy with no prior physics knowledge.

![Two universes growing side by side, one with dark energy and one with only matter](images/expansion.gif)

*Left: 35% matter, 65% dark energy, measured from the supernova data. Right: matter only. Both have the same size and expansion rate today. Scale is calculated from the Friedmann equation.*

## Results

![The AI's expansion speed compared with the physics](images/ai_vs_physics.png)

| Metric | AI | With dark energy | Matter only |
|---|---|---|---|
| Mean absolute error, test set (mag) | 0.113 | 0.113 | 0.225 |
| Chi-squared, all 1,701 measurements | n/a | 745 | 2,556 |
| H(z)/(1+z) at z = 0.5 (km/s/Mpc) | 66.9 (65.0 to 68.5) | 65.9 | 89.4 |

- The AI's expansion speed is lower at z = 0.5 than today (73.9). The expansion has accelerated.
- The AI matches the dark energy model on test error. Matter only has twice the error.
- Matter fraction: 35%, calculated by hand and confirmed with a chi-squared fit in code.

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

## Method

1. **Data:** Pantheon+SH0ES, 1,701 measurements of 1,543 Type Ia supernovae.
2. **Model:** Gaussian process, redshift in, distance modulus out.
3. **Split:** 80% training, 20% test, with no supernova in both sets.
4. **Benchmark:** Friedmann equation, flat universe, H₀ = 73 km/s/Mpc.
5. **Expansion speed:** slope of the AI's distance curve, converted to H(z)/(1+z).
6. **Uncertainty:** 95% range from 200 sampled curves.

## Limitations

- Converting distance to expansion speed assumes flat space. The AI's training uses no physics, but this step does.
- Only 25 measurements are beyond z = 1. The earlier slowdown is not resolved.
- Errors are treated as independent. Pantheon+ includes shared errors and reports 33% matter.
- The acceleration was first reported in 1998. This is an independent check, not a new discovery.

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

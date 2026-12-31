import base64
import json
import os
import subprocess
import sys
import threading
import urllib.request

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from cosmology import distance_modulus
from expansion import size_over_time
from live_run import read_steps

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_URL = "https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/Pantheon%2B_Data/4_DISTANCES_AND_COVAR/Pantheon%2BSH0ES.dat"

AI, DARK_ENERGY, MATTER_ONLY = "#338ced", "#00a888", "#e76624"
CARD, INK, QUIET, GRID, AXIS = "#191919", "#efefef", "#9c9c9c", "#303030", "#474747"

st.set_page_config(page_title="Can AI find dark energy?", page_icon="🌌", layout="wide")
st.html("""<style>
  .block-container { max-width: 1120px; padding-top: 3.5rem; }
  h2 { margin-top: 2.5rem; }
</style>""")


# ---------- Loading ----------

@st.cache_data
def load_results():
    growth = pd.read_csv(os.path.join(HERE, "results", "growth.csv"))
    scores = pd.read_csv(os.path.join(HERE, "results", "fit_scores.csv"))
    with open(os.path.join(HERE, "results", "summary.json")) as f:
        return growth, scores, json.load(f)


@st.cache_data(show_spinner="Loading the supernovae…")
def load_supernovae():
    path = os.path.join(HERE, "data", "pantheon.dat")
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with urllib.request.urlopen(DATA_URL, timeout=30) as page:
            contents = page.read()
        with open(path, "wb") as f:
            f.write(contents)
    df = pd.read_csv(path, sep=r"\s+")
    df = df.rename(columns={"zHD": "z", "MU_SH0ES": "mu", "MU_SH0ES_ERR_DIAG": "err"})
    df = df[["CID", "z", "mu", "err"]]
    df["gap"] = df["mu"] - [distance_modulus(z, 73, 1) for z in df["z"]]
    return df


@st.cache_data
def average_supernovae(df):
    """Group the supernovae by redshift and average each group, trusting precise ones more."""
    groups = pd.cut(np.log10(df["z"]), np.linspace(-2, np.log10(2.3), 15))
    rows = []
    for _, g in df.groupby(groups, observed=True):
        weight = 1 / g["err"] ** 2
        mean, error = (g["gap"] * weight).sum() / weight.sum(), weight.sum() ** -0.5
        rows.append({"z": 10 ** np.log10(g["z"]).mean(), "gap": mean,
                     "low": mean - error, "high": mean + error, "count": len(g)})
    return pd.DataFrame(rows)


@st.cache_data
def model_curve(Om):
    z = np.geomspace(0.01, 2.3, 120)
    mu = np.array([distance_modulus(one, 73, Om) for one in z])
    flat = np.array([distance_modulus(one, 73, 1) for one in z])
    return pd.DataFrame({"z": z, "mu": mu, "gap": mu - flat})


@st.cache_data
def expansion_page(Om, changed):
    universes = []
    for matter in (Om, 1.0):
        when, size, speed = size_over_time(73, matter)
        universes.append({"size": size.round(4).tolist(), "speed": speed.round(5).tolist()})
    data = json.dumps({"start": float(when[0]), "end": float(when[-1]), "universes": universes})
    with open(os.path.join(HERE, "expansion.html"), encoding="utf-8") as f:
        return f.read().replace("/*DATA*/null", data)


def styled(chart, height):
    return (chart.properties(height=height, background=CARD, padding={"left": 18, "right": 22, "top": 18, "bottom": 18})
            .configure_view(stroke=None)
            .configure_axis(gridColor=GRID, domainColor=AXIS, tickColor=AXIS, labelColor=QUIET,
                            titleColor=QUIET, titleFontWeight="normal", labelFontSize=12, titleFontSize=13)
            .configure_legend(labelColor=INK, labelFontSize=13, title=None, orient="top", symbolSize=260))


growth, scores, summary = load_results()
best = summary["best_omega_matter"]
final_sizes = [size_over_time(73, Om)[1][-1] for Om in (best, 1.0)]

# ---------- Headline ----------

st.title("Can AI find dark energy?")
st.markdown(
    "Can AI predict the future of astronomy? We built a machine learning model that calculated the presence "
    "of dark energy with no prior physics knowledge."
)

# ---------- Expansion ----------

st.header("Two universes, one difference")
st.markdown(f"""
- **Left:** {best:.0%} matter, {1 - best:.0%} dark energy. I measured this from the supernova data.
- **Right:** 100% matter, no dark energy. This is the control.
- **Shared conditions:** flat space, H₀ = 73 km/s/Mpc, same size and expansion rate today.
- **Matter only:** gravity slows the expansion at all times.
- **With dark energy:** the expansion slowed until about 5 billion years ago, and has sped up since.
- **In 15 billion years:** {final_sizes[0]:.2f}× today's size with dark energy, {final_sizes[1]:.2f}× without.
""")
st.iframe(expansion_page(best, os.path.getmtime(os.path.join(HERE, "expansion.html"))), alt="Two universes expanding side by side")
st.caption("Scale is calculated from the Friedmann equation. Galaxy positions are illustrative, and local gravity "
           "between galaxies is not modelled. The triangle marks the same three galaxies in both.")

# ---------- Result ----------

st.header("What the AI found")
st.markdown(
    "Read it from left to right to go back in time. The AI's line **drops**, so the universe was growing "
    "more slowly in the past than it is today. With only matter, the line would climb instead."
)
names = {"ai": "AI", "dark_energy": "With dark energy", "matter_only": "Matter only"}
lines = growth.melt("z", list(names), "key", "speed")
lines["Line"] = lines["key"].map(names)
order = list(names.values())
x_time = alt.X("z:Q", title="Redshift (further right = further back in time)", scale=alt.Scale(domain=[0, 2.2], nice=False), axis=alt.Axis(grid=False, tickCount=6))
near = alt.selection_point(nearest=True, on="pointerover", fields=["z"], empty=False, clear="pointerout")
band = alt.Chart(growth).mark_area(color=AI, opacity=0.22).encode(
    x=x_time, y=alt.Y("low:Q", title="Expansion speed, H(z) / (1+z)", scale=alt.Scale(domain=[50, 135], nice=False)), y2="high:Q")
curves = alt.Chart(lines).mark_line(strokeWidth=2.5).encode(
    x=x_time, y="speed:Q",
    color=alt.Color("Line:N", scale=alt.Scale(domain=order, range=[AI, DARK_ENERGY, MATTER_ONLY]), sort=order),
    strokeDash=alt.StrokeDash("Line:N", scale=alt.Scale(domain=order, range=[[1, 0], [1, 0], [7, 5]]), sort=order))
rule = alt.Chart(growth).mark_rule(color=QUIET).encode(
    x="z:Q", opacity=alt.condition(near, alt.value(0.7), alt.value(0)),
    tooltip=[alt.Tooltip("z:Q", title="Redshift", format=".2f"), alt.Tooltip("ai:Q", title="AI", format=".1f"),
             alt.Tooltip("low:Q", title="AI 95% range, low", format=".1f"),
             alt.Tooltip("high:Q", title="AI 95% range, high", format=".1f"),
             alt.Tooltip("dark_energy:Q", title="With dark energy", format=".1f"),
             alt.Tooltip("matter_only:Q", title="Matter only", format=".1f")]).add_params(near)
st.altair_chart(styled(alt.layer(band, curves, rule), 400), theme=None, width="stretch",
                alt="The AI's expansion speed falls and stays close to the dark energy line, far below matter only")
st.caption("The shaded area is the AI's 95% range. It widens to the right because very few supernovae have been "
           "measured that far away.")

st.markdown(f"**Average error when predicting the distance of {summary['test_rows']} measurements it had never seen, in magnitudes:**")
for column, name, key in zip(st.columns(3), order, ("mae_ai", "mae_dark_energy", "mae_matter_only")):
    column.metric(name, f"{summary[key]:.3f}", border=True)
st.caption("Lower is better. The AI ties with the physics that includes dark energy, and matter only is about twice as far out.")

# ---------- Slider ----------

st.header("Build your own universe")
st.markdown("Choose how much of the universe is matter. The rest is dark energy. Can you match the real supernovae?")


@st.fragment
def build_a_universe():
    try:
        stars = load_supernovae()
    except OSError:
        st.warning("The supernova data couldn't be downloaded just now. Reload the page to try again.")
        return
    percent = st.slider("Matter", 5, 100, 100, format="%d%%")
    Om = percent / 100
    score = float(scores.loc[(scores["omega_matter"] - Om).abs().idxmin(), "score"])
    lowest = float(scores["score"].min())
    a, b, d = st.columns(3)
    a.metric("Matter", f"{percent}%", border=True)
    b.metric("Dark energy", f"{100 - percent}%", border=True)
    d.metric("Misfit score (lower is better)", f"{score:,.0f}", border=True)
    if score <= lowest + 1:
        st.success(f"You found it. {percent}% matter fits as well as my own best answer of {best:.0%}.", icon="✅")
    elif score <= lowest + 50:
        st.info(f"Very close. The best possible score is {lowest:,.0f}.", icon="🔭")
    else:
        st.info(f"Not a good match yet. The best possible score is {lowest:,.0f}.", icon="🔭")

    curve, means = model_curve(Om), average_supernovae(stars)
    x_log = alt.X("z:Q", title="Redshift", scale=alt.Scale(type="log", domain=[0.01, 2.3], nice=False),
                  axis=alt.Axis(values=[0.01, 0.03, 0.1, 0.3, 1, 2], format="~g", grid=False))
    left, right = st.columns(2)
    dots = alt.Chart(stars[stars["z"] >= 0.01]).mark_circle(size=14, color=QUIET, opacity=0.45).encode(
        x=x_log, y=alt.Y("mu:Q", title="Distance modulus (higher = dimmer)", scale=alt.Scale(domain=[32, 47], nice=False)),
        tooltip=[alt.Tooltip("CID:N", title="Supernova"), alt.Tooltip("z:Q", title="Redshift", format=".3f"),
                 alt.Tooltip("mu:Q", title="Distance modulus", format=".2f")])
    line = alt.Chart(curve).mark_line(color=AI, strokeWidth=2.5).encode(x=x_log, y="mu:Q")
    left.markdown("**Every supernova, with your universe in blue**")
    left.altair_chart(styled(dots + line, 340), theme=None, width="stretch",
                      alt="Supernova distance modulus against redshift with the chosen universe drawn on top")

    y_gap = alt.Y("gap:Q", title="Dimmer than matter only (magnitudes)", scale=alt.Scale(domain=[-0.15, 1.0], nice=False))
    zero = alt.Chart(pd.DataFrame({"gap": [0]})).mark_rule(color=MATTER_ONLY, strokeDash=[7, 5], strokeWidth=2).encode(y="gap:Q")
    bars = alt.Chart(means).mark_rule(color=INK).encode(x=x_log, y=alt.Y("low:Q", title="Dimmer than matter only (magnitudes)"), y2="high:Q")
    points = alt.Chart(means).mark_circle(size=70, color=INK, opacity=1).encode(
        x=x_log, y=y_gap, tooltip=[alt.Tooltip("z:Q", title="Redshift", format=".2f"),
                                   alt.Tooltip("gap:Q", title="Dimmer by", format=".2f"),
                                   alt.Tooltip("count:Q", title="Measurements")])
    yours = alt.Chart(curve).mark_line(color=AI, strokeWidth=2.5, clip=True).encode(x=x_log, y=y_gap)
    right.markdown("**The same thing, zoomed in on the difference**")
    right.altair_chart(styled(yours + zero + bars + points, 340), theme=None, width="stretch",
                       alt="Averaged supernovae compared with a matter-only universe, with the chosen universe drawn on top")
    st.caption("On the right, each white dot is the average of many supernovae and the orange dashed line is a universe "
               "with only matter. The dots sit above it: the supernovae are dimmer, and so further away, than matter alone allows.")


build_a_universe()

# ---------- Live code ----------

st.header("Watch my code run")
st.markdown("This runs the real `analysis.py`, from loading the data to training the AI. "
            "Each step appears with what it printed. It usually takes under 30 seconds.")


@st.cache_resource
def one_at_a_time():
    return threading.Lock()


def show_step(box, number, title, code, state, event=None):
    icon = {"running": "⏳", "done": "✅", "error": "❌"}[state]
    time_taken = f" · {event['seconds']} s" if state == "done" else ""
    with box.container(border=True):
        st.markdown(f"{icon} **{number + 1}. {title}**{time_taken}")
        left, right = st.columns([3, 2])
        left.code(code, language="python", line_numbers=True, wrap_lines=True, height=320 if code.count("\n") > 12 else "content")
        if state == "running":
            right.markdown("Running…")
        elif event["text"]:
            right.code(event["text"], language=None, height=320 if event["text"].count("\n") > 12 else "content")
        for picture in (event or {}).get("pictures", []):
            st.image(base64.b64decode(picture))
        if state == "done" and not event["text"]:
            right.markdown("Chart below." if event["pictures"] else "Finished. Nothing to print.")


@st.fragment
def watch_it_run():
    steps = read_steps(os.path.join(HERE, "analysis.py"))
    pressed = st.button("Run my code", type="primary", icon="▶️")
    if not pressed:
        for number, (title, event) in enumerate(st.session_state.get("last_run", [])):
            show_step(st.empty(), number, title, steps[number][1], "done", event)
        return
    st.session_state.pop("last_run", None)
    lock = one_at_a_time()
    if not lock.acquire(blocking=False):
        st.info("Someone else is running it right now. Try again in half a minute.", icon="⏳")
        return
    program, finished = None, []
    try:
        progress = st.progress(0.0, "Starting Python…")
        program = subprocess.Popen([sys.executable, "-W", "ignore", "live_run.py"], cwd=HERE, text=True,
                                   encoding="utf-8", stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        box = None
        for line in program.stdout:
            event = json.loads(line)
            number = event["step"]
            title, code = steps[number]
            if event["event"] == "start":
                progress.progress(number / len(steps), f"Step {number + 1} of {len(steps)}: {title}")
                box = st.empty()
                show_step(box, number, title, code, "running")
            else:
                show_step(box, number, title, code, event["event"], event)
                if event["event"] == "done":
                    finished.append((title, event))
        if len(finished) == len(steps):
            progress.progress(1.0, f"Finished all {len(steps)} steps")
            st.session_state["last_run"] = finished
        else:
            progress.empty()
            st.error("The run stopped early. Press the button to try again.")
    finally:
        if program and program.poll() is None:
            program.kill()
        lock.release()


watch_it_run()

with st.expander("See my physics functions (cosmology.py)"):
    with open(os.path.join(HERE, "cosmology.py"), encoding="utf-8") as f:
        st.code(f.read(), language="python", line_numbers=True)

# ---------- Limits ----------

near_now, half = growth.iloc[0], growth.iloc[(growth["z"] - 0.5).abs().idxmin()]
score_at = scores.set_index(scores["omega_matter"].round(2))["score"]

st.header("Technical summary")
st.markdown(f"""
**Objective**

Test whether a model with no physics input can detect the accelerating expansion from supernova data.

**Method**

1. Data: Pantheon+SH0ES, {summary['supernova_rows']:,} measurements of {summary['supernovae']:,} Type Ia supernovae.
2. Model: Gaussian process, redshift in, distance modulus out.
3. Split: 80% training, 20% test, with no supernova in both sets.
4. Benchmark: Friedmann equation, flat universe, H₀ = 73 km/s/Mpc.
5. Matter fraction: {best:.0%}, calculated by hand and confirmed with a chi-squared fit in code.
6. Uncertainty: 95% range from 200 sampled curves.

**Results**

| Metric | AI | With dark energy | Matter only |
|---|---|---|---|
| Mean absolute error, test set (mag) | {summary['mae_ai']:.3f} | {summary['mae_dark_energy']:.3f} | {summary['mae_matter_only']:.3f} |
| Chi-squared, all {summary['supernova_rows']:,} measurements | n/a | {score_at[best]:,.0f} | {score_at[1.0]:,.0f} |
| H(z)/(1+z) at z = 0.01 | {near_now['ai']:.1f} ({near_now['low']:.1f} to {near_now['high']:.1f}) | {near_now['dark_energy']:.1f} | {near_now['matter_only']:.1f} |
| H(z)/(1+z) at z = 0.5 | {half['ai']:.1f} ({half['low']:.1f} to {half['high']:.1f}) | {half['dark_energy']:.1f} | {half['matter_only']:.1f} |

Brackets show the 95% range. H(z)/(1+z) is in km/s/Mpc.

**Conclusion**

- The AI's expansion speed is lower at z = 0.5 than today. The expansion has accelerated.
- The AI matches the dark energy model on test error. Matter only has twice the error.
- The matter-only model is rejected by the data.

**Limitations**

- Converting distance to expansion speed assumes flat space. The AI's training uses no physics, but this step does.
- Only 25 measurements are beyond z = 1. The earlier slowdown is not resolved.
- Errors are treated as independent. Pantheon+ includes shared errors and reports 33% matter.
- The acceleration was first reported in 1998. This is an independent check, not a new discovery.
""")
st.caption("Data: Pantheon+SH0ES (Scolnic et al. 2022, Brout et al. 2022). "
           "I wrote the physics and machine learning code. The app around it was built with Claude Code.")

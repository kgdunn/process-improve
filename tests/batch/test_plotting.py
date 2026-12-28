import ast
import pathlib
import random
from functools import partial

import numpy as np
import pandas as pd
import pytest

from process_improve.batch.plotting import (
    MultiTagPlotSettings,
    colors_per_batch_id,
    get_rgba_from_triplet,
    plot_all_batches_per_tag,
    plot_multitags,
    plot_to_HTML,
)
from process_improve.batch.preprocessing import apply_scaling, determine_scaling

go = pytest.importorskip("plotly.graph_objects")
sns = pytest.importorskip("seaborn")


def test_plot_colours() -> None:
    """Test color conversion from triplet to RGBA."""
    assert get_rgba_from_triplet([0.9677975592919913, 0.44127456009157356, 0.5358103155058701]) == pytest.approx(
        [246, 112, 136]
    )

    assert (
        get_rgba_from_triplet(
            [0.9677975592919913, 0.44127456009157356, 0.5358103155058701],
            1,
            as_string=True,
        )
        == "rgba(246,112,136,1.0)"
    )


def test_plotting_dryer(dryer_data: dict) -> None:
    """Test plotting all batches for dryer data."""
    assert len(dryer_data) == 71
    fig = plot_all_batches_per_tag(
        df_dict=dryer_data,
        tag="JacketTemperature",
        time_column="ClockTime",
        x_axis_label="Samples since start of batch",
    )

    assert len(fig["data"]) == len(dryer_data)


def test_plotting_nylon(nylon_data: dict) -> None:
    """Test plotting all batches for nylon data."""
    dict_df = nylon_data
    fig = plot_all_batches_per_tag(
        df_dict=dict_df,
        tag="Tag09",
        tag_y2="Tag07",
        x_axis_label="Samples since start of batch",
        batches_to_highlight={
            '{"width": 4, "color": "rgba(255,0,0,0.5)"}': [2, 3, 4],
            '{"width": 2, "color": "rgba(0,0,255,0.9)"}': [5, 6],
            '{"width": 1, "color": "rgba(255,0,255,0.9)"}': [48],
        },
        y2_limits=(6000, 8000),
    )
    # plot_to_HTML("test.html", fig)
    assert len(fig["data"]) == len(dict_df) * 2  # plotting two tags; double the number.


def _drawn(trace: "go.Scatter") -> tuple:
    """Return what a trace draws: its batch, its axis, and its points."""
    return trace.name, trace.yaxis, list(trace.x), list(trace.y)


def test_the_second_tag_does_not_hide_the_first() -> None:
    """Both tags of every batch are drawn, each on its own axis, on one plotting area (REST-06).

    Plotly's reference for ``overlaying``: without it, "for axes with overlapping domains only the
    highest-numbered axis will be visible".
    """
    batches = _two_batches()
    dotted = '{"width": 4, "color": "red", "dash": "dot"}'
    fig = plot_all_batches_per_tag(
        batches, tag="temp", tag_y2="press", time_column="t", batches_to_highlight={dotted: [2]}
    )
    assert [_drawn(trace) for trace in fig.data] == [
        (str(batch_id), axis, list(batches[batch_id]["t"]), list(batches[batch_id][tag]))
        for batch_id in (1, 2)
        for tag, axis in (("temp", "y"), ("press", "y2"))
    ]
    assert fig.layout.yaxis2.overlaying == "y"
    assert (fig.layout.yaxis.side, fig.layout.yaxis2.side) == ("left", "right")
    assert all(trace.visible is None for trace in fig.data)
    # One color per batch, so the dash tells the two tags apart; a dash of the caller's own is kept.
    assert [trace.line.dash for trace in fig.data] == [None, "dash", "dot", "dot"]
    assert fig.data[0].line.color == fig.data[1].line.color


def test_plotting_nylon_bad_highlight_key_raises_clear_value_error(nylon_data: dict) -> None:
    """SEC-32 (#281): a non-JSON ``batches_to_highlight`` key raises ValueError at
    the API surface, not a confusing ``JSONDecodeError`` from inside a
    comprehension.
    """
    with pytest.raises(ValueError, match="JSON-encoded"):
        plot_all_batches_per_tag(
            df_dict=nylon_data,
            tag="Tag09",
            x_axis_label="Samples since start of batch",
            # Plain string instead of a JSON-encoded line-style spec.
            batches_to_highlight={"not-a-json-key": [2, 3]},
        )


def _two_batches() -> dict:
    """Two four-sample batches with a time column sampled every half unit."""
    return {
        batch_id: pd.DataFrame(
            {"t": np.arange(4.0) * 0.5, "temp": np.arange(4.0) + batch_id, "press": np.arange(4.0) * batch_id}
        )
        for batch_id in (1, 2)
    }


def test_rgba_needs_three_or_four_values() -> None:
    """A color needs three channels and an optional alpha; two values are refused."""
    with pytest.raises(ValueError, match=r"`incolor` must be a list of 3 or 4 values; got 2 entries\."):
        get_rgba_from_triplet([0.1, 0.2])


def test_plot_to_html_writes_a_standalone_file(tmp_path: pathlib.Path) -> None:
    """The figure is written where asked, loading plotly from the CDN and without the plotly logo."""
    target = tmp_path / "batches.html"
    returned = plot_to_HTML(str(target), plot_all_batches_per_tag(_two_batches(), tag="temp"))
    html = target.read_text(encoding="utf-8")
    assert pathlib.Path(returned) == target
    assert "cdn.plot.ly" in html
    assert '"displaylogo": false' in html


@pytest.mark.parametrize(
    ("tags", "match"),
    [
        ({"tag": "nope"}, r"Tag 'nope' not found in the batch with id 1\."),
        ({"tag": "temp", "tag_y2": "nope"}, r"Tag 'nope' not found in the batch with id 1\."),
    ],
    ids=["left-axis-tag", "right-axis-tag"],
)
def test_plot_all_batches_per_tag_names_a_missing_tag(tags: dict, match: str) -> None:
    """A tag absent from a batch is reported with that batch's identifier."""
    with pytest.raises(KeyError, match=match):
        plot_all_batches_per_tag(_two_batches(), **tags)


def test_plot_all_batches_per_tag_fixes_the_left_axis_range() -> None:
    """Explicit y1 limits switch off autoranging on the left axis."""
    fig = plot_all_batches_per_tag(_two_batches(), tag="temp", y1_limits=(0, 100))
    assert fig.layout.yaxis.range == (0, 100)
    assert fig.layout.yaxis.autorange is False


def test_colors_per_batch_id_defaults_to_the_hls_palette() -> None:
    """Without a color map the hls palette is used, and a highlighted batch takes its JSON spec."""
    default = colors_per_batch_id([1, 2], {}, 2)
    assert default == colors_per_batch_id([1, 2], {}, 2, color_map=partial(sns.color_palette, "hls"))
    highlighted = colors_per_batch_id([1, 2], {'{"width": 4, "color": "red"}': [1]}, 2)
    assert highlighted == {1: {"width": 4, "color": "red"}, 2: default[2]}
    with pytest.raises(
        ValueError, match=r"batches_to_highlight: each key must be a JSON-encoded color spec\. Got 'bad'\."
    ):
        colors_per_batch_id([1, 2], {"bad": [1]}, 2)


def test_plot_multitags_draws_into_a_given_figure_with_the_chosen_layout() -> None:
    """A supplied figure, tag list, batch subset and column count are all honored; time is not a panel."""
    existing = go.Figure()
    fig = plot_multitags(
        _two_batches(),
        batch_list=[2],
        tag_list=["t", "temp", "press"],
        time_column="t",
        fig=existing,
        settings={"ncols": 2},
    )
    assert fig is existing
    assert [annotation.text for annotation in fig.layout.annotations] == ["temp", "press"]
    assert [trace.name for trace in fig.data] == ["2", "2"]
    np.testing.assert_array_equal(fig.data[0].x, [0.0, 0.5, 1.0, 1.5])


def test_plot_multitags_highlights_batches_by_their_spec() -> None:
    """Every trace of a highlighted batch carries its JSON line spec."""
    fig = plot_multitags(_two_batches(), batches_to_highlight={'{"width": 4, "color": "red"}': [1]})
    highlighted = [(trace.line.width, trace.line.color) for trace in fig.data if trace.name == "1"]
    assert highlighted == [(4, "red")] * 3


def test_plot_multitags_animation_follows_the_time_column_and_can_drop_pause() -> None:
    """Animated frames use the time column on the x-axis, and the pause button is optional."""
    fig = plot_multitags(
        _two_batches(),
        time_column="t",
        settings={
            "animate": True,
            "animate_batches_to_highlight": [1],
            "animate_n_frames": 2,
            "animate_show_pause": False,
        },
    )
    assert [button.label for button in fig.layout.updatemenus[0].buttons] == ["Play"]
    np.testing.assert_array_equal(fig.frames[-1].data[0].x, [0.0, 0.5, 1.0, 1.5])


def _after(fig: "go.Figure", frame: "go.Frame") -> list[tuple]:
    """Apply one frame as Plotly does: ``frame.data[i]`` replaces the figure's trace ``frame.traces[i]``."""
    traces = list(fig.data)
    for index, trace in zip(frame.traces, frame.data, strict=True):
        traces[index] = trace
    return [_drawn(trace) for trace in traces]


def test_plot_multitags_animates_only_the_batches_named() -> None:
    """The other batches stay in place in every frame, and an animated batch grows by one sample a frame (REST-07)."""
    lengths = {"b1": 4, "b2": 5, "b3": 3, "b4": 6}
    batches = {
        name: pd.DataFrame({"t": 0.25 * np.arange(n), "temp": i + np.arange(n), "press": 9.0 * i - np.arange(n)})
        for i, (name, n) in enumerate(lengths.items())
    }
    # A frame with a float index: a slice such as [0:3] of it would select by label.
    batches["b4"].index = 0.25 * np.arange(6)
    animated = ["b2", "b4"]
    fig = plot_multitags(batches, time_column="t", settings={"animate": True, "animate_batches_to_highlight": animated})

    def expected(n_samples: int) -> list[tuple]:
        return [
            (name, axis, list(batches[name]["t"]), list(batches[name][tag]))
            for name in ("b1", "b3")
            for tag, axis in (("temp", "y"), ("press", "y2"))
        ] + [
            (name, axis, list(batches[name]["t"].iloc[:n_samples]), list(batches[name][tag].iloc[:n_samples]))
            for tag, axis in (("temp", "y"), ("press", "y2"))
            for name in animated
        ]

    assert [frame.name for frame in fig.frames] == ["0", "1", "2", "3", "4", "5"]
    assert [step.label for step in fig.layout.sliders[0].steps] == ["0", "1", "2", "3", "4", "5"]
    assert [_drawn(trace) for trace in fig.data] == expected(1)
    for n_samples, frame in enumerate(fig.frames, start=1):
        assert _after(fig, frame) == expected(n_samples), frame.name

    # The axes hold the complete batches: temp runs from 0 to 8, press from -3 to 27, time to 1.25.
    assert fig.layout.xaxis.range == (0.0, 1.25)
    assert fig.layout.yaxis.range == pytest.approx((-0.4, 8.4))
    assert fig.layout.yaxis2.range == pytest.approx((-4.5, 28.5))
    # Each animated batch is in the legend once.
    assert [trace.name for trace in fig.data if trace.showlegend] == ["b1", "b3", *animated]


def test_plot_multitags_without_a_frame_to_play_draws_the_animated_batch_complete() -> None:
    fig = plot_multitags(
        _two_batches(),
        time_column="t",
        settings={"animate": True, "animate_batches_to_highlight": [1], "animate_n_frames": 0},
    )
    assert fig.frames == ()
    assert [(trace.name, len(trace.x)) for trace in fig.data] == [("2", 4), ("2", 4), ("1", 4), ("1", 4)]


@pytest.mark.parametrize(
    ("times", "expected"),
    [
        (pd.date_range("2026-01-01", periods=4, freq="h"), ("2026-01-01T00:00:00", "2026-01-01T03:00:00")),
        (["a", "b", "c", "d"], None),
    ],
    ids=["time stamps", "text"],
)
def test_plot_multitags_animates_over_a_time_axis_that_is_not_a_number(times: list, expected: tuple | None) -> None:
    batches = {name: batch.assign(t=times, press=2.0) for name, batch in _two_batches().items()}
    fig = plot_multitags(batches, time_column="t", settings={"animate": True, "animate_batches_to_highlight": [1]})
    found = fig.layout.xaxis.range
    assert (found if found is None else tuple(pd.Timestamp(v).isoformat() for v in found)) == expected
    assert fig.layout.yaxis2.range == (1.5, 2.5)  # a constant tag


def test_plot_multitags_rejects_a_non_numeric_tag() -> None:
    """The tags to plot are validated across the batches, and the failing batch is named."""
    batches = {
        1: pd.DataFrame({"temp": [10.0, 11.0], "operator": ["ann", "bob"]}),
        2: pd.DataFrame({"temp": [12.0, 13.0], "operator": ["cy", "di"]}),
    }
    with pytest.raises(ValueError, match=r"All columns must be a numeric type\. Differs in 1\."):
        plot_multitags(df_dict=batches)


def test_plotting_tags(nylon_data: dict) -> None:
    """Test plotting multiple tags."""
    scale_df = determine_scaling(nylon_data, settings={"robust": False})
    batches_scaled = apply_scaling(nylon_data, scale_df)

    fig = plot_multitags(df_dict=batches_scaled)
    assert len(fig["data"]) == len(batches_scaled) * batches_scaled[1].shape[1]


def test_plot_all_batches_per_tag_mode(dryer_data: dict) -> None:
    """The `mode` argument should propagate to every Plotly trace."""
    fig = plot_all_batches_per_tag(
        df_dict=dryer_data,
        tag="JacketTemperature",
        time_column="ClockTime",
        mode="lines+markers",
    )
    assert all(trace["mode"] == "lines+markers" for trace in fig["data"])


def test_plot_multitags_mode(nylon_data: dict) -> None:
    """The `mode` setting should propagate to every Plotly trace."""
    scale_df = determine_scaling(nylon_data, settings={"robust": False})
    batches_scaled = apply_scaling(nylon_data, scale_df)

    fig = plot_multitags(df_dict=batches_scaled, settings={"mode": "lines+markers"})
    assert all(trace["mode"] == "lines+markers" for trace in fig["data"])


def test_plot_multitags_pause_button_targets_current_animation(nylon_data: dict) -> None:
    """Test the animation pause button uses Plotly's current animation sentinel."""
    scale_df = determine_scaling(nylon_data, settings={"robust": False})
    batches_scaled = apply_scaling(nylon_data, scale_df)

    fig = plot_multitags(
        df_dict=batches_scaled,
        settings={
            "animate": True,
            "animate_batches_to_highlight": [1],
            "animate_n_frames": 2,
        },
    )

    buttons = fig.layout.updatemenus[0].buttons
    pause_button = next(button for button in buttons if button.label == "Pause")
    assert pause_button.args[0] == (None,)


@pytest.mark.parametrize("highlight", [None, {'{"width": 4}': [2]}], ids=["plain", "highlighted"])
def test_a_time_column_missing_from_a_batch_is_refused(highlight: dict | None) -> None:
    """The batch was drawn against its sample numbers instead, on one axis with the times of the others (REST-08)."""
    batches = _two_batches()
    with pytest.raises(KeyError, match="The time_column 'minutes' was not found in the batch with id 1"):
        plot_all_batches_per_tag(batches, "temp", time_column="minutes", batches_to_highlight=highlight)
    batches[2] = batches[2].drop(columns="t")
    with pytest.raises(KeyError, match="The time_column 't' was not found in the batch with id 2"):
        plot_all_batches_per_tag(batches, "temp", time_column="t", batches_to_highlight=highlight)
    for settings in ({}, {"animate": True, "animate_batches_to_highlight": [2]}):
        with pytest.raises(KeyError, match="The time_column 't' was not found in the batch with id 2"):
            plot_multitags(batches, tag_list=["temp"], time_column="t", settings=settings)
    # A batch that is not drawn need not have it, and without a time column the samples count from 0.
    assert list(plot_multitags(batches, batch_list=[1], tag_list=["temp"], time_column="t").data[0].x) == [
        0,
        0.5,
        1,
        1.5,
    ]
    assert list(plot_all_batches_per_tag(batches, "temp").data[0].x) == [0, 1, 2, 3]


def test_the_docs_of_plot_multitags_list_every_setting_with_its_default() -> None:
    """The listing is read back and compared with the model, so a listed default is one that works (REST-09)."""
    listing = plot_multitags.__doc__.split("MultiTagPlotSettings`::")[1].split("}")[0]
    listed = {
        key: value.split("#")[0].strip().removesuffix(",")
        for key, value in (line.strip()[1:].split('": ', 1) for line in listing.splitlines() if line.strip()[:1] == '"')
    }
    defaults = MultiTagPlotSettings().model_dump()
    assert set(listed) == set(defaults)
    # The two that are not literals.
    assert (listed["color_map"], defaults["color_map"]) == ("seaborn.husl_palette", sns.husl_palette)
    assert (listed["html_aspect_ratio_w_over_h"], defaults["html_aspect_ratio_w_over_h"]) == ("16/9", 16 / 9)
    literals = set(listed) - {"color_map", "html_aspect_ratio_w_over_h"}
    assert {key: ast.literal_eval(listed[key]) for key in literals} == {key: defaults[key] for key in literals}
    assert len(plot_multitags(_two_batches(), settings={"ncols": 0}).data) == 6


def test_a_batch_plot_leaves_the_global_random_state_as_it_was() -> None:
    """Both functions shuffled their colors after ``random.seed(13)``, so a user's own draws repeated after a plot.

    The colors are those of that shuffle: the order that Python's generator, seeded with 13, gives the palette.
    """
    batches = {name: pd.DataFrame({"tag": [1.0, 2.0]}) for name in "abcdefg"}

    def shuffled(palette: list) -> list[str]:
        order = list(range(len(palette)))
        random.Random(13).shuffle(order)  # noqa: S311 - not a secret
        return [get_rgba_from_triplet(palette[i], as_string=True) for i in order]

    before = random.getstate()
    figure = plot_all_batches_per_tag(df_dict=batches, tag="tag")
    colors = colors_per_batch_id(list(batches), {}, 2)
    assert random.getstate() == before
    assert [trace.line.color for trace in figure.data] == shuffled(sns.husl_palette(7))
    assert [style["color"] for style in colors.values()] == shuffled(sns.color_palette("hls", 7))

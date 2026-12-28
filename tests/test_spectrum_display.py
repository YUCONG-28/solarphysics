import numpy as np
import pytest
from astropy.time import Time

from solar_toolkit.radio.spectrum_display import (
    compact_spectrum_time,
    relative_background_db,
)


def test_short_gap_estimates_preserve_original_and_long_gaps():
    raw = np.array([[1.0, np.nan, 3.0, np.nan, np.nan, np.nan, 7.0]])
    out, meta = relative_background_db(raw, np.arange(7) * 0.1, max_gap_seconds=0.21)
    assert meta["estimated_cells"] == 1
    assert np.isfinite(out[0, 1]) and np.isnan(out[0, 3:6]).all()
    assert np.isnan(raw[0, 1])


def test_relative_units_invariant_to_gain():
    raw = np.array([[1.0, 1.0, 1.0, 10.0]])
    a, _ = relative_background_db(raw, np.arange(4))
    b, _ = relative_background_db(raw * 1e7, np.arange(4))
    np.testing.assert_allclose(a, b)
    np.testing.assert_allclose(a, [[0, 0, 0, 10]])


@pytest.mark.parametrize("percentile, baseline", [(50.0, 3.0), (75.0, 5.0)])
def test_selected_background_percentile_matches_values_and_provenance(
    percentile, baseline
):
    raw = np.array([[1.0, 2.0, np.nan, 4.0, 8.0, 0.0]])
    result, metadata = relative_background_db(
        raw, np.arange(6), background_percentile=percentile
    )
    np.testing.assert_allclose(
        result[0, [0, 1, 3, 4]], 10 * np.log10(np.array([1, 2, 4, 8]) / baseline)
    )
    assert np.isnan(result[0, [2, 5]]).all()
    assert metadata["background_linear"] == [baseline]
    assert metadata["background_percentile"] == percentile
    assert f"percentile {percentile:g}" in metadata["definition"]
    assert "20th" not in metadata["definition"]


def test_compaction_preserves_finite_nonpositive_measurements_and_real_utc():
    base = float(Time("2000-01-01T00:00:00", scale="utc").unix)
    values = np.array([[0.0, np.nan, -2.0, 4.0], [1.0, np.nan, np.nan, 6.0]])
    original = values.copy()
    arrays = {"intensity": values, "time_edges_unix": base + np.arange(5)}
    field, edges, retained, marker, info = compact_spectrum_time(arrays, base + 2.25)
    np.testing.assert_equal(retained, [0, 2, 3])
    np.testing.assert_equal(edges, [0.0, 1.0, 2.0, 3.0])
    np.testing.assert_equal(field, original[:, [0, 2, 3]])
    np.testing.assert_equal(values, original)
    assert marker == pytest.approx(1.25)
    assert info["cursor_original_utc"] == "2000-01-01T00:00:02.250000Z"
    assert info["cursor_utc_roundtrip_error_seconds"] == 0
    assert info["time_axis_is_continuous_utc"] is False


def test_compacted_cursor_is_absent_for_missing_or_outside_original_time():
    arrays = {
        "intensity": np.array([[1.0, np.nan, 2.0]]),
        "time_edges_unix": np.arange(4, dtype=float),
    }
    with pytest.raises(ValueError, match="no spectrum data"):
        compact_spectrum_time(arrays, 1.5)
    assert compact_spectrum_time(arrays, 1.5, allow_missing_time=True)[3] is None
    assert (
        compact_spectrum_time(arrays, 5.0, allow_outside_window=True)[4][
            "cursor_display_status"
        ]
        == "image_time_outside_spectrum_window"
    )
    assert compact_spectrum_time(arrays, 3.0)[3] == pytest.approx(2.0)


def test_relative_estimation_uses_original_gap_duration():
    base = float(Time("2000-01-01T00:00:00", scale="utc").unix)
    values = np.array([[1.0, np.nan, 3.0]])
    result, meta = relative_background_db(
        values, base + np.array([0.0, 0.1, 10.0]), max_gap_seconds=0.3
    )
    assert np.isnan(result[0, 1])
    assert meta["estimated_cells"] == 0
    assert "original UTC retained" in meta["interpolation"]


@pytest.mark.parametrize("percentile, expected_background", [(0, 1.0), (50, 1.5)])
def test_relative_db_excludes_masked_samples(percentile, expected_background):
    data = np.ma.array([[1, 10000, 2]], mask=[[False, True, False]])
    original = data.copy()
    times = np.arange(3, dtype=float)
    result, meta = relative_background_db(data, times, background_percentile=percentile)

    expected = 10 * np.log10(np.array([[1.0, np.nan, 2.0]]) / expected_background)
    np.testing.assert_allclose(result, expected, rtol=1e-14)
    assert result.dtype == np.float64
    assert meta["background_linear"] == [expected_background]
    assert meta["remaining_missing_cells"] == 1
    assert meta["estimated_cells"] == 0
    np.testing.assert_array_equal(data.data, original.data)
    np.testing.assert_array_equal(data.mask, original.mask)
    np.testing.assert_array_equal(times, np.arange(3))


def test_relative_db_all_masked_and_nonfinite_channels_stay_missing():
    from astropy.nddata import NDData

    data = NDData(
        [[1, 2, 3], [np.nan, np.inf, -np.inf]],
        mask=[[True, True, True], [False, False, False]],
    )
    result, meta = relative_background_db(data, [0, 1, 2], max_gap_seconds=2)
    assert np.isnan(result).all()
    assert np.isnan(meta["background_linear"]).all()
    assert meta["remaining_missing_cells"] == 6
    assert meta["estimated_time_indices"] == []


def test_relative_db_estimation_respects_explicit_masks_and_original_times():
    data = np.ma.array(
        [[1.0, 10000.0, 3.0, np.nan, 7.0, np.nan, 9.0]],
        mask=[[False, True, False, False, False, False, False]],
    )
    original = data.copy()
    times = [0.0, 0.1, 0.2, 0.25, 0.4, 0.5, 1.0]
    result, meta = relative_background_db(
        data, times, max_gap_seconds=0.2, background_percentile=50
    )
    # The short unmasked gap is one quarter of the way from 3 to 7.
    expected = np.array([[1.0, np.nan, 3.0, 4.0, 7.0, np.nan, 9.0]])
    np.testing.assert_allclose(result, 10 * np.log10(expected / 5), rtol=1e-14)
    assert meta["background_linear"] == [5.0]
    assert meta["estimated_time_indices"] == [3]
    assert meta["estimated_cells"] == 1
    assert meta["remaining_missing_cells"] == 2
    np.testing.assert_array_equal(data.data, original.data)
    np.testing.assert_array_equal(data.mask, original.mask)


@pytest.mark.parametrize(
    "times",
    [
        np.ma.array([0, 1, 2], mask=[False, True, False]),
        [0, 1, np.inf],
        [[0], [1], [2]],
        [np.nan],
        0.0,
    ],
)
def test_relative_db_requires_a_finite_unmasked_time_vector(times):
    with pytest.raises(ValueError, match="time"):
        relative_background_db(np.ones((1, np.size(times))), times)


@pytest.mark.parametrize(
    "high, percentile, expected",
    [
        (1e300, 0, [0.0, 6000.0]),
        (1e300, 100, [-6000.0, 0.0]),
        (1e23, 100, [-3230.0, 0.0]),
    ],
)
def test_relative_db_extreme_positive_ratios(high, percentile, expected):
    data = np.array([[1e-300, high]])
    result, meta = relative_background_db(
        data, [0, 1], background_percentile=percentile
    )
    np.testing.assert_allclose(result[0], expected, rtol=1e-14)
    assert meta["remaining_missing_cells"] == 0
    np.testing.assert_array_equal(data, [[1e-300, high]])


def test_relative_db_short_gap_with_unrepresentable_intensity_slope():
    data = [[1.0, np.nan, 1e308], [1e308, np.nan, 1.0]]
    result, meta = relative_background_db(
        data, [0.0, 0.05, 0.1], max_gap_seconds=0.1, background_percentile=50
    )
    # The midpoint equals the median of the original pair in either direction.
    np.testing.assert_allclose(result[:, 1], 0.0, atol=1e-12)
    assert meta["estimated_cells"] == 2
    assert meta["remaining_missing_cells"] == 0


def test_compaction_counts_fully_masked_columns_including_ends():
    values = np.ma.array([[9, 0, 8, -1, 7]], mask=[[True, False, True, False, True]])
    arrays = {"intensity": values, "time_edges_unix": np.arange(6)}
    field, _, retained, _, meta = compact_spectrum_time(arrays, 1.5)
    np.testing.assert_array_equal(field, [[0, -1]])
    np.testing.assert_array_equal(retained, [1, 3])
    assert meta["removed_no_data_time_columns"] == 3
    assert meta["removed_internal_time_columns"] == 1
    assert meta["removed_time_seconds"] == 3


@pytest.mark.parametrize(
    "edges", [[0, np.nan, 2], [0, 1, np.inf], np.ma.array([0, 1, 2], mask=[0, 1, 0])]
)
def test_compaction_rejects_invalid_time_edges(edges):
    arrays = {"intensity": np.ones((1, 2)), "time_edges_unix": edges}
    with pytest.raises(ValueError, match="time edges"):
        compact_spectrum_time(arrays, 0.5)

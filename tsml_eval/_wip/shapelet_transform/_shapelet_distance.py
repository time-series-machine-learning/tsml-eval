"""CPU distance kernels for packed collections and normalised shapelets."""

from numba import njit, prange

from ._fixed_shapelet_transform import _online_shapelet_distance


@njit(cache=True)
def _channel(values, offsets, n_channels, case, channel):
    length = (offsets[case + 1] - offsets[case]) // n_channels
    start = offsets[case] + channel * length
    return values[start : start + length]


@njit(cache=True, nogil=True)
def _match(series, template, order, position, stride):
    """Search all starts with the STC matcher on each residue class."""
    k = len(template)
    if stride == 1:
        return _online_shapelet_distance(series, template, order, position, k)
    starts = len(series) - (k - 1) * stride
    if starts <= 0:
        raise ValueError("Query shorter than the dilated shapelet span")
    best = float("inf")
    # Visit the source residue first. Skip residues with fewer than k points,
    # which would otherwise trigger the short-query fallback.
    residues = min(stride, starts)
    for r in range(residues):
        residue = (position + r) % residues
        dist = _online_shapelet_distance(
            series[residue::stride], template, order, position // stride, k
        )
        if dist < best:
            best = dist
            if best == 0:
                break
    return best


@njit(cache=True)
def _distance_row(
    values, offsets, n_channels, pos, channel, template, order, row, stride=1
):
    """Match one template against all cases in the fused CPU fit."""
    for case in range(len(row)):
        series = _channel(values, offsets, n_channels, case, channel)
        row[case] = _match(series, template, order, pos, stride)


@njit(cache=True, parallel=True, nogil=True)
def _batch_distances(
    values,
    offsets,
    n_channels,
    positions,
    channels,
    templates,
    orders,
    boundaries,
    out,
    strides=None,
):
    """Write one minimum distance per case and template into a caller-owned matrix.

    Case offsets delimit channel-major series. Template boundaries index the
    flat normalised values and their tap orders. They may start above zero
    when transforming a slice of the fitted dictionary. Only this operation
    needs a device implementation for staged training and inference.
    """
    width = len(channels)
    for pair in prange((len(offsets) - 1) * width):
        case = pair // width
        column = pair % width
        series = _channel(values, offsets, n_channels, case, channels[column])
        lo = boundaries[column]
        hi = boundaries[column + 1]
        out[case, column] = _match(
            series,
            templates[lo:hi],
            orders[lo:hi],
            positions[column],
            1 if strides is None else strides[column],
        )

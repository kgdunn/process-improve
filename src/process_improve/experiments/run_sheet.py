# (c) Kevin Dunn, 2010-2026. MIT License.

"""Run sheets: a design written out for the lab, and the results read back in.

A run sheet is the table that leaves the analysis and comes back filled in: a spreadsheet for
the people making the runs, the upload an online study asks for, a CSV from a laboratory system.
:func:`run_sheet` writes one, in actual or coded units, under the factors' own names or labels
such as ``X01`` to ``Xnn``, with empty columns for the responses. :func:`read_run_sheet` reads
one back into the factors' own names and units. A sheet does not say which units it was written
in: state them when you read it, or :func:`read_run_sheet` works them out from the settings.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import itertools
import re
import warnings
import zipfile
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from process_improve._warnings import user_stacklevel
from process_improve.experiments.designs_utils import BLOCK_COL, PLOT_COLUMNS, RESERVED_COLUMN_NAMES
from process_improve.experiments.factor import DesignResult, Factor, FactorType

__all__ = ["read_run_sheet", "run_sheet"]

Units = Literal["actual", "coded"]
Labels = Mapping[str, str] | Literal["X"] | None

#: The column that numbers the runs in the order they are made, and the name a design has for it.
RUN, RUN_ORDER = "Run", "RunOrder"
#: A setting this close to the end of a range, in coded units, counts as on it.
_TOLERANCE = 1e-9
#: How a file is read for its labels: each cell as the text it holds, so "None", "NA" and "01" stay as written.
_AS_WRITTEN: dict[str, Any] = {"dtype": str, "keep_default_na": False, "na_values": [""]}
_X_LABEL = re.compile(r"x0*(\d+)")
#: The one date a written workbook holds, in place of the time it was written: the earliest a zip archive can hold.
_WORKBOOK_DATE = dt.datetime(1980, 1, 1, tzinfo=dt.UTC)


def run_sheet(
    runs: DesignResult | pd.DataFrame | Sequence[Mapping[str, Any]],
    factors: Sequence[Factor],
    *,
    units: Units = "actual",
    labels: Labels = None,
    responses: Sequence[str] = ("y",),
) -> pd.DataFrame:
    """Write runs as a run sheet: one row per run, in the order given, with empty response columns.

    Parameters
    ----------
    runs : DesignResult, DataFrame or list of dicts
        The runs in the factors' actual units: a :class:`DesignResult` (its ``design_actual``,
        in its randomized run order), or a table with a column per factor, such as the
        ``runs`` that :func:`~process_improve.experiments.recommend_next_step` returns. The
        columns that group the runs are kept: ``Block``, and the ``WholePlot``, ``SubPlot``,
        ``Row`` and ``Column`` of a design with hard-to-change factors.
    factors : sequence of Factor
        The factors, which give the ranges for coding and the order of the columns.
    units : {"actual", "coded"}, default "actual"
        The units the settings are written in. Coded units run from -1 at a factor's low
        value to +1 at its high value; a categorical factor keeps its levels either way.
    labels : mapping, "X" or None
        The column names: the factors' own names (None), ``X01``, ``X02``, ... in the order
        of ``factors`` (``"X"``; three digits from 100 factors), or a mapping from a factor's
        name to its label, with unmapped factors under their own names.
    responses : sequence of str, default ("y",)
        The response columns, written empty for the results.

    Returns
    -------
    pandas.DataFrame
        Columns ``Run`` (1, 2, ...), the block and the plots of each run when it has them,
        a column per factor and a column per response. Save it with ``to_csv`` or ``to_excel``. ``attrs["columns"]``
        maps each factor to its column.

    Raises
    ------
    ValueError
        If a factor is missing from the runs, a label is given twice or clashes with another
        column, a response is named twice, or ``units`` is unknown.

    Examples
    --------
    >>> from process_improve.experiments import Factor, generate_design
    >>> factors = [Factor(name="Temperature", low=60, high=100), Factor(name="Time", low=20, high=60)]
    >>> sheet = run_sheet(generate_design(factors, "full_factorial"), factors, labels="X")
    >>> list(sheet.columns)
    ['Run', 'X01', 'X02', 'y']
    """
    if units not in ("actual", "coded"):
        raise ValueError(f"units must be 'actual' or 'coded', not {units!r}.")
    frame = _runs_frame(runs)
    names = [f.name for f in factors]
    missing = [n for n in names if n not in frame.columns]
    if missing:
        raise ValueError(
            f"The runs have no column for the factor(s) {missing}; their columns are {list(frame.columns)}."
        )
    columns = _labels(factors, labels)
    settings = frame[names] if units == "actual" else _coded(frame[names], factors)
    grouping = [c for c in (BLOCK_COL, *PLOT_COLUMNS.values()) if c in frame.columns and c not in names]
    taken = [c for c in columns.values() if c in grouping]
    if taken:
        raise ValueError(f"Each factor needs a column of its own; {taken} hold the block or the plot of each run.")
    parts: dict[str, Any] = {RUN: np.arange(1, len(frame) + 1)} | {c: frame[c].to_numpy() for c in grouping}
    parts |= {columns[name]: settings[name].to_numpy() for name in names}
    clash = [r for r in responses if r in parts]
    if clash or len(set(responses)) != len(responses):
        raise ValueError(f"Each response needs a column of its own; {list(responses)} repeats one or names {clash}.")
    sheet = pd.DataFrame(parts | {r: np.full(len(frame), np.nan) for r in responses})
    sheet.attrs["columns"] = columns
    return sheet


def read_run_sheet(
    source: str | Path | bytes | io.IOBase | pd.DataFrame,
    factors: Sequence[Factor],
    *,
    labels: Labels = None,
    units: Units | Literal["auto"] = "auto",
) -> pd.DataFrame:
    """Read a run sheet back into the factors' own names and actual units.

    Parameters
    ----------
    source : path, bytes, file object or DataFrame
        The sheet: a path to a ``.csv``, ``.xlsx`` or ``.xls`` file, the bytes of an Excel
        file, a text or binary file object holding CSV, or a DataFrame. In a workbook, the
        first sheet that has a column for every factor is read.
    factors : sequence of Factor
        The factors the sheet sets.
    labels : mapping, "X" or None
        How the factors' columns are named, as for :func:`run_sheet`. A factor's column is
        also found under its own name, and matching ignores case, spaces and the leading
        zeros of an ``X`` label (``x1`` is ``X01``) when that leaves one column; factors named
        ``T`` and ``t`` each have their own. A categorical factor's level is matched by
        its text, so ``"None"`` and ``"NA"`` are levels like any other, then by the number or the
        truth value that text writes (``1.0`` for ``1``, ``TRUE`` for ``True``).
    units : {"auto", "actual", "coded"}, default "auto"
        The units of the settings. ``"auto"`` reads them as coded when every setting is
        between -1 and +1 and at least one of them cannot be an actual value (it lies
        outside its factor's range); otherwise as actual. That is a guess, and two coded
        sheets are taken for actual ones: one whose factors' ranges all include -1 to +1, and
        one with axial runs beyond -1 and +1. State the units of a sheet that you know.

    Returns
    -------
    pandas.DataFrame
        A column per factor, under its name and in its actual units, then the sheet's other
        columns (the block and the plots, the responses) as they were. The ``Run`` column, in any
        case, comes back as ``RunOrder``, the name it has in a design, so that
        :func:`~process_improve.experiments.analyze_experiment` takes the frame as it does the
        design's, with the response named in ``response_column``. A column of any other name is a
        factor to it, so when the sheet has a second response, or a column such as the operator,
        pass on the columns of the factors (the keys of ``attrs["columns"]``), ``RunOrder``,
        ``Block``, the plots and that one response. Rows with no setting at all are left
        out. An empty cell is a missing setting, unless the factor has the level ``""``.
        ``attrs["units"]`` says which units the settings were read in, ``attrs["units_guessed"]``
        whether ``"auto"`` worked them out from the settings of a numeric factor, and
        ``attrs["columns"]`` maps each factor to the column it was read from.

    Raises
    ------
    ValueError
        If the source cannot be read, a row has a value beyond the last column, a factor has no
        column or could have either of two, two columns could number the runs, a setting is not a number
        (or not one of a categorical factor's levels), or ``units`` is unknown.

    Warns
    -----
    UserWarning
        For a setting outside its factor's range, which the runs did not keep to; and for a row
        left out, for want of any setting, that holds a value in another column.
    """
    if units not in ("auto", "actual", "coded"):
        raise ValueError(f"units must be 'auto', 'actual' or 'coded', not {units!r}.")
    table, written = _tables(source, factors, labels)
    found = _find_columns(table, factors, labels)
    settings = pd.DataFrame(
        {f.name: (written if f.type == FactorType.categorical else table)[found[f.name]] for f in factors}
    )
    others = table.drop(columns=list(found.values()))
    # a comma at the end of every line, the header's too, is a column that pandas names "Unnamed: 5"
    others = others[[c for c in others.columns if not str(c).startswith("Unnamed: ") or _filled(others[[c]]).any()]]
    keep = _runs_of(settings, others, factors)
    settings, others = settings[keep].reset_index(drop=True), others[keep].reset_index(drop=True)
    others = _as_a_design_names_them(others)
    numeric = [f for f in factors if f.type != FactorType.categorical]
    values = {f.name: _numbers(settings[f.name], f.name) for f in numeric}
    read_as = _units_of(values, numeric) if units == "auto" else units
    actual: dict[str, Any] = {}
    for f in factors:
        if f.type == FactorType.categorical:
            actual[f.name] = _levels(settings[f.name], f)
        else:
            low, high = float(f.low), float(f.high)  # type: ignore[arg-type]
            column = values[f.name]
            actual[f.name] = (low + high) / 2 + column * (high - low) / 2 if read_as == "coded" else column
    out = pd.DataFrame(actual)
    guessed = units == "auto" and bool(numeric)
    _warn_outside(out, numeric, guessed=guessed)
    out = pd.concat([out, others], axis=1)
    out.attrs["units"] = read_as
    out.attrs["units_guessed"] = guessed
    out.attrs["columns"] = dict(found)
    return out


# --------------------------------------------------------------------------- writing
def _without_the_clock(workbook: bytes) -> bytes:
    """Return ``workbook`` with ``_WORKBOOK_DATE`` in place of the time openpyxl wrote into it.

    Parameters
    ----------
    workbook : bytes
        An .xlsx workbook as openpyxl writes it: the time of the call is the date of every zip member
        and the created and modified dates in ``docProps/core.xml``.

    Returns
    -------
    bytes
        The same workbook, its members in the same order and compression, with ``_WORKBOOK_DATE`` for each
        of those dates, so the same sheet gives the same bytes.
    """
    from openpyxl.packaging.core import DocumentProperties  # noqa: PLC0415
    from openpyxl.xml.functions import fromstring, tostring  # noqa: PLC0415

    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(workbook)) as source, zipfile.ZipFile(out, "w") as target:
        for member in source.infolist():
            content = source.read(member)
            if member.filename == "docProps/core.xml":
                properties = DocumentProperties.from_tree(fromstring(content))
                properties.created = properties.modified = _WORKBOOK_DATE
                content = tostring(properties.to_tree())
            member.date_time = _WORKBOOK_DATE.timetuple()[:6]
            target.writestr(member, content)
    return out.getvalue()


def _runs_frame(runs: DesignResult | pd.DataFrame | Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    if isinstance(runs, DesignResult):
        return pd.DataFrame(runs.design_actual).reset_index(drop=True)
    return pd.DataFrame(runs).reset_index(drop=True)


def _labels(factors: Sequence[Factor], labels: Labels) -> dict[str, str]:
    """Return each factor's column name, refusing a label given twice."""
    names = [f.name for f in factors]
    if labels is None:
        columns = {n: n for n in names}
    elif isinstance(labels, str):
        if labels != "X":
            raise ValueError(f"labels must be a mapping, 'X' or None, not {labels!r}.")
        width = max(2, len(str(len(names))))
        columns = {n: f"X{i:0{width}d}" for i, n in enumerate(names, start=1)}
    else:
        unknown = sorted(set(labels) - set(names))
        if unknown:
            raise ValueError(f"labels names {unknown}, which are not factors: {names}.")
        columns = {n: str(labels.get(n, n)) for n in names}
    if len(set(columns.values())) != len(columns) or {RUN, "Block"} & set(columns.values()):
        raise ValueError(f"Each factor needs a column of its own, not 'Run' or 'Block'; the labels are {columns}.")
    return columns


def _coded(frame: pd.DataFrame, factors: Sequence[Factor]) -> pd.DataFrame:
    coded = frame.copy()
    for f in factors:
        if f.type != FactorType.categorical:
            low, high = float(f.low), float(f.high)  # type: ignore[arg-type]
            coded[f.name] = (frame[f.name].astype(float) - (low + high) / 2) / ((high - low) / 2)
    return coded


# --------------------------------------------------------------------------- reading
def _tables(
    source: str | Path | bytes | io.IOBase | pd.DataFrame, factors: Sequence[Factor], labels: Labels
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the sheet twice, from whichever form it came in: with its numbers read, and as it was written."""
    if isinstance(source, pd.DataFrame):
        return source.copy(), source
    if isinstance(source, bytes):
        return _workbook(io.BytesIO(source), factors, labels)
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.suffix.lower() in (".xlsx", ".xls", ".xlsm"):
            return _workbook(path, factors, labels)
        if path.suffix.lower() != ".csv":
            raise ValueError(f"Read a .csv, .xlsx or .xls file; {path.name!r} is none of them.")
        return _csv(path.read_bytes(), factors, labels)
    return _csv(source.read(), factors, labels)


def _csv(content: str | bytes, factors: Sequence[Factor], labels: Labels) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the sheet a CSV holds, read as :func:`_tables` says; refuse one that is laid out in another way."""
    if isinstance(content, bytes):
        try:
            content = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError(f"The run sheet could not be read as CSV: {exc}") from exc
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", pd.errors.ParserWarning)  # of the cells _refuse_loose_cells looks at
            # without index_col=False, a comma at the end of each row moves every setting one column to the left
            tables = tuple(pd.read_csv(io.StringIO(content), index_col=False, **how) for how in ({}, _AS_WRITTEN))
    except ValueError as exc:
        where = _where_the_header_is(content, factors, labels)
        raise ValueError(f"The run sheet could not be read as CSV: {exc}{where}") from exc
    try:
        _find_columns(tables[0], factors, labels)
    except ValueError as exc:
        raise ValueError(f"{exc}{_where_the_header_is(content, factors, labels)}") from exc
    try:
        _refuse_loose_cells(content)
    except (
        csv.Error
    ) as exc:  # a cell of more than 131,072 characters, such as a quotation mark that is not closed gives
        raise ValueError(f"The run sheet could not be read as CSV: {exc}") from exc
    return tables


def _where_the_header_is(text: str, factors: Sequence[Factor], labels: Labels) -> str:
    """Say which line of a text names the factors' columns, and what to change so that it is read; "" for none."""
    for separator, name in ((",", "commas"), (";", "semicolons"), ("\t", "tabs")):
        reader = csv.reader(io.StringIO(text, newline=""), delimiter=separator)
        try:
            for row in itertools.islice(reader, 50):
                try:
                    _find_columns(pd.DataFrame(columns=row), factors, labels)
                except ValueError:
                    continue
                return (
                    f" Line {reader.line_num} names the factors' columns, separated by {name}: make it the first line, "
                    "and save the file with commas between the columns and a point in each decimal number."
                )
        except csv.Error:
            continue
    return ""


def _refuse_loose_cells(text: str) -> None:
    """Raise when a row of a CSV has a value beyond the last column, which has no name to be read under."""
    rows = (row for row in csv.reader(io.StringIO(text, newline="")) if row)
    header = next(rows, [])
    for number, row in enumerate(rows, start=1):
        if not all(map(_empty, row[len(header) :])):
            raise ValueError(
                f"Row {number} under the header of the run sheet has {len(row)} cells and the header {header} has "
                f"{len(header)}, so a value has no column; name the column, or remove the value."
            )


def _workbook(
    source: Path | io.BytesIO, factors: Sequence[Factor], labels: Labels
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the first sheet of a workbook that has a column for every factor, read as :func:`_tables` says."""
    try:
        with pd.ExcelFile(source) as book:
            sheets = pd.read_excel(book, sheet_name=None)
            written = pd.read_excel(book, sheet_name=None, **_AS_WRITTEN)
    except Exception as exc:  # the Excel readers raise several unrelated types on a bad file
        raise ValueError(f"The run sheet could not be read as an Excel workbook: {exc}") from exc
    for name, sheet in sheets.items():
        try:
            _find_columns(sheet, factors, labels)
        except ValueError:
            continue
        return sheet, written[name]
    raise ValueError(
        f"No sheet of the workbook ({', '.join(map(str, sheets))}) has a column for every factor "
        "in its first row, which names the columns."
    )


def _empty(cell: object) -> bool:
    """Whether a cell holds nothing: a missing value, or only spaces. A word such as "None" or "NA" is a label."""
    return not cell.strip() if isinstance(cell, str) else bool(pd.isna(cell))


def _plain(value: object) -> object:
    """Return a NumPy scalar as Python's own, so a message says 3 and not ``np.int64(3)``."""
    return value.item() if isinstance(value, np.generic) else value


def _filled(cells: pd.DataFrame) -> np.ndarray:
    """Return, for each row, whether any of its cells holds something."""
    return np.array([not all(map(_empty, row)) for row in cells.to_numpy(dtype=object)], dtype=bool)


def _runs_of(settings: pd.DataFrame, others: pd.DataFrame, factors: Sequence[Factor]) -> np.ndarray:
    """Return which rows are runs: those with a setting. Warn when a row left out holds a value of its own.

    A run whose every setting is the label "" has only empty cells for its settings; any other cell makes it a run.
    """
    runs = _filled(settings)
    if all(f.type == FactorType.categorical and any(map(_empty, f.levels or [])) for f in factors):
        return runs | _filled(others)
    numbering = {_key(c) for c in (RUN, *RESERVED_COLUMN_NAMES, *PLOT_COLUMNS.values())}
    values = others[[c for c in others.columns if _key(c) not in numbering]]
    lost = (np.flatnonzero(~runs & _filled(values)) + 1).tolist()
    if lost:
        warnings.warn(
            f"The run sheet has {len(lost)} row(s) with a value but no setting for any factor, which are left out; "
            f"the first is row {lost[0]} under the header.",
            UserWarning,
            stacklevel=user_stacklevel(),
        )
    return runs


def _as_a_design_names_them(others: pd.DataFrame) -> pd.DataFrame:
    """Give the columns of the run number, the block and the whole plot the names a design has for them.

    They are found without regard to case and spaces, as the factors' columns are, and two that could be one are
    refused as theirs are: :func:`~process_improve.experiments.analyze_experiment` would take the second for a factor.
    """
    names: dict[Any, str] = {}
    for name in RESERVED_COLUMN_NAMES:
        keys = {_key(name), _key(RUN)} if name == RUN_ORDER else {_key(name)}
        matches = [column for column in others.columns if _key(column) in keys]
        if len(matches) > 1:
            raise ValueError(
                f"The columns {matches} of the run sheet could each be the design's {name!r}: keep one of them."
            )
        names |= dict.fromkeys(matches, name)
    return others.rename(columns=names)


def _key(text: object) -> str:
    """Write a column name the way columns are matched: lower case, no spaces, X labels without leading zeros."""
    key = re.sub(r"\s+", "", str(text)).lower()
    match = _X_LABEL.fullmatch(key)
    return f"x{match.group(1)}" if match else key


def _find_columns(table: pd.DataFrame, factors: Sequence[Factor], labels: Labels) -> dict[str, Any]:
    """Map each factor to a column of its own: by its label first, then by its own name.

    Each is looked for as it is written, then without its spaces, then as :func:`_key` writes it. A column that one
    factor has is no other's, so ``T`` and ``t`` keep theirs, and ``t`` is found under ``T`` only when no factor is.
    """
    columns = _labels(factors, labels)
    found: dict[str, Any] = {}
    for sought in (columns, {f.name: f.name for f in factors}):
        for form in (str, lambda text: re.sub(r"\s+", "", str(text)), _key):
            free = [column for column in table.columns if column not in found.values()]
            for name in [f.name for f in factors if f.name not in found]:
                matches = [column for column in free if form(column) == form(sought[name])]
                if len(matches) > 1:
                    raise ValueError(f"Factor {name!r} could be any of the columns {matches} of the run sheet.")
                if matches and matches[0] not in found.values():
                    found[name] = matches[0]
    missing = [columns[f.name] for f in factors if f.name not in found]
    if missing:
        raise ValueError(f"The run sheet has no column for {missing}; its columns are {list(table.columns)}.")
    return {f.name: found[f.name] for f in factors}


def _numbers(column: pd.Series, name: str) -> np.ndarray:
    values = pd.to_numeric(column, errors="coerce")
    if values.isna().any():
        bad = [cell for cell in column[values.isna()] if not _empty(cell)]
        shown = repr(_plain(bad[0])) if bad else "an empty cell"
        raise ValueError(f"Factor {name!r} needs a number in every run; the run sheet has {shown}.")
    return values.to_numpy(dtype=float)


def _written_value(level: object) -> object:
    """Return what a level says, however it is written: 1 for "01" and 1.0, "true" for "TRUE", else its text."""
    text = str(level).strip()
    if text.lower() in ("true", "false"):
        return text.lower()
    number = pd.to_numeric(text, errors="coerce")
    return text if pd.isna(number) else float(number)


def _levels(column: pd.Series, factor: Factor) -> pd.Series:
    """Return a categorical factor's settings as its levels: by the text first, then by the value that text writes."""
    levels = factor.levels or []
    by_text = {str(level).strip(): level for level in levels}
    told_apart = Counter(map(_written_value, levels))
    by_value = {v: level for level in levels if told_apart[v := _written_value(level)] == 1}

    def level_of(cell: object) -> object:
        text = "" if _empty(cell) else str(cell).strip()
        if text in by_text:
            return by_text[text]
        if text and (value := _written_value(text)) in by_value:
            return by_value[value]
        shown = repr(_plain(cell)) if text else "an empty cell"
        raise ValueError(
            f"Factor {factor.name!r} takes the levels {[_plain(level) for level in levels]}; the run sheet has {shown}."
        )

    return pd.Series([level_of(cell) for cell in column], index=column.index)


def _units_of(values: dict[str, np.ndarray], factors: Sequence[Factor]) -> Units:
    """Read the sheet as coded when every setting fits -1 to +1 and some cannot be an actual value."""
    if not factors:
        return "actual"
    fits_coded = all(np.all(np.abs(values[f.name]) <= 1 + _TOLERANCE) for f in factors)
    impossible = any(not np.all(_inside(values[f.name], f)) for f in factors)
    return "coded" if fits_coded and impossible else "actual"


def _inside(values: np.ndarray, factor: Factor) -> np.ndarray:
    low, high = float(factor.low), float(factor.high)  # type: ignore[arg-type]
    slack = _TOLERANCE * max(1.0, abs(high - low))
    return (values >= low - slack) & (values <= high + slack)


def _warn_outside(actual: pd.DataFrame, factors: Sequence[Factor], *, guessed: bool) -> None:
    """Warn about settings outside the factors' ranges, each with its extremes, and about units that were guessed."""
    outside = []
    for f in factors:
        values = actual[f.name].to_numpy(dtype=float)
        if not np.all(_inside(values, f)):
            outside.append(
                f"{f.name} from {values.min():.4g} to {values.max():.4g} (range {f.low:.4g} to {f.high:.4g})"
            )
    if outside:
        guess = " The units were not stated, and were taken as actual: pass units='coded' for a coded sheet."
        warnings.warn(
            f"The run sheet sets factors outside their ranges: {'; '.join(outside)}.{guess if guessed else ''}",
            UserWarning,
            stacklevel=user_stacklevel(),
        )

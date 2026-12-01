"""Read workbook tables as string rows for the existing workload rules."""
from datetime import date, datetime, time
from io import BytesIO
from xml.etree.ElementTree import iterparse
from zipfile import BadZipFile, ZipFile

from local_ai_harness.providers.transports import InputError


MAX_FILE_BYTES = 1024 * 1024
MAX_EXPANDED_BYTES = 16 * MAX_FILE_BYTES
MAX_CELLS = 100_000


def xlsx_rows(path, columns, sheet, optional):
    try:
        from openpyxl import load_workbook
        from openpyxl.utils.cell import range_boundaries
        from openpyxl.utils.exceptions import InvalidFileException
    except ImportError as error:
        raise InputError("xlsx_requires_openpyxl") from error

    with path.open("rb") as stream:
        data = stream.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise InputError("input_limit")

    try:
        with ZipFile(BytesIO(data)) as archive:
            if sum(entry.file_size for entry in archive.infolist()) > MAX_EXPANDED_BYTES:
                raise InputError("input_limit")
            # openpyxl expands merged ranges into cell objects during loading.
            merged_cells = 0
            for entry in archive.infolist():
                if entry.filename.endswith(".xml"):
                    with archive.open(entry) as part:
                        for _, element in iterparse(part):
                            if element.tag.endswith("}mergeCell"):
                                left, top, right, bottom = range_boundaries(element.attrib["ref"])
                                merged_cells += (right - left + 1) * (bottom - top + 1)
                                if merged_cells > MAX_CELLS:
                                    raise InputError("input_limit")
                            element.clear()
        workbook = load_workbook(BytesIO(data), data_only=False, keep_links=False)
    except (BadZipFile, InvalidFileException, SyntaxError, AttributeError, IndexError,
            KeyError, RuntimeError, TypeError, ValueError) as error:
        raise InputError("invalid_xlsx") from error

    try:
        sheets = {worksheet.title: worksheet for worksheet in workbook.worksheets}
        if sheet is None:
            if len(sheets) != 1:
                raise InputError("xlsx_sheet_required")
            sheet = next(iter(sheets))
        if sheet not in sheets:
            raise InputError("xlsx_sheet_not_found")
        return worksheet_rows(sheets[sheet], columns, optional)
    finally:
        workbook.close()


def worksheet_rows(sheet, columns, optional):
    if sheet.max_row * sheet.max_column > MAX_CELLS:
        raise InputError("input_limit")
    rows = sheet.iter_rows()
    header = next(rows, ())
    unlabeled = [index for index, cell in enumerate(header) if cell.value in (None, "")]
    labels = {index: cell.value for index, cell in enumerate(header)
              if isinstance(cell.value, str) and cell.value and cell.data_type not in ("f", "e")}
    if len(labels) != len(set(labels.values())) or not set(columns) <= set(labels.values()):
        raise InputError("invalid_columns")
    fields = {index: label for index, label in labels.items() if label in (*columns, *optional)}
    if any(area.min_col <= index + 1 <= area.max_col
           for area in sheet.merged_cells.ranges for index in fields):
        raise InputError("xlsx_merged_cells")

    records = []
    for row in rows:
        if all(cell.value is None for cell in row):
            continue
        if any(row[index].value is not None for index in unlabeled):
            raise InputError("invalid_columns")
        record = {}
        for index, label in fields.items():
            cell = row[index]
            value = cell.value
            if cell.data_type in ("f", "e"):
                raise InputError(f"invalid_xlsx_cell:{cell.coordinate}")
            if value is None:
                value = ""
            if label == "won" and type(value) is int and abs(value) < 10**15:
                value = str(value)
            if label == "date" and isinstance(value, date):
                if isinstance(value, datetime) and value.time() == time():
                    value = value.date()
                if type(value) is date:
                    value = value.isoformat()
            if not isinstance(value, str):
                raise InputError(f"invalid_xlsx_cell:{cell.coordinate}")
            record[label] = value
        records.append(record)
    if not records:
        raise InputError("incomplete_xlsx")
    return records

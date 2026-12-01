import numpy as np

from imc.io import REQUIRED_COLUMNS


def first_difference(file_ids, file_df, ids, df):
    if len(file_ids) != len(ids):
        return f"neuron count differs (file {len(file_ids)}, source {len(ids)})"
    different = np.flatnonzero(file_ids != ids)
    if len(different):
        return f"neuron ids differ in {len(different)} places, first at index {int(different[0])}"
    if len(file_df) != len(df):
        return f"connection count differs (file {len(file_df)}, source {len(df)})"
    for column in REQUIRED_COLUMNS:
        different = np.flatnonzero(file_df[column].to_numpy() != df[column].to_numpy())
        if len(different):
            return (
                f"column {column!r} differs in {len(different)} of {len(df)} rows, "
                f"first at row {int(different[0])}"
            )
    return None


def first_array_difference(left, right):
    for name, a in left.items():
        if name not in right:
            return f"{name!r} is missing"
        b = right[name]
        if len(a) != len(b):
            return f"{name!r} length differs (left {len(a)}, right {len(b)})"
        different = np.flatnonzero(np.asarray(a) != np.asarray(b))
        if len(different):
            return (
                f"{name!r} differs in {len(different)} of {len(a)} places, "
                f"first at {int(different[0])}"
            )
    for name in right:
        if name not in left:
            return f"{name!r} is unexpected"
    return None

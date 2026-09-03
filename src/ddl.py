import re


#根据 create table语句，解析该table所有column的信息（名字、类型）
def parse_column_data(info):
    parts = info.split('(', 1)
    table_name = parts[0].split()[2]
    columns = parts[1].rsplit(')', 1)[0]
    # Split on top-level commas so parameterized types retain their schema.
    split_columns = []
    depth = 0
    start = 0
    for index, char in enumerate(columns):
        if char == '(':
            depth += 1
        elif char == ')':
            depth -= 1
        elif char == ',' and depth == 0:
            split_columns.append(columns[start:index])
            start = index + 1
    split_columns.append(columns[start:])
    columns = split_columns
    column_names = []
    column_types = []
    nullable = []
    for column in columns:
        # process not null
        nullable.append(not 'NOT NULL' in column)
        data = column.strip().split()
        column_name = data[0].upper()
        column_names.append(column_name)
        # process dtype
        dtype = data[1].upper()
        if dtype == 'DECIMAL' or dtype.startswith('DECIMAL('):
            raise ValueError(
                'DECIMAL columns are not supported; use INTEGER for scaled '
                'exact values or FLOAT/DOUBLE for approximate values')
        if 'CHAR' in dtype:
            split_res = dtype.split('(')
            length = int(split_res[1].split(')')[0])
            if length == 1:
                column_types.append('CHAR')
            else:
                column_types.append(f'STRING-{length}')
        else:
            column_types.append(dtype)
    return table_name.upper(), column_names, column_types, nullable

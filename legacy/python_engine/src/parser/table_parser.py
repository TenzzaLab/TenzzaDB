import re


#根据 create table语句，解析该table所有column的信息（名字、类型）
def parse_column_data(info):
    list = info.split('(', 1)
    table_name = list[0].split()[2]
    columns = list[1].rsplit(')', 1)[0]
    # DECIMAL(p,0) integers are stored as BIGINT so large ids (UserID/WatchID)
    # keep full 64-bit precision; DECIMAL with a fractional scale stays FLOAT.
    regex = re.compile(r"DECIMAL\((\d+),(\d+)\)")

    def _replace_decimal(match: re.Match) -> str:
        scale = int(match.group(2))
        return 'BIGINT' if scale == 0 else 'FLOAT'

    columns = regex.sub(_replace_decimal, columns)
    # print(columns)
    columns = columns.split(',')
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
        if 'CHAR' in dtype:
            split_res = dtype.split('(')
            length = int(split_res[1].split(')')[0])
            if length == 1:
                column_types.append('CHAR')
            else:
                column_types.append(f'STRING-{length}')
        else:
            column_types.append(dtype)
    return table_name,column_names,column_types,nullable

from src.storage.Table import Table


class Projection_Condition:
    def __init__(self, alias:[str], input_table_name, output_table_name = None,
                 save_old = False,projection_func = None,args = None):
        """

        :param input_table_name: the name of the input table to be filtered
        :param output_table_name: the name of the output filtered table
        :param selected_columns: the names of columns selected(required) after filtering
        :param alias: the alias of columns selected(required) after filtering
        :param save_old: whether to save old table(before filter) after filtering
        :param projection_func: the projection function to be applied, return a list contains the result columns
        :param args: other arguments
        """
        input_table_name = input_table_name.upper()
        self.input_table_name = input_table_name
        self.output_table_name = output_table_name.upper() if output_table_name is not None else f'PROJECTION_{input_table_name}'
        self.alias = [name.upper() for name in alias]

        self.save_old = save_old
        self.projection_func = projection_func
        self.args = args

    def apply(self, table:Table) -> Table:
        """
        :param table:  the table to be filter
        :return: projected table
        """
        columns = self.projection_func(table)
        return Table(column_names=self.alias,columns=columns)

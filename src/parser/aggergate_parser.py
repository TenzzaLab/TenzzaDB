import re
from typing import List, Dict, Union, Tuple


class SQLAggregateParser:
    """Parses aggregate expressions from SQL SELECT clauses"""

    def __init__(self):
        # Regular expression pattern: matches aggregate functions, considering presence of AS alias
        # Improvement: allows cases without AS alias
        self.agg_func_pattern = re.compile(
            r'^\s*(SUM|MIN|MAX|AVG|COUNT)\s*\(\s*(.*?)\s*\)\s*(AS\s+(\w+)|)\s*$',
            re.IGNORECASE
        )
        # Matches COUNT(*), considering presence of AS alias
        self.count_star_pattern = re.compile(
            r'^\s*COUNT\s*\(\s*\*\s*\)\s*(AS\s+(\w+)|)\s*$',
            re.IGNORECASE
        )
        # Matches COUNT(DISTINCT ...), considering presence of AS alias
        self.count_distinct_pattern = re.compile(
            r'^\s*COUNT\s*\(\s*DISTINCT\s+(\w+)\s*\)\s*(AS\s+(\w+)|)\s*$',
            re.IGNORECASE
        )
        # Matches regular columns (group by columns), which may have aliases
        self.normal_pattern = re.compile(
            r'^\s*(\w+)\s*(AS\s+(\w+)|)\s*$',
            re.IGNORECASE
        )

    def parse(self, sql_fragment: str) -> Dict:
        """
        Parses a SQL fragment to extract aggregate information

        Args:
            sql_fragment: String containing the content of a SELECT clause

        Returns:
            Dictionary containing parsing results with the following keys:
            - select_columns: List of grouping columns
            - aggregate_functions: List of aggregate functions
            - asts: Abstract Syntax Trees for each aggregate expression
            - aliases: Aliases for each expression from AS clauses
        """
        # Split SQL fragment into individual expressions
        expressions = [expr.strip() for expr in sql_fragment.split(',') if expr.strip()]

        select_columns = []
        aggregate_functions = []
        asts = []
        aliases = []

        for expr in expressions:
            # Try matching COUNT(*) case
            count_star_match = self.count_star_pattern.match(expr)
            if count_star_match:
                # Extract alias, use expression itself if no alias exists
                alias = count_star_match.group(2)
                if alias:
                    alias = count_star_match.group(3)
                else:
                    alias = expr  # Use expression as alias when none exists

                aggregate_functions.append("COUNT_STAR")
                asts.append(None)  # COUNT(*) has no internal expression
                aliases.append(alias)
                continue

            # Try matching COUNT(DISTINCT ...) case
            count_distinct_match = self.count_distinct_pattern.match(expr)
            if count_distinct_match:
                col = count_distinct_match.group(1)
                # Extract alias, use expression itself if no alias exists
                alias = count_distinct_match.group(2)
                if alias:
                    alias = count_distinct_match.group(3)
                else:
                    alias = expr  # Use expression as alias when none exists

                aggregate_functions.append("COUNT_DISTINCT")
                asts.append(self.parse_expression(col))
                aliases.append(alias)
                continue

            # Try matching other aggregate functions
            agg_match = self.agg_func_pattern.match(expr)
            if agg_match:
                func = agg_match.group(1).upper()
                expr_str = agg_match.group(2)
                # Extract alias, use expression itself if no alias exists
                alias_group = agg_match.group(3)
                if alias_group:
                    alias = agg_match.group(4)
                else:
                    alias = expr  # Use expression as alias when none exists

                # Handle COUNT(column) case
                if func == "COUNT" and not expr_str.upper() == "DISTINCT":
                    func = "COUNT_COL"

                aggregate_functions.append(func)
                asts.append(self.parse_expression(expr_str))
                aliases.append(alias)
                continue

            # Try matching regular columns (group by columns)
            col_match = self.normal_pattern.match(expr)
            if col_match:
                col_name = col_match.group(1)
                # Extract alias, use column name if no alias exists
                alias_group = col_match.group(2)
                if alias_group:
                    alias = col_match.group(3)
                else:
                    alias = col_name  # Use column name as alias when none exists

                select_columns.append({
                    "column": col_name,
                    "alias": alias
                })
                continue

            # If no patterns match, raise an error
            raise ValueError(f"Unable to parse expression: {expr}")

        return {
            "select_columns": select_columns,
            "aggregate_functions": aggregate_functions,
            "asts": asts,
            "aliases": aliases
        }

    def parse_expression(self, expr: str) -> Dict:
        """
        Parses an expression string and returns a simple AST representation

        Args:
            expr: The expression string to parse

        Returns:
            Dictionary representing the expression
        """
        # Remove whitespace from the expression
        expr = expr.strip()

        # Check if it's a simple column name
        if re.match(r'^\w+$', expr):
            return {
                "type": "column",
                "value": expr
            }

        # Check if it's a qualified column (e.g., table.column)
        qualified_col_match = re.match(r'^(\w+)\.(\w+)$', expr)
        if qualified_col_match:
            return {
                "type": "qualified_column",
                "table": qualified_col_match.group(1),
                "column": qualified_col_match.group(2)
            }

        # Check if it's a numeric constant
        if re.match(r'^-?\d+(\.\d+)?$', expr):
            return {
                "type": "constant",
                "value": expr,
                "data_type": "numeric"
            }

        # Check if it's a string constant
        string_match = re.match(r'^(\'[^\']*\'|"[^"]*")$', expr)
        if string_match:
            return {
                "type": "constant",
                "value": expr[1:-1],  # Remove the quotes
                "data_type": "string"
            }

        # For more complex expressions that can't be parsed, return the original
        return {
            "type": "unparsed",
            "value": expr
        }

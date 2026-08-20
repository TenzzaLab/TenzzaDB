import time
from typing import Any, List, Union


class ASTNode:
    """Base class for AST nodes"""

    def __init__(self, node_type: str):
        self.node_type = node_type

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(type='{self.node_type}')"

    def apply(self, args: dict) -> Any:
        """
        Recursively processes the AST node

        Args:
            args: Dictionary containing parameters for processing (e.g., table)

        Returns:
            Processed result of the node
        """
        raise NotImplementedError("Subclasses must implement the apply method")


class NumberNode(ASTNode):
    """AST node representing a numeric constant"""

    def __init__(self, value: Union[int, float]):
        super().__init__("number")
        self.value = value

    def __repr__(self) -> str:
        return f"NumberNode(value={self.value})"

    def apply(self, args: dict) -> 'NumberNode':
        """Returns the node itself as numbers are constant values"""
        return self


class ColumnNode(ASTNode):
    """AST node representing a column reference"""

    def __init__(self, name: str):
        super().__init__("column")
        self.name = name

    def __repr__(self) -> str:
        return f"ColumnNode(name='{self.name}')"

    def apply(self, args: dict) -> Any:
        """
        Retrieves the column value from the table

        Args:
            args: Must contain 'table' key with the table object

        Returns:
            Result of table.get_column_by_id(self.name)
        """
        if 'table' not in args:
            raise ValueError("args must contain 'table' for ColumnNode processing")
        return args['table'].get_column_by_id(self.name)


class NumericOperatorNode(ASTNode):
    """AST node representing numeric operators (+, -, *, /)"""
    OPERATORS = {'+', '-', '*', '/'}

    def __init__(self, operator: str, left: ASTNode, right: ASTNode):
        if operator not in self.OPERATORS:
            raise ValueError(f"Invalid numeric operator: {operator}. Must be one of {self.OPERATORS}")

        super().__init__("numeric")
        self.operator = operator
        self.left = left
        self.right = right

    def __repr__(self) -> str:
        return f"NumericOperatorNode(operator='{self.operator}', left={self.left}, right={self.right})"

    def apply(self, args: dict) -> Any:
        """
        Applies the numeric operation by processing left and right operands first

        Args:
            args: Parameters for processing child nodes

        Returns:
            Result of the numeric operation
        """
        left_result = self.left.apply(args)
        right_result = self.right.apply(args)

        if self.operator == '+':
            return left_result + right_result
        elif self.operator == '-':
            return left_result - right_result
        elif self.operator == '*':
            return left_result * right_result
        elif self.operator == '/':
            if right_result == 0:
                raise ZeroDivisionError("Division by zero")
            return left_result / right_result
        else:
            raise ValueError(f"Unsupported operator: {self.operator}")


class ComparisonOperatorNode(ASTNode):
    """AST node representing comparison operators (>, <, >=, <=, =, <>)"""
    OPERATORS = {'>', '<', '>=', '<=', '=', '<>', }

    def __init__(self, operator: str, left: ASTNode, right: ASTNode):
        if operator not in self.OPERATORS:
            raise ValueError(f"Invalid comparison operator: {operator}. Must be one of {self.OPERATORS}")

        super().__init__("comparison")
        self.operator = operator
        self.left = left
        self.right = right

    def __repr__(self) -> str:
        return f"ComparisonOperatorNode(operator='{self.operator}', left={self.left}, right={self.right})"

    def apply(self, args: dict) -> bool:
        """
        Applies the comparison operation by processing left and right operands first

        Args:
            args: Parameters for processing child nodes

        Returns:
            Boolean result of the comparison
        """
        left_result = self.left.apply(args)
        right_result = self.right.apply(args)

        if self.operator == '>':
            return left_result > right_result
        elif self.operator == '<':
            return left_result < right_result
        elif self.operator == '>=':
            return left_result >= right_result
        elif self.operator == '<=':
            return left_result <= right_result
        elif self.operator == '=':
            return left_result == right_result
        elif self.operator == '<>':
            return left_result != right_result
        else:
            raise ValueError(f"Unsupported operator: {self.operator}")


class LogicalOperatorNode(ASTNode):
    """AST node representing logical operators (AND, OR)"""
    OPERATORS = {'AND', 'OR'}

    def __init__(self, operator: str, left: ASTNode, right: ASTNode):
        operator_upper = operator.upper()
        if operator_upper not in self.OPERATORS:
            raise ValueError(f"Invalid logical operator: {operator}. Must be one of {self.OPERATORS}")

        super().__init__("logical")
        self.operator = operator_upper
        self.left = left
        self.right = right

    def __repr__(self) -> str:
        return f"LogicalOperatorNode(operator='{self.operator}', left={self.left}, right={self.right})"

    def apply(self, args: dict) -> bool:
        """
        Applies the logical operation by processing left and right operands first

        Args:
            args: Parameters for processing child nodes

        Returns:
            Boolean result of the logical operation
        """
        left_result = self.left.apply(args)
        right_result = self.right.apply(args)

        if self.operator == 'AND':
            return torch.logical_and(left_result, right_result)
        elif self.operator == 'OR':
            return torch.logical_or(left_result, right_result)
        else:
            raise ValueError(f"Unsupported operator: {self.operator}")


class NotOperatorNode(ASTNode):
    """AST node representing the NOT operator"""

    def __init__(self, operand: ASTNode):
        super().__init__("logical")
        self.operand = operand

    def __repr__(self) -> str:
        return f"NotOperatorNode(operand={self.operand})"

    def apply(self, args: dict) -> bool:
        """
        Applies the NOT operation by processing the operand first

        Args:
            args: Parameters for processing the operand node

        Returns:
            Negated boolean result
        """
        operand_result = self.operand.apply(args)
        return torch.logical_not(operand_result)

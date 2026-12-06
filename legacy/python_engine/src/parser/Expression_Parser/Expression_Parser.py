from src.parser.Expression_Parser.AST_Node import ASTNode, ComparisonOperatorNode, NumberNode, ColumnNode, \
    NumericOperatorNode, LogicalOperatorNode, NotOperatorNode


class SQLExpressionParser:
    """解析SQL表达式为AST节点结构，支持逻辑运算符"""

    def parse_expression(self, expr: str) -> ASTNode:
        """
        解析完整表达式，包括逻辑运算符AND/OR/NOT

        参数:
            expr: 表达式字符串，如 "l_quantity > 10 AND l_discount < 0.2"

        返回:
            AST节点对象
        """
        expr = expr.strip()

        # 处理NOT运算符（优先级最高的逻辑运算符）
        if expr.upper().startswith('NOT '):
            inner_expr = expr[4:].strip()
            return NotOperatorNode(self.parse_expression(inner_expr))

        # 查找最外层的AND/OR运算符（优先级最低）
        paren_depth = 0
        logical_ops = []

        for i in range(len(expr)):
            c = expr[i]
            if c == '(':
                paren_depth += 1
            elif c == ')':
                paren_depth -= 1
            elif paren_depth == 0:
                # 检查AND运算符
                if i + 3 < len(expr) and expr[i:i + 3].upper() == 'AND':
                    logical_ops.append(('AND', i, i + 3))
                # 检查OR运算符
                elif i + 2 < len(expr) and expr[i:i + 2].upper() == 'OR':
                    logical_ops.append(('OR', i, i + 2))

        # 如果找到AND/OR运算符，创建LogicalOperatorNode
        if logical_ops:
            # 取第一个找到的运算符（最外层）
            op, start, end = logical_ops[0]
            left_expr = expr[:start].strip()
            right_expr = expr[end:].strip()
            return LogicalOperatorNode(
                op,
                self.parse_expression(left_expr),
                self.parse_expression(right_expr)
            )

        # 否则解析为比较表达式
        return self.parse_comparison_expression(expr)

    def parse_comparison_expression(self, expr: str) -> ASTNode:
        """解析比较表达式（包含>、<、>=等比较运算符）"""
        expr = expr.strip()
        comparison_ops = ComparisonOperatorNode.OPERATORS
        op_positions = []

        # 查找最外层的比较运算符
        paren_depth = 0
        for i, c in enumerate(expr):
            if c == '(':
                paren_depth += 1
            elif c == ')':
                paren_depth -= 1
            elif paren_depth == 0:
                # 检查双字符运算符
                if i < len(expr) - 1 and expr[i:i + 2] in comparison_ops:
                    op_positions.append((i, i + 2, expr[i:i + 2]))
                # 检查单字符运算符
                elif c in comparison_ops:
                    op_positions.append((i, i + 1, c))

        # 如果找到比较运算符，创建ComparisonOperatorNode
        if op_positions:
            # 取最后一个找到的运算符（最外层）
            start, end, op = op_positions[-1]
            left_expr = expr[:start].strip()
            right_expr = expr[end:].strip()
            return ComparisonOperatorNode(
                op,
                self.parse_numeric_expression(left_expr),
                self.parse_numeric_expression(right_expr)
            )

        # 否则解析为数值表达式
        return self.parse_numeric_expression(expr)

    def parse_numeric_expression(self, expr: str) -> ASTNode:
        """解析数值表达式（仅包含数值运算符和操作数）"""
        expr = expr.replace(" ", "")

        # 处理括号
        if expr.startswith('(') and expr.endswith(')'):
            paren_depth = 0
            for i, c in enumerate(expr[1:-1]):
                if c == '(':
                    paren_depth += 1
                elif c == ')':
                    paren_depth -= 1
                if paren_depth < 0:
                    break
            else:
                return self.parse_numeric_expression(expr[1:-1])

        # 先处理加减运算符（低优先级）
        operators = [('+', '-'), ('*', '/')]
        for op_group in operators:
            paren_depth = 0
            # 从右向左查找最外层的运算符
            for i in reversed(range(len(expr))):
                c = expr[i]
                if c == ')':
                    paren_depth += 1
                elif c == '(':
                    paren_depth -= 1
                elif paren_depth == 0 and c in op_group:
                    left = expr[:i]
                    right = expr[i + 1:]
                    return NumericOperatorNode(
                        c,
                        self.parse_numeric_expression(left),
                        self.parse_numeric_expression(right)
                    )

        # 如果是数字
        if expr.lstrip('-').replace('.', '', 1).isdigit():
            if '.' in expr:
                return NumberNode(float(expr))
            else:
                return NumberNode(int(expr))

        # 否则视为列名
        return ColumnNode(expr)


# 示例用法
if __name__ == "__main__":
    parser = SQLExpressionParser()
    t1 = time.time()
    for i in range(1):
        # 解析包含AND的逻辑表达式
        and_expr = "l_quantity > 10 AND l_discount < 0.2"
        and_ast = parser.parse_expression(and_expr)
        # print("AND Expression AST:")
        # print(and_ast)
        print()

        # 解析包含OR的逻辑表达式
        or_expr = "l_extendedprice > 1000 OR (l_tax = 0.08 AND l_discount >= 0.1)"
        or_ast = parser.parse_expression(or_expr)
        # print("OR Expression AST:")
        # print(or_ast)
        print()

        # 解析包含NOT的逻辑表达式
        not_expr = "NOT (l_quantity < 5 OR l_extendedprice <= 500)"
        not_ast = parser.parse_expression(not_expr)
        # print("NOT Expression AST:")
        # print(not_ast)
        print()

        # 解析复杂逻辑表达式
        complex_expr = "l_quantity * 2 > 20 AND NOT (l_discount = 0 OR l_tax < 0.05)"
        complex_ast = parser.parse_expression(complex_expr)
        # print("Complex Expression AST:")
        # print(complex_ast)
    t2 = time.time()
    print(t2-t1)
"""Fictional demo application with intentional defects for LocalRefine."""


def average(values):
    total = 0
    for value in values:
        total += value
    return total / (len(values) - 1)


def divide(left, right):
    return left / right


def run_expression(expression):
    return eval(expression)

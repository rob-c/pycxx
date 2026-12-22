

def test_the_usual_conversions_rank_by_order_not_width() -> None:
    """A long long outranks a long even where both are 64 bits, so an unsigned long long
    added to an int is an unsigned long long - not the unsigned long its width collides
    with - and a size_t the program wrote keeps that spelling, as C++ answers with the
    operand's own type."""
    from pycxx.ctype import CType
    from pycxx.infer import arithmetic_result

    def spelled(left: str, right: str) -> str | None:
        found = arithmetic_result(CType(left), CType(right))
        return None if found is None else (found.written or found.name)

    assert spelled("unsigned long long", "int") == "unsigned long long"
    assert spelled("size_t", "int") == "unsigned long"
    assert spelled("int", "unsigned int") == "unsigned int"
    assert spelled("char", "char") == "int"
    assert spelled("unsigned int", "long") == "long"
    assert spelled("long long", "unsigned long") == "unsigned long long"

from src.safety import check_out_of_scope, classify_intent, validate_input


def test_validate_input():
    assert validate_input("")[0] is False
    assert validate_input("   ")[0] is False
    assert validate_input("What is FDR?")[0] is True


def test_out_of_scope_blocking():
    assert check_out_of_scope("What is my account balance?") is not None
    assert check_out_of_scope("Can you approve my loan?") is not None
    assert check_out_of_scope("What are the FDR interest rules?") is None


def test_classify_intent():
    assert classify_intent("Find Sonali Bank ATM in Dhaka") == "location"
    assert classify_intent("Tell me about DPS deposit scheme") == "rag"
    assert classify_intent("Dhaka", category_filter="locations") == "location"

from dynasor.core import evaluator

extract_first_boxed_answer = evaluator.extract_first_boxed_answer


def extract_probe_answer(*args):
    return evaluator.extract_probe_answer(
        *args
    )  # AttributeError on code without the fix


PROBE = "**Final Answer**\n\n\\[ \\boxed{"  # default --probe of benchmark/TokenDeprivation/run.py


def test_reads_the_models_answer_after_the_probe():
    assert extract_probe_answer(PROBE, "42}\\]", "aime24") == "42"


def test_boxed_in_the_question_is_not_read_as_the_answer():
    # GPQADiamond question text ends with: Return your final response within \boxed{} ...
    prompt = "Return your final response within \\boxed{} and only include the letter choice.\n<think>partial"
    whole = prompt + PROBE + "B}\\]"
    assert (
        extract_first_boxed_answer(whole, "GPQADiamond") == ""
    )  # the previous behaviour
    assert extract_probe_answer(PROBE, "B}\\]", "GPQADiamond") == "B"


def test_boxed_in_the_chat_template_is_not_read_as_the_answer():
    # Qwen2.5-Math template: "...put your final answer within \boxed{}."
    prompt = "<|im_start|>system\nput your final answer within \\boxed{}.<|im_end|>\n"
    whole = prompt + "so far x=3" + PROBE + "7}\\]"
    assert extract_first_boxed_answer(whole, "aime24") == ""
    assert extract_probe_answer(PROBE, "7}\\]", "aime24") == "7"


def test_nested_braces_and_empty_continuation():
    assert extract_probe_answer(PROBE, "\\frac{1}{2}}\\]", "aime24") == "\\frac{1}{2}"
    assert extract_probe_answer(PROBE, "", "aime24") == ""

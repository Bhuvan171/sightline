from sightline.evaluate import build_messages, parse_answer


def test_parse_yes_no():
    assert parse_answer("T1", "The ridge is low.\nAnswer: Yes.") == "yes"
    assert parse_answer("T1", "**Answer:** no") == "no"
    assert parse_answer("T1", "<think>long... Answer: yes</think>\nAfter checking: Answer: no") == "no"
    assert parse_answer("T1", "I think the drone can see it.") is None


def test_parse_set():
    assert parse_answer("T2", "Answer: A and C") == "A, C"
    assert parse_answer("T2", "Answer: {C, A}") == "A, C"
    assert parse_answer("T2", "Answer: A,C") == "A, C"
    assert parse_answer("T2", "Answer: none") == "none"
    assert parse_answer("T2", "Answer: B (D is behind the hill)") == "B"


def test_parse_height():
    assert parse_answer("T4", "Answer: 60 m") == "60 m"
    assert parse_answer("T4", "Answer: 120m.") == "120 m"
    assert parse_answer("T4", "Answer: None of them") == "none"
    assert parse_answer("T4", "Answer: 45 m") is None


def test_parse_last_answer_wins():
    assert parse_answer("T1", "Answer: yes\nWait, the hill.\nAnswer: no") == "no"


def test_build_messages_image_and_text(tmp_path):
    from PIL import Image
    Image.new("RGB", (8, 8)).save(tmp_path / "x.png")
    m = build_messages(dict(question="Q?", image="x.png"), tmp_path)
    assert m[0]["role"] == "user"
    kinds = [c["type"] for c in m[0]["content"]]
    assert kinds == ["image_url", "text"]
    assert m[0]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")
    t = build_messages(dict(question="Q?", image=None), tmp_path)
    assert [c["type"] for c in t[0]["content"]] == ["text"]
    b = build_messages(dict(question="Q?", image="x.png"), tmp_path, blind=True)
    assert [c["type"] for c in b[0]["content"]] == ["text"]


def test_build_messages_system_prompt(tmp_path):
    m = build_messages(dict(question="Q?", image=None), tmp_path, system="be brief")
    assert m[0] == {"role": "system", "content": "be brief"} and m[1]["role"] == "user"


def test_parse_height_with_choices():
    ch = ["50 m", "100 m", "200 m", "300 m", "none"]
    assert parse_answer("T4", "Answer: 200 m", choices=ch) == "200 m"
    assert parse_answer("T4", "Answer: 60 m", choices=ch) is None


def test_fold_system_puts_instruction_in_user_turn(tmp_path):
    from sightline.evaluate import build_messages
    it = dict(question="Can the drone see B?", image=None)
    m = build_messages(it, tmp_path, system="Be brief.", fold_system=True)
    assert [x["role"] for x in m] == ["user"]
    assert m[0]["content"][-1]["text"].startswith("Be brief.") and m[0]["content"][-1]["text"].endswith("see B?")
    m2 = build_messages(it, tmp_path, system="Be brief.")
    assert [x["role"] for x in m2] == ["system", "user"]

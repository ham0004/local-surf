import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

Q = {"question": "Which method reduces the training error according to the slide?",
     "options": ["The gradient descent procedure used today", "ResNet-50", "A large random forest classifier", "None of these"]}


def reply(question, options):
    return json.dumps({"question": question, "options": options})


def test_locked_text_and_word_share():
    import v5_reworded2 as m

    assert "ResNet-50" in m.locked_spans("the ResNet-50 model") and "The" not in m.locked_spans("The model")
    assert m.locked_option("None of these") and not m.locked_option("A large random forest classifier")
    ok = m.check(reply("What approach lowers learning mistakes, as shown?",
                       ["Steepest slope optimisation applied now", "ResNet-50", "Big ensemble of randomised trees", "None of these"]), Q)
    assert ok[0] and ok[2] >= 0.4
    same = m.check(reply(Q["question"], Q["options"]), Q)
    assert same[0] is None and "gone" in same[2]
    changed = m.check(reply("What approach lowers learning mistakes?", ["a b c d", "ResNet", "e f g h", "None of these"]), Q)
    assert changed[0] is None
    assert m.check("not json", Q)[0] is None

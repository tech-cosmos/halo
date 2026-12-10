"""CPU tests of the training draw: train partition only, no test episode, validation held out by episode, balance,
and the row eval.py's training form reads (no model, no download)."""

import json

import pytest
from eval import PROMPT
from train_draw import CATEGORIES, is_val_episode, plan, sft_row


def _catalog():
    """Train samples over 400 episodes (3 per category each), test samples over 40, two episodes in both."""
    rows = []
    for episode in range(400):
        for category in CATEGORIES:
            rows += [(f"train/{category}_{episode}_{k}.nc", "train", category, episode) for k in range(3)]
    for episode in range(398, 438):
        rows += [(f"test/{c}_{episode}.nc", "test", c, episode) for c in CATEGORIES]
    names, partitions, categories, episodes = map(list, zip(*rows, strict=True))
    return {"filename": names, "partition": partitions, "category": categories, "episode_id": episodes}


def _episode(name):
    return int(name.split("_")[1])


def test_draw_keeps_test_episodes_and_partition_out_and_val_apart():
    drawn = plan(_catalog(), per_category=200, val_size=20, seed=0)
    for split in ("train", "val"):
        assert all(n.startswith("train/") for n in drawn[split])
        assert not {_episode(n) for n in drawn[split]} & {398, 399}
    assert all(is_val_episode(_episode(n)) for n in drawn["val"])
    assert not any(is_val_episode(_episode(n)) for n in drawn["train"])
    assert drawn["excluded_test_episodes"] == 2


def test_draw_is_balanced_and_seeded():
    drawn = plan(_catalog(), per_category=200, val_size=20, seed=0)
    for split, sizes in (("train", (200, 200, 200)), ("val", (7, 7, 6))):
        assert tuple(sum(n.split("/")[1].startswith(c) for n in drawn[split]) for c in CATEGORIES) == sizes
    assert plan(_catalog(), 200, 20, seed=0) == drawn
    assert plan(_catalog(), 200, 20, seed=1)["train"] != drawn["train"]


def test_smaller_draw_is_a_prefix_of_the_larger():
    small, large = plan(_catalog(), 100, 20, seed=0), plan(_catalog(), 200, 20, seed=0)
    assert set(small["train"]) < set(large["train"])
    assert small["val"] == large["val"]


def test_draw_refuses_more_than_the_pool():
    with pytest.raises(ValueError, match="the pool holds"):
        plan(_catalog(), per_category=2000, val_size=20, seed=0)


@pytest.mark.parametrize("label", [0, 1])
def test_row_is_the_training_form_eval_reads(label):
    row = sft_row("/x.png", label)
    user, answer = row["messages"]
    assert user["content"] == [{"type": "image", "path": "/x.png"}, {"type": "text", "text": PROMPT}]
    assert answer == {"role": "assistant", "content": json.dumps({"tornado": bool(label)})}

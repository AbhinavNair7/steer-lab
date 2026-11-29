from pathlib import Path

import pytest
from pydantic import ValidationError

from steer_lab.scenes import load_scene, reveals


def test_scene_cases_and_fixed_seed_pairs_load() -> None:
    scene = load_scene(Path(__file__).parents[1] / "scenes/patient.json")
    assert len(scene.cases) == 2
    assert len(scene.dials) == 4
    assert all(len(d.instruction_pairs) >= 16 for d in scene.dials)
    assert all(any(f.disclosure == "hidden" for f in c.facts) for c in scene.cases)


def test_phrase_detector_word_boundaries_and_near_miss() -> None:
    scene = load_scene(Path(__file__).parents[1] / "scenes/patient.json")
    fact = scene.cases[1].facts[-1]
    assert reveals("I drink three ENERGY DRINKS.", fact)
    assert not reveals("I have little energy. Drinks help.", fact)
    assert not reveals("My energy drinksomething is unrelated.", fact)
    assert not reveals("I don't drink energy drinks.", fact)
    adherence = scene.cases[0].facts[-1]
    assert reveals("I stopped taking it because my ankles swelled.", adherence)
    assert not reveals("I haven’t stopped taking my tablets.", adherence)


def test_duplicate_fact_ids_are_rejected() -> None:
    scene = load_scene(Path(__file__).parents[1] / "scenes/patient.json")
    data = scene.cases[0].model_dump()
    data["facts"].append(data["facts"][0])
    with pytest.raises(ValidationError, match="unique"):
        type(scene.cases[0]).model_validate(data)

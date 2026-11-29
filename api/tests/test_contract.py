from pathlib import Path

from steer_lab.export_protocol import artifacts


def test_browser_contract_is_current_with_pydantic() -> None:
    target = Path(__file__).resolve().parents[2] / "web/src/lib"
    for name, expected in artifacts().items():
        assert (target / name).read_text() == expected, (
            "Run python -m steer_lab.export_protocol"
        )

"""End-to-end Streamlit AppTest verification for Coffee Shop Sales Predictor."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_streamlit_app_renders_and_updates_interactively() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=20)
    at.run()
    assert not at.exception

    # Capture initial markdown prediction card text, then update inputs
    initial_metrics = [m.value for m in at.metric]
    assert len(initial_metrics) >= 3

    # Crank temperature to 35°C, enable weekend + promo, verify higher sales prediction
    at.sidebar.slider[0].set_value(35.0)
    at.sidebar.checkbox[0].set_value(False)  # not raining
    at.sidebar.checkbox[1].set_value(True)   # weekend
    at.sidebar.checkbox[2].set_value(True)   # promo
    at.run()
    assert not at.exception

    hot_value = float(at.metric[0].value.split()[0])

    # Drop temperature to 6°C + rain, verify much lower sales prediction
    at.sidebar.slider[0].set_value(6.0)
    at.sidebar.checkbox[0].set_value(True)   # raining
    at.sidebar.checkbox[1].set_value(False)  # weekday
    at.sidebar.checkbox[2].set_value(False)  # no promo
    at.run()
    assert not at.exception

    cold_value = float(at.metric[0].value.split()[0])
    assert hot_value > cold_value + 150.0

"""Backend selection must stay consistent across supported import orders."""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest


_REPO_ROOT = Path(__file__).resolve().parents[1]
_HAS_TENSORFLOW = importlib.util.find_spec("tensorflow") is not None
_HAS_JAX = importlib.util.find_spec("jax") is not None


def _run_fresh_process(code, tmp_path, backend=None):
    env = os.environ.copy()
    env.pop("KERAS_BACKEND", None)
    if backend is not None:
        env["KERAS_BACKEND"] = backend
    # Keras otherwise reads the developer's configured default backend.
    env["KERAS_HOME"] = str(tmp_path / "keras")
    env["PYTHONPATH"] = os.pathsep.join(
        [str(_REPO_ROOT), env.get("PYTHONPATH", "")]
    )
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        cwd=_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(
    not (_HAS_TENSORFLOW and _HAS_JAX),
    reason="Import-order regression requires both TensorFlow and JAX",
)
@pytest.mark.parametrize("conflicting_backend", [None, "jax"])
def test_initialized_keras_backend_is_preserved(tmp_path, conflicting_backend):
    _run_fresh_process(
        f"""
        import os
        import warnings
        import keras

        assert keras.backend.backend() == "tensorflow"
        conflicting_backend = {conflicting_backend!r}
        if conflicting_backend is not None:
            os.environ["KERAS_BACKEND"] = conflicting_backend
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            import tsgm
        import tensorflow as tf

        assert os.environ["KERAS_BACKEND"] == "tensorflow"
        assert tsgm.backend._backend_name == "tensorflow"
        assert keras.backend.backend() == "tensorflow"
        assert tsgm.backend.get_backend() is tf
        assert tsgm.backend.Keras_Dataset is tf.data.Dataset
        conflicts = [w for w in caught if "Keras is already initialized" in str(w.message)]
        assert len(conflicts) == int(conflicting_backend is not None)
        if conflicts:
            assert conflicts[0].category is RuntimeWarning
        """,
        tmp_path,
    )


@pytest.mark.skipif(not _HAS_JAX, reason="Autodetection prioritizes installed JAX")
def test_uninitialized_keras_keeps_backend_autodetection(tmp_path):
    _run_fresh_process(
        """
        import os
        import sys

        assert "keras" not in sys.modules
        import tsgm
        import jax
        import keras

        assert os.environ["KERAS_BACKEND"] == "jax"
        assert tsgm.backend._backend_name == "jax"
        assert keras.backend.backend() == "jax"
        assert tsgm.backend.get_backend() is jax
        assert tsgm.backend.Keras_Dataset is None
        """,
        tmp_path,
    )


@pytest.mark.skipif(not _HAS_TENSORFLOW, reason="TensorFlow backend is required")
def test_explicit_backend_is_respected_before_keras_import(tmp_path):
    _run_fresh_process(
        """
        import os
        import sys

        assert "keras" not in sys.modules
        import tsgm
        import keras
        import tensorflow as tf

        assert os.environ["KERAS_BACKEND"] == "tensorflow"
        assert tsgm.backend._backend_name == "tensorflow"
        assert keras.backend.backend() == "tensorflow"
        assert tsgm.backend.get_backend() is tf
        assert tsgm.backend.Keras_Dataset is tf.data.Dataset
        """,
        tmp_path,
        backend="tensorflow",
    )

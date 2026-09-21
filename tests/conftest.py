import numpy as np
import pytest
from PIL import Image

from fer.constants import CLASS_NAMES


def _make_split(root, n_per_class, seed):
    rng = np.random.default_rng(seed)
    for k, name in enumerate(CLASS_NAMES):
        d = root / name
        d.mkdir(parents=True, exist_ok=True)
        for i in range(n_per_class):
            # Class-dependent brightness + noise: trivially learnable, so training tests can assert learning.
            base = 20 + k * 32
            img = np.clip(base + rng.normal(0, 12, (48, 48)), 0, 255).astype(np.uint8)
            Image.fromarray(img, mode="L").save(d / f"{i}.png")


@pytest.fixture(scope="session")
def fake_fer_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("fer")
    _make_split(root / "train", 40, seed=0)
    _make_split(root / "test", 10, seed=1)
    return root

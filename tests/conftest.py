import pytest
import torch

from neoteny.config import FIXTURE
from neoteny.model import Poucet


@pytest.fixture
def fixture_model():
    torch.manual_seed(0)
    m = Poucet(FIXTURE).float().eval()
    return m

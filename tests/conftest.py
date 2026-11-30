import dataclasses

import pytest
import torch

from neoteny.config import FIXTURE
from neoteny.model import Poucet


@pytest.fixture
def fixture_model():
    """The pointer port (SPEC §2.3): the day reads with it (Amendment 4 keeps it selectable)."""
    torch.manual_seed(0)
    m = Poucet(dataclasses.replace(FIXTURE, port_kind="pointer")).float().eval()
    return m


@pytest.fixture
def xattn_model():
    torch.manual_seed(0)
    return Poucet(FIXTURE).float().eval()

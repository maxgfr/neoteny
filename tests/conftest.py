import dataclasses

import pytest
import torch

from neoteny.config import FIXTURE
from neoteny.model import Poucet


@pytest.fixture
def fixture_model():
    """The pointer port (SPEC §2.3), the default (Amendment 5)."""
    torch.manual_seed(0)
    m = Poucet(FIXTURE).float().eval()
    return m


@pytest.fixture
def xattn_model():
    """The cross-attention port (Amendment 4), selectable with port_kind."""
    torch.manual_seed(0)
    return Poucet(dataclasses.replace(FIXTURE, port_kind="xattn")).float().eval()

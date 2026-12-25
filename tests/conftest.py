"""Shared test setup: mock mode, temporary folders, no network."""
import pytest

from app.config import Settings
from app.data import load_transactions
from app.pipeline import TransactionRAGPipeline

JOSE, SARAH, MARCUS = "usr_a1b2c3d4", "usr_e5f6g7h8", "usr_i9j0k1l2"


@pytest.fixture(scope="session")
def df():
    return load_transactions("data/assessment_transaction_data.xlsx")


@pytest.fixture
def settings(tmp_path):
    return Settings(mock=True, api_key="", backoff_seconds=0, trace=False,
                    output_dir=str(tmp_path / "output"), log_file=str(tmp_path / "audit.log"))


@pytest.fixture
def pipeline(df, settings):
    return TransactionRAGPipeline(df=df, settings=settings)

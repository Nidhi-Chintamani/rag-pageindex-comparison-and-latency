from dataclasses import dataclass
import os
from dotenv import load_dotenv

load_dotenv()

@dataclass
class Settings:
    sec_user_agent: str
    sec_rate_limit_per_sec: float
    data_dir: str
    output_dir: str


def get_settings() -> Settings:
    sec_user_agent = os.getenv("SEC_USER_AGENT", "")
    if not sec_user_agent:
        raise RuntimeError("SEC_USER_AGENT is required. Set it in .env")
    rate = float(os.getenv("SEC_RATE_LIMIT_PER_SEC", "2"))
    base_dir = os.path.dirname(os.path.dirname(__file__))
    data_dir = os.path.join(base_dir, "data")
    output_dir = os.path.join(base_dir, "output")
    return Settings(
        sec_user_agent=sec_user_agent,
        sec_rate_limit_per_sec=rate,
        data_dir=data_dir,
        output_dir=output_dir,
    )

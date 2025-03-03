import pandas as pd
from pathlib import Path
from config.settings import get_settings

settings = get_settings()

_APPROVAL_KEYWORDS = [
    "medically necessary", "recommended", "indicated", "required treatment",
    "standard of care", "evidence-based", "clinically indicated",
]
_DENIAL_KEYWORDS = [
    "elective", "cosmetic", "experimental", "not medically necessary",
    "alternative treatment", "watchful waiting",
]


def load_mtsamples(path: str | None = None) -> pd.DataFrame:
    csv_path = Path(path or settings.mtsamples_path)
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["transcription", "medical_specialty"])
    df = df[df["transcription"].str.len() > 100].reset_index(drop=True)
    return df


def assign_prior_auth_outcomes(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    def _label(row: pd.Series) -> str:
        text = (str(row.get("transcription", "")) + " " + str(row.get("description", ""))).lower()
        approved = sum(kw in text for kw in _APPROVAL_KEYWORDS)
        denied = sum(kw in text for kw in _DENIAL_KEYWORDS)
        if approved > denied:
            return "approved"
        if denied > approved:
            return "denied"
        return "needs_more_info"

    df["prior_auth_outcome"] = df.apply(_label, axis=1)
    return df


def prepare_documents(df: pd.DataFrame) -> list[dict]:
    return [
        {
            "text": row["transcription"][:1000],
            "medical_specialty": row.get("medical_specialty", ""),
            "description": row.get("description", ""),
            "prior_auth_outcome": row["prior_auth_outcome"],
        }
        for _, row in df.iterrows()
    ]

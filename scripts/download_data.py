"""Download the Bitext customer-support dataset into data/raw/.

The dataset is licensed under CDLA-Sharing-1.0 and is intentionally not
committed to this repository.
"""

from pathlib import Path
from urllib.request import urlretrieve

URL = (
    "https://huggingface.co/datasets/bitext/"
    "Bitext-customer-support-llm-chatbot-training-dataset/resolve/main/"
    "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
)
DEST = Path("data/raw/bitext_customer_support.csv")


def main() -> None:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists():
        print(f"Already downloaded: {DEST}")
        return
    print(f"Downloading {URL}")
    urlretrieve(URL, DEST)
    print(f"Saved to {DEST} ({DEST.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
